from __future__ import annotations

import base64
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .commercial import (
    commercial_value_decision,
    contains_forbidden_sound,
    decision_report_entry,
    prompt_with_commercial_style,
)
from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL
from .elevenlabs import ElevenLabsMusicGenerator, ElevenLabsSFXGenerator
from .gemini import GeminiVideoAnalyzer, format_gemini_context
from .mixer import VideoMixer
from .models import AgentResult, AudioAnalysis, AudioRegion, MusicPlan, SFXEvent, VideoAnalysis
from .planner import GPT5TimelinePlanner, build_planner_prompt
from .quality import SFXQualityGuard
from .trimmer import SFXTrimmer
from .uploader import RemoteUploader
from .utils import run_cmd, slugify
from .video import VideoAnalyzer, VideoDownloader


class SFXAgent:
    def __init__(
        self,
        work_root: Path,
        gpt_model: str = DEFAULT_GPT_MODEL,
        max_events: int = 7,
        upload: bool = False,
        upload_input: bool = False,
        add_music: bool = True,
        analysis_mode: str = "frames",
        video_url: str | None = None,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        sfx_offset_ms: int = 0,
    ):
        if analysis_mode not in {"frames", "video", "gemini-video"}:
            raise ValueError("analysis_mode must be 'frames', 'video', or 'gemini-video'.")
        self.work_root = work_root
        self.max_events = max_events
        self.upload = upload
        self.upload_input = upload_input
        self.add_music = add_music
        self.analysis_mode = analysis_mode
        self.video_url = video_url
        self.gemini_model = gemini_model
        self.sfx_offset_seconds = sfx_offset_ms / 1000.0
        self.event_selection_notes: list[dict[str, Any]] = []
        self.skipped_events: list[dict[str, Any]] = []
        self.downloader = VideoDownloader()
        self.video_analyzer = VideoAnalyzer()
        self.gpt = GPT5TimelinePlanner(model=gpt_model)
        self.gemini = GeminiVideoAnalyzer(model=gemini_model) if analysis_mode in {"video", "gemini-video"} else None
        self.trimmer = SFXTrimmer()
        self.quality_guard = SFXQualityGuard()
        self.mixer = VideoMixer()

    def run(self, video_source: str) -> AgentResult:
        run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}_" + slugify(Path(video_source).stem)
        run_dir = self.work_root / run_id
        input_video = run_dir / "input.mp4"
        raw_sfx_dir = run_dir / "raw_sfx"
        cut_sfx_dir = run_dir / "cut_sfx"
        music_dir = run_dir / "music"
        output_video = run_dir / "output_with_added_audio.mp4"
        run_dir.mkdir(parents=True, exist_ok=True)

        self.downloader.download(video_source, input_video)
        analysis = self.video_analyzer.analyze(input_video, run_dir)
        gemini_analysis = self._gemini_analysis(video_source, input_video, analysis, run_dir)
        plan = self._plan(analysis, gemini_analysis)
        events = self._events_from_plan(plan, analysis, gemini_analysis)
        music_plan = self._music_from_plan(plan, analysis, gemini_analysis) if self.add_music else None

        (run_dir / "timeline.json").write_text(
            json.dumps(
                {
                    "analysis_mode": self.analysis_mode,
                    "analysis": {
                        "info": asdict(analysis.info),
                        "scene_times": analysis.scene_times,
                        "motion_times": analysis.motion_times,
                        "audio": asdict(analysis.audio),
                        "contact_sheet": analysis.contact_sheet,
                        "contact_sheets": analysis.contact_sheets,
                    },
                    "gemini_analysis": gemini_analysis,
                    "plan": plan,
                    "event_selection": self.event_selection_notes,
                    "skipped_events": self.skipped_events,
                    "events": [asdict(e) for e in events],
                    "music": asdict(music_plan) if music_plan else None,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_dir / "sfx_decision_report.json").write_text(
            json.dumps(
                {
                    "commercial_agent": "sound_supervisor",
                    "selected_events": [asdict(e) for e in events],
                    "skipped_events": self.skipped_events,
                    "event_selection": self.event_selection_notes,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if not events and not music_plan:
            uploaded_url, uploaded_vid = self._upload_if_needed(input_video)
            return AgentResult(
                decision="NO_ACTION",
                local_video=str(input_video),
                uploaded_url=uploaded_url,
                uploaded_vid=uploaded_vid,
                run_dir=str(run_dir),
                events=[],
                music=None,
                skipped_events=self.skipped_events,
                notes=str(plan.get("reason", "")),
            )

        music_file = None
        if music_plan:
            raw_music_file = music_dir / "v2m_music_raw.mp3"
            music_file = music_dir / "v2m_music_bed.wav"
            if not raw_music_file.exists() or raw_music_file.stat().st_size == 0:
                ElevenLabsMusicGenerator().generate(input_video, music_plan, raw_music_file)
            if not music_file.exists() or music_file.stat().st_size == 0:
                self._prepare_music_bed(raw_music_file, music_file, analysis.info.duration)

        cut_files = []
        if events:
            generator = ElevenLabsSFXGenerator()
            for index, event in enumerate(events, start=1):
                raw_path = raw_sfx_dir / f"{index:02d}_{event.event_id}.mp3"
                cut_path = cut_sfx_dir / f"{index:02d}_{event.event_id}.wav"
                if not raw_path.exists() or raw_path.stat().st_size == 0:
                    generator.generate(event, raw_path)
                if not cut_path.exists() or cut_path.stat().st_size == 0:
                    self.trimmer.trim_best_moment(raw_path, cut_path, event.duration)
                cut_files.append(cut_path)

        quality_issues = self.quality_guard.apply(analysis, gemini_analysis, events, cut_files)

        # D —— 不合格事件的重生成（mushy attack / 过静），
        # 在重新生成时，把 prompt 中加入 "short clean transient, dry, close-mic" 来引导模型产出更 sharp 的声音。
        events_needing_retry = [
            (i, e)
            for i, e in enumerate(events)
            if (e.metadata or {}).get("needs_retry")
        ]
        if events_needing_retry:
            generator = ElevenLabsSFXGenerator()
            for i, event in events_needing_retry:
                raw_path = raw_sfx_dir / f"{i+1:02d}_{event.event_id}_retry.mp3"
                cut_path = cut_sfx_dir / f"{i+1:02d}_{event.event_id}_retry.wav"
                retry_count = int((event.metadata or {}).get("retry_count", 0))
                if retry_count >= SFXQualityGuard.MAX_RETRY_PER_EVENT:
                    continue
                original_prompt = event.prompt
                # 对 mushy_attack：在 prompt 末尾拼入更 sharp 的提示词
                if (event.metadata or {}).get("retry_reason") == "mushy_attack":
                    event.prompt = (
                        f"{original_prompt.rstrip('.')}. short clean transient, dry, close-mic, "
                        f"no reverb, no sustain, one isolated sound event."
                    )
                try:
                    generator.generate(event, raw_path)
                except Exception:
                    # 生成失败就保留原 prompt，不中断整个 pipeline
                    event.prompt = original_prompt
                    continue
                try:
                    self.trimmer.trim_best_moment(raw_path, cut_path, event.duration)
                except Exception:
                    continue
                # 替换为新的 cut 文件
                cut_files[i] = cut_path
                md = event.metadata or {}
                md["retry_count"] = retry_count + 1
                md["needs_retry"] = False
                event.metadata = md

        if quality_issues:
            (run_dir / "audio_quality.json").write_text(
                json.dumps(
                    {
                        "issues": quality_issues,
                        "events_after_quality_guard": [asdict(e) for e in events],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        self.mixer.mix(
            input_video,
            output_video,
            analysis.info,
            analysis.audio,
            events,
            cut_files,
            music_file=music_file,
            music_gain=music_plan.mix_gain if music_plan else 0.0,
        )
        uploaded_url, uploaded_vid = self._upload_if_needed(output_video)
        return AgentResult(
            decision=self._decision(events, music_plan),
            local_video=str(output_video),
            uploaded_url=uploaded_url,
            uploaded_vid=uploaded_vid,
            run_dir=str(run_dir),
            events=[asdict(e) for e in events],
            music=asdict(music_plan) | {"file": str(music_file)} if music_plan and music_file else None,
            skipped_events=self.skipped_events,
            notes=str(plan.get("reason", "")),
        )

    def _gemini_analysis(
        self,
        video_source: str,
        input_video: Path,
        analysis: VideoAnalysis,
        run_dir: Path,
    ) -> dict | None:
        if not self.gemini:
            return None
        video_url = self._video_url_for_gemini(video_source, input_video)
        result = self.gemini.analyze(video_url, analysis)
        (run_dir / "gemini_analysis.json").write_text(
            json.dumps({"video_url": video_url, "result": result}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result

    def _plan(self, analysis: VideoAnalysis, gemini_analysis: dict | None) -> dict:
        visual_context = format_gemini_context(gemini_analysis)
        prompt = build_planner_prompt(
            analysis,
            self.max_events,
            visual_input=self.analysis_mode,
            visual_context=visual_context,
        )
        sheet_paths = analysis.contact_sheets or [analysis.contact_sheet]
        image_urls = [self._image_url_for_gpt(Path(path)) for path in sheet_paths if path]
        return self.gpt.plan_with_images(prompt, image_urls)

    def _image_url_for_gpt(self, image_path: Path) -> str:
        data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"

    def _prepare_music_bed(self, source_audio: Path, output_audio: Path, duration: float) -> Path:
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        try:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(source_audio),
                    "-af",
                    (
                        "silenceremove="
                        "start_periods=1:start_silence=0.02:start_threshold=-48dB:"
                        "stop_periods=1:stop_silence=0.02:stop_threshold=-48dB,"
                        "aresample=48000,"
                        "aformat=sample_rates=48000:channel_layouts=stereo,"
                        "alimiter=limit=0.94:level=false"
                    ),
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    str(output_audio),
                ]
            )
        except Exception:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(source_audio),
                    "-t",
                    f"{max(0.1, duration):.3f}",
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    str(output_audio),
                ]
            )
        return output_audio

    def _video_url_for_gemini(self, video_source: str, input_video: Path) -> str:
        if self.video_url:
            return self.video_url
        if self.upload_input:
            return RemoteUploader().upload_to_sg(input_video)
        if video_source.startswith(("http://", "https://")):
            return video_source
        raise RuntimeError(
            "--analysis-mode video needs an HTTP(S) video URL, --video-url, or --upload-input for local files."
        )

    def _music_from_plan(
        self,
        plan: dict[str, Any],
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
    ) -> MusicPlan | None:
        if analysis.audio.has_music:
            return None
        raw = plan.get("music") if isinstance(plan.get("music"), dict) else {}
        if raw.get("needed") is False and analysis.audio.coverage >= 0.70:
            return None
        gemini_music = (
            gemini_analysis.get("music_brief")
            if gemini_analysis and isinstance(gemini_analysis.get("music_brief"), dict)
            else {}
        )
        description = str(raw.get("description") or "").strip()
        if not description:
            description = str(gemini_music.get("description") or "").strip()
        if not description:
            description = "Short instrumental ad background music matching the video pacing, modern clean brand feel, no vocals."
        lowered = description.lower()
        if "instrumental" not in lowered:
            description = description.rstrip(".") + ", instrumental"
        if "no vocals" not in lowered and "no voice" not in lowered:
            description = description.rstrip(".") + ", no vocals"
        if "loop" not in description.lower():
            description = description.rstrip(".") + ", short-video friendly and loopable."

        tags = raw.get("tags") if isinstance(raw.get("tags"), list) else []
        if not tags and isinstance(gemini_music.get("tags"), list):
            tags = gemini_music.get("tags", [])
        clean_tags = [slugify(str(tag)).replace("_", "-") for tag in tags if str(tag).strip()]
        if not clean_tags:
            clean_tags = ["advertising", "modern", "instrumental"]
        try:
            raw_gain = float(raw.get("mix_gain", 0.22))
        except (TypeError, ValueError):
            raw_gain = 0.22
        pacing = str((gemini_analysis or {}).get("pacing", "")).lower()
        if pacing == "fast":
            raw_gain = max(raw_gain, 0.22)
        elif pacing == "slow":
            raw_gain = min(raw_gain, 0.19)
        if not analysis.audio.has_audio:
            raw_gain = max(raw_gain, 0.24)
        if analysis.audio.has_audio and analysis.audio.coverage >= 0.45:
            raw_gain = min(raw_gain, 0.18)
        if analysis.audio.coverage >= 0.70:
            raw_gain = min(raw_gain, 0.14)
        return MusicPlan(description=description, tags=clean_tags[:6], mix_gain=max(0.08, min(0.32, raw_gain)))

    def _events_from_plan(
        self,
        plan: dict[str, Any],
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
    ) -> list[SFXEvent]:
        info = analysis.info
        self.event_selection_notes = []
        self.skipped_events = self._planner_skipped_events(plan)
        events = []
        plan_events = self._plan_sfx_events(plan)
        raw_events = sorted((raw for raw in plan_events if isinstance(raw, dict)), key=self._event_start_key)
        if not self._planner_allows_sfx(plan, raw_events, gemini_analysis):
            self._record_event_selection("all", "skipped", "planner did not request SFX and provided no usable SFX evidence")
            return []
        if not self._decision_requests_sfx(plan.get("decision")) and raw_events:
            self._record_event_selection("all", "kept", "planner decision omitted SFX but event list contains SFX candidates")
        event_budget = self._event_budget(analysis, gemini_analysis, plan)
        raw_events.extend(self._gemini_action_fallback_events(raw_events, gemini_analysis))
        raw_events.sort(key=self._event_start_key)
        candidates = self._event_candidates(raw_events, analysis, gemini_analysis, info.duration)
        selected = self._select_event_candidates(candidates, event_budget, analysis, gemini_analysis)
        for candidate in selected:
            raw = candidate["raw"]
            start = candidate["start"]
            prompt = str(raw.get("prompt") or "").strip()
            commercial_decision = raw.get("_commercial_decision")
            duration = self._bounded_duration_with_visual_hint(raw, start, gemini_analysis)
            generated_seconds = max(0.5, min(30.0, self._safe_float(raw.get("generated_seconds"), 5.0)))
            event_id = slugify(str(raw.get("event_id") or raw.get("label") or f"event_{len(events)+1}"))
            mix_gain = max(0.2, min(2.5, self._safe_float(raw.get("mix_gain"), 1.0)))
            mix_gain = self._prominent_mix_gain(mix_gain, raw)
            if self._is_early_attention_beat(raw, start):
                mix_gain = max(mix_gain, 1.25)
            if self._is_product_appearance_beat(raw) and start <= 15.0:
                mix_gain = max(mix_gain, 1.35)
            active_region = self._active_audio_region_at(analysis.audio, start)
            if active_region and active_region.avg_dbfs > -32.0:
                if self._is_ui_accent(raw) or self._is_early_attention_beat(raw, start):
                    mix_gain = max(mix_gain, 1.25)
                    mix_gain = min(mix_gain, 1.60 if active_region.avg_dbfs > -24.0 else 1.85)
                else:
                    mix_gain = min(mix_gain, 0.95 if active_region.avg_dbfs > -24.0 else 1.1)
                if not self._is_long_tail_sfx(raw):
                    duration = min(duration, 1.45)
                if self._near_existing_transient(analysis.audio, start):
                    mix_gain = min(mix_gain, 0.88)
            if self._is_speech_masking_sfx(raw):
                mix_gain = min(mix_gain, 0.68 if active_region else 0.78)
                duration = min(duration, 1.05)
            prompt = self._normalize_sfx_prompt(prompt, raw)
            if commercial_decision:
                prompt = prompt_with_commercial_style(
                    prompt,
                    commercial_decision.category,
                    commercial_decision.intensity,
                    self._event_text(raw),
                )
            events.append(
                SFXEvent(
                    event_id=event_id,
                    start=start,
                    duration=duration,
                    label=str(raw.get("label") or event_id),
                    visual_trigger=str(raw.get("visual_trigger") or ""),
                    why_effective=str(raw.get("why_effective") or ""),
                    prompt=prompt,
                    mix_gain=mix_gain,
                    generated_seconds=generated_seconds,
                    scene_id=str(raw.get("scene_id") or ""),
                    sfx_type=self._sfx_type(raw),
                    selling_point=str(raw.get("selling_point") or ""),
                    motion_design=str(raw.get("motion_design") or raw.get("motion_design_role") or ""),
                    sound_role=str(raw.get("sound_role") or raw.get("sound_role_hint") or ""),
                    sync_point=str(raw.get("sync_point") or ""),
                    action_type=str(raw.get("action_type") or ""),
                    sound_source_material=str(raw.get("sound_source_material") or raw.get("source_material_hint") or ""),
                    layer_intent=str(raw.get("layer_intent") or ""),
                    sfx_category=commercial_decision.category if commercial_decision else str(raw.get("sfx_category") or ""),
                    value_justification=commercial_decision.justification if commercial_decision else str(raw.get("value_justification") or ""),
                    priority=commercial_decision.priority if commercial_decision else str(raw.get("priority") or "medium"),
                    intensity=commercial_decision.intensity if commercial_decision else self._safe_float(raw.get("intensity"), 0.5),
                    value_score=commercial_decision.score if commercial_decision else 0.0,
                )
            )
        events.sort(key=lambda item: item.start)
        return events

    def _event_candidates(
        self,
        raw_events: list[dict[str, Any]],
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
        duration: float,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for raw in raw_events:
            event_id = slugify(str(raw.get("event_id") or raw.get("label") or f"event_{len(candidates)+1}"))
            event_text = self._event_text(raw)
            commercial_decision = commercial_value_decision(raw, event_text)
            raw["_commercial_decision"] = commercial_decision
            if contains_forbidden_sound(event_text):
                self._record_event_selection(event_id, "skipped", "forbidden SFX style requested")
                self._record_skipped_event(raw, commercial_decision, "forbidden SFX style requested")
                continue
            prompt = str(raw.get("prompt") or "").strip()
            if not prompt:
                self._record_event_selection(event_id, "skipped", "missing SFX prompt")
                self._record_skipped_event(raw, commercial_decision, "missing SFX prompt")
                continue

            start = max(0.0, self._raw_start_seconds(raw))
            aligned_start = self._align_start(start, raw, analysis, gemini_analysis)
            aligned_start = max(0.0, aligned_start + self.sfx_offset_seconds)
            if aligned_start >= max(0.0, duration - 0.20):
                self._record_event_selection(event_id, "skipped", "event is too close to video end")
                self._record_skipped_event(raw, commercial_decision, "event is too close to video end")
                continue
            gemini_moment = self._nearest_gemini_moment(aligned_start, gemini_analysis, max_distance=0.45)
            if gemini_moment and str(gemini_moment.get("motif_policy", "")).lower() == "skip":
                self._record_event_selection(event_id, "skipped", "Gemini marked this repeated motif as skip")
                self._record_skipped_event(raw, commercial_decision, "Gemini marked this repeated motif as skip")
                continue

            score = self._event_quality_score(raw, aligned_start, analysis, gemini_analysis, gemini_moment)
            candidate = {
                "raw": raw,
                "event_id": event_id,
                "start": aligned_start,
                "score": score,
                "motif_key": self._motif_key(raw, gemini_moment),
                "motif_policy": self._motif_policy(raw, gemini_moment),
                "protected": self._is_high_value_sound_event(raw, gemini_moment),
            }
            candidates.append(candidate)
        return candidates

    def _select_event_candidates(
        self,
        candidates: list[dict[str, Any]],
        event_budget: int,
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
    ) -> list[dict[str, Any]]:
        # 置信度门槛：不设高门槛，让更多事件通过；
        # 只有 score 极低（GPT 没给出任何强理由）的才拒绝。
        # 排序：protected 优先，然后按 score 降序，再按 start 时间。
        selected: list[dict[str, Any]] = []
        limit = max(0, min(self.max_events, event_budget if event_budget > 0 else self.max_events))
        scored = []
        for item in candidates:
            score = float(item.get("score", 0.0))
            # 门槛很松：只要不是 -1.0 以下的纯"装饰性"事件都通过
            if score < 0.8 and not item.get("protected"):
                reason = f"confidence gate failed (score={score:.2f})"
                self._record_event_selection(item["event_id"], "skipped", reason)
                self._record_skipped_event(item["raw"], item["raw"].get("_commercial_decision"), reason)
                continue
            effective_score = score + (3.0 if item.get("protected") else 0.0)
            scored.append((effective_score, float(item["start"]), item))
        scored.sort(key=lambda t: (-t[0], t[1]))

        for _, _, item in scored:
            if len(selected) >= limit:
                reason = "max event count reached after confidence sorting"
                self._record_event_selection(item["event_id"], "skipped", reason)
                self._record_skipped_event(item["raw"], item["raw"].get("_commercial_decision"), reason)
                continue
            if self._has_extreme_timing_collision(selected, item):
                reason = "extreme timing collision with selected event"
                self._record_event_selection(item["event_id"], "skipped", reason)
                self._record_skipped_event(item["raw"], item["raw"].get("_commercial_decision"), reason)
                continue
            selected.append(item)
            self._record_event_selection(item["event_id"], "selected", "selected by confidence priority")

        return selected

    def _has_extreme_timing_collision(self, selected: list[dict[str, Any]], candidate: dict[str, Any]) -> bool:
        start = float(candidate["start"])
        raw = candidate["raw"]
        minimum_gap = 0.10 if self._is_ui_accent(raw) or self._is_structural_beat(raw) else 0.16
        return any(abs(start - float(item["start"])) < minimum_gap for item in selected)

    def _candidate_score_threshold(self, raw: dict[str, Any], gemini_moment: dict | None) -> float:
        if self._is_selling_point_or_motion_design_beat(raw):
            return 2.0 if gemini_moment else 2.2
        if self._is_structural_beat(raw) or self._is_commercial_text_beat(raw) or self._is_product_appearance_beat(raw):
            return 2.4
        if self._is_sound_producing_action(raw):
            return 2.2 if gemini_moment else 2.6
        if gemini_moment and str(gemini_moment.get("priority", "")).lower() == "high":
            return 2.4
        return 3.0

    def _event_quality_score(
        self,
        raw: dict[str, Any],
        start: float,
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
        gemini_moment: dict | None,
    ) -> float:
        text = self._event_text(raw)
        score = 0.0
        if self._has_attention_purpose(raw):
            score += 1.4
        if self._is_structural_beat(raw):
            score += 1.4
        if self._is_ui_accent(raw):
            score += 0.5
        if self._is_sound_producing_action(raw):
            score += 1.1
        if self._is_commercial_text_beat(raw):
            score += 1.2
        if self._is_product_appearance_beat(raw):
            score += 1.2
        if self._is_early_attention_beat(raw, start):
            score += 0.9
        if self._has_professional_sound_design_intent(raw):
            score += 0.6
        if self._is_generic_sfx_prompt(str(raw.get("prompt") or "")):
            score -= 0.6
        if any(
            word in text
            for word in (
                "contact",
                "impact",
                "splash",
                "skid",
                "motion_peak",
                "readable_reveal",
                "price_reveal",
                "offer_reveal",
                "selling_point",
                "product_reveal",
                "product_appearance",
            )
        ):
            score += 0.8
        if gemini_moment:
            score += 1.0
            priority = str(gemini_moment.get("priority", "")).lower()
            if priority == "high":
                score += 1.0
            if str(gemini_moment.get("structural_role", "")).lower() not in {"", "none", "supporting"}:
                score += 0.7
        if self._is_selling_point_or_motion_design_beat(raw):
            score += 1.4
        if self._near_existing_transient(analysis.audio, start) and not self._is_ui_accent(raw):
            if self._is_high_value_sound_event(raw, gemini_moment):
                score -= 0.25
            else:
                score -= 0.9
        if self._near_gemini_avoid(start, raw, gemini_analysis):
            score -= 1.2
        if any(word in text for word in ("decorative", "background detail", "nice moment", "cool shot")):
            score -= 1.0
        return score

    def _gemini_action_fallback_events(
        self,
        raw_events: list[dict[str, Any]],
        gemini_analysis: dict | None,
    ) -> list[dict[str, Any]]:
        if not gemini_analysis:
            return []
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        sound_actions = (
            gemini_analysis.get("sound_actions") if isinstance(gemini_analysis.get("sound_actions"), list) else []
        )
        action_moments = [self._sound_action_as_moment(item) for item in sound_actions if isinstance(item, dict)]
        moments = list(moments) + action_moments
        fallbacks = []
        for index, moment in enumerate(moments, start=1):
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            if str(moment.get("motif_policy", "")).lower() == "skip":
                continue
            if not self._gemini_moment_is_sound_action(moment):
                continue
            if not self._gemini_fallback_is_confident(moment):
                continue
            time_value = self._safe_float(moment.get("time"), -1.0)
            if time_value < 0:
                continue
            if self._has_similar_raw_event(raw_events, time_value, moment):
                continue
            visible_trigger = str(moment.get("visible_trigger") or moment.get("motion") or "visible action").strip()
            motion = str(moment.get("motion") or "").strip()
            label = str(moment.get("type") or moment.get("attention_role") or "sound action").strip()
            sound_opportunity = str(moment.get("sound_opportunity") or "").strip()
            prompt_action = motion or visible_trigger or label
            material_hint = self._gemini_material_hint(moment)
            sound_role = str(moment.get("sound_role_hint") or "subtle_realism").strip()
            fallbacks.append(
                {
                    "event_id": f"gemini_action_{index:02d}_{slugify(label)}",
                    "start": time_value,
                    "duration": max(0.45, min(1.6, self._safe_float(moment.get("duration_hint"), 0.75))),
                    "label": label,
                    "visual_trigger": visible_trigger,
                    "selling_point": str(moment.get("selling_point") or ""),
                    "motion_design": str(moment.get("motion_design") or ""),
                    "motif_id": str(moment.get("motif_id") or "standalone"),
                    "motif_policy": str(moment.get("motif_policy") or "standalone"),
                    "sync_point": str(moment.get("sync_point") or "contact"),
                    "attention_role": str(moment.get("attention_role") or "action_satisfaction"),
                    "action_type": str(moment.get("action_type") or "instant"),
                    "motion_duration": self._safe_float(moment.get("motion_duration"), 0.0),
                    "sound_role": sound_role,
                    "sound_source_material": material_hint,
                    "layer_intent": "fallback from Gemini direct-video spotting; keep it short, concrete, and tied to the visible source",
                    "expected_perceptual_effect": sound_opportunity,
                    "why_effective": sound_opportunity
                    or "This visible action naturally implies a sound and can make the beat more tactile.",
                    "prompt": self._fallback_action_prompt(prompt_action),
                    "mix_gain": 1.0,
                    "generated_seconds": 5.0,
                }
            )
        return fallbacks

    def _planner_allows_sfx(
        self,
        plan: dict[str, Any],
        raw_events: list[dict[str, Any]],
        gemini_analysis: dict | None,
    ) -> bool:
        if self._decision_requests_sfx(plan.get("decision")):
            return True
        if self._plan_has_sfx_events(plan, raw_events):
            return True
        return self._has_gemini_action_opportunities(gemini_analysis)

    def _decision_requests_sfx(self, decision: Any) -> bool:
        normalized = str(decision or "").strip().upper().replace("-", "_").replace(" ", "_")
        if normalized in {"", "NO_SFX", "NO_ACTION", "SKIP_SFX", "NONE"}:
            return False
        return normalized in {"SFX", "ADD_SFX", "ADD_SFX_MUSIC", "SFX_ONLY"} or normalized.startswith("ADD_SFX")

    def _plan_has_sfx_events(self, plan: dict[str, Any], raw_events: list[dict[str, Any]] | None = None) -> bool:
        events = raw_events
        if events is None:
            events = self._plan_sfx_events(plan)
        for raw in events:
            if str(raw.get("prompt") or "").strip() and str(raw.get("visual_trigger") or "").strip():
                return True
        return False

    def _is_high_value_sound_event(self, raw: dict[str, Any], gemini_moment: dict | None = None) -> bool:
        if self._is_selling_point_or_motion_design_beat(raw) and self._has_concrete_visual_trigger(raw):
            return True
        if not self._has_attention_purpose(raw):
            return False
        if (
            self._is_sound_producing_action(raw)
            or self._is_product_appearance_beat(raw)
            or self._is_commercial_text_beat(raw)
            or self._is_selling_point_or_motion_design_beat(raw)
            or self._has_professional_sound_design_intent(raw)
        ):
            return True
        if gemini_moment and str(gemini_moment.get("priority", "")).lower() == "high":
            return True
        return False

    def _has_concrete_visual_trigger(self, raw: dict[str, Any]) -> bool:
        trigger = str(raw.get("visual_trigger") or raw.get("motion") or "").strip().lower()
        return len(trigger) >= 8 and not self._is_vague_visual_trigger(trigger)

    def _has_gemini_action_opportunities(self, gemini_analysis: dict | None) -> bool:
        if not gemini_analysis:
            return False
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            if self._gemini_moment_is_sound_action(moment) and self._gemini_fallback_is_confident(moment):
                return True
        sound_actions = (
            gemini_analysis.get("sound_actions") if isinstance(gemini_analysis.get("sound_actions"), list) else []
        )
        for action in sound_actions:
            if not isinstance(action, dict):
                continue
            if str(action.get("priority", "")).lower() == "low":
                continue
            moment = self._sound_action_as_moment(action)
            if self._gemini_moment_is_sound_action(moment) and self._gemini_fallback_is_confident(moment):
                return True
        return False

    def _sound_action_as_moment(self, action: dict[str, Any]) -> dict[str, Any]:
        time_value = self._safe_float(action.get("time"), 0.0)
        end_value = self._safe_float(action.get("end"), 0.0)
        duration_hint = self._safe_float(action.get("duration_hint"), 0.0)
        if duration_hint <= 0 and end_value > time_value:
            duration_hint = end_value - time_value
        return {
            "time": time_value,
            "end": end_value,
            "duration_hint": duration_hint if duration_hint > 0 else 0.75,
            "priority": action.get("priority", "medium"),
            "type": action.get("action_family", "sensory_action"),
            "sync_point": action.get("sync_point", "contact"),
            "structural_role": "supporting",
            "action_type": "instant",
            "attention_role": "action_satisfaction",
            "visible_trigger": action.get("visible_trigger", ""),
            "motion": action.get("visible_trigger", ""),
            "sound_opportunity": action.get("sound_opportunity", ""),
            "material_cues": action.get("material_cues", []),
            "sound_role_hint": action.get("sound_role_hint", ""),
            "source_material_hint": action.get("source_material_hint", ""),
            "evidence_confidence": action.get("evidence_confidence", ""),
            "motif_id": action.get("motif_id", "standalone"),
            "motif_policy": action.get("motif_policy", "standalone"),
        }

    def _gemini_moment_is_sound_action(self, moment: dict[str, Any]) -> bool:
        text = " ".join(
            str(moment.get(key, ""))
            for key in (
                "type",
                "sync_point",
                "action_type",
                "attention_role",
                "visible_trigger",
                "motion",
                "sound_opportunity",
            )
        ).lower()
        return self._text_has_sound_action(text)

    def _gemini_fallback_is_confident(self, moment: dict[str, Any]) -> bool:
        visible_trigger = str(moment.get("visible_trigger") or moment.get("motion") or "").strip().lower()
        sound_opportunity = str(moment.get("sound_opportunity") or "").strip().lower()
        if len(visible_trigger) < 8 or self._is_vague_visual_trigger(visible_trigger):
            return False
        if len(sound_opportunity) < 12 or self._is_vague_event_rationale(sound_opportunity):
            return False
        if str(moment.get("evidence_confidence", "")).lower() == "low":
            return False
        priority = str(moment.get("priority", "")).lower()
        structural_role = str(moment.get("structural_role", "")).lower()
        sync_point = str(moment.get("sync_point", "")).lower()
        action_type = str(moment.get("action_type", "")).lower()
        if priority == "high":
            return True
        if structural_role not in {"", "none", "supporting"}:
            return True
        if action_type in {"instant", "continuous", "ui"} and sync_point in {
            "contact",
            "impact",
            "motion_peak",
            "ui_feedback",
            "readable_reveal",
            "cta",
        }:
            return True
        return len(sound_opportunity) >= 16 and not any(
            word in sound_opportunity for word in ("maybe", "could", "possibly", "可能", "也许")
        )

    def _gemini_material_hint(self, moment: dict[str, Any]) -> str:
        source_material = str(moment.get("source_material_hint") or "").strip()
        if source_material:
            return source_material
        material_cues = moment.get("material_cues")
        if isinstance(material_cues, list):
            joined = ", ".join(str(item).strip() for item in material_cues if str(item).strip())
            if joined:
                return joined
        return self._sound_material_hint(
            " ".join(
                str(moment.get(key, ""))
                for key in ("visible_trigger", "motion", "readable_text", "product_or_brand", "sound_opportunity")
            )
        )

    def _has_similar_raw_event(self, raw_events: list[dict[str, Any]], time_value: float, moment: dict[str, Any]) -> bool:
        moment_tokens = self._text_tokens(
            " ".join(str(moment.get(key, "")) for key in ("type", "visible_trigger", "motion", "sync_point"))
        )
        for raw in raw_events:
            raw_time = self._event_start_key(raw)
            if abs(raw_time - time_value) > 0.35:
                continue
            raw_tokens = self._text_tokens(
                " ".join(str(raw.get(key, "")) for key in ("label", "visual_trigger", "sync_point", "action_type"))
            )
            if not moment_tokens or not raw_tokens or moment_tokens & raw_tokens:
                return True
        return False

    def _fallback_action_prompt(self, action: str) -> str:
        clean = " ".join(action.split()).strip()
        if not clean:
            clean = "visible physical action"
        material = self._sound_material_hint(clean)
        return f"{material} synchronized to {clean}, short, tactile, natural, close-mic, and specific to the visible object."

    def _motif_key(self, raw: dict[str, Any], gemini_moment: dict | None) -> str:
        explicit = str(raw.get("motif_id") or raw.get("motif") or "").strip().lower()
        if not explicit and gemini_moment:
            explicit = str(gemini_moment.get("motif_id") or "").strip().lower()
        if explicit:
            return "explicit:" + slugify(explicit)

        if gemini_moment:
            action_type = str(gemini_moment.get("action_type") or raw.get("action_type") or "").lower()
            sync_point = str(gemini_moment.get("sync_point") or raw.get("sync_point") or "").lower()
            attention = str(gemini_moment.get("attention_role") or raw.get("attention_role") or "").lower()
            moment_type = str(gemini_moment.get("type") or "").lower()
        else:
            action_type = str(raw.get("action_type") or "").lower()
            sync_point = str(raw.get("sync_point") or "").lower()
            attention = str(raw.get("attention_role") or "").lower()
            moment_type = ""

        if self._is_ui_accent(raw):
            return "ui:" + "|".join(part for part in (action_type, sync_point, attention) if part)
        if action_type == "transition" or attention == "transition":
            return "transition:" + "|".join(part for part in (sync_point, moment_type) if part)

        tokens = list(self._text_tokens(str(raw.get("visual_trigger") or raw.get("label") or "")))
        signature = "-".join(sorted(tokens)[:4])
        kind = "|".join(part for part in (action_type, sync_point, attention, moment_type) if part)
        return f"{kind}:{signature}" if kind or signature else "misc:" + slugify(str(raw.get("label") or "event"))

    def _motif_policy(self, raw: dict[str, Any], gemini_moment: dict | None = None) -> str:
        value = str(raw.get("motif_policy") or raw.get("repeat_policy") or "").strip().lower()
        if not value and gemini_moment:
            value = str(gemini_moment.get("motif_policy") or "").strip().lower()
        if value in {"all_or_none", "rhythm_group", "standalone"}:
            return value
        text = self._event_text(raw)
        if any(word in text for word in ("repeated", "similar", "same action", "sequence", "series", "pattern")):
            return "all_or_none"
        return "standalone"

    def _group_policy(self, group: list[dict[str, Any]]) -> str:
        policies = {str(item["motif_policy"]) for item in group}
        if "rhythm_group" in policies:
            return "rhythm_group"
        if "all_or_none" in policies or len(group) > 1:
            return "all_or_none"
        return "standalone"

    def _similar_group_cap(self, group: list[dict[str, Any]], gemini_analysis: dict | None) -> int:
        policy = self._group_policy(group)
        if policy == "rhythm_group":
            return min(self.max_events, 10)
        pacing = str((gemini_analysis or {}).get("pacing", "")).lower()
        if pacing == "fast":
            return min(self.max_events, 8)
        return min(self.max_events, 7)

    def _conflicts_with_selected(self, selected: list[dict[str, Any]], candidate: dict[str, Any]) -> bool:
        raw = candidate["raw"]
        start = float(candidate["start"])
        if any(abs(start - float(item["start"])) < self._minimum_spacing(raw) for item in selected):
            return True
        if self._is_structural_beat(raw):
            return False
        nearby = [item for item in selected if 0.0 <= start - float(item["start"]) <= 3.0]
        if len(nearby) < 2:
            return False
        if self._is_ui_accent(raw) and all(self._is_ui_accent(item["raw"]) for item in nearby[-2:]):
            return len(nearby) >= 4
        return True

    def _can_keep_protected_conflict(self, selected: list[dict[str, Any]], candidate: dict[str, Any]) -> bool:
        raw = candidate["raw"]
        start = float(candidate["start"])
        if not self._is_selling_point_or_motion_design_beat(raw):
            return False
        for item in selected:
            distance = abs(start - float(item["start"]))
            if distance < 0.16:
                return False
            if distance < self._minimum_spacing(raw) and self._same_sound_role(raw, item["raw"]):
                return False
        nearby = [item for item in selected if 0.0 <= start - float(item["start"]) <= 2.0]
        return len(nearby) < 3

    def _same_sound_role(self, first: dict[str, Any], second: dict[str, Any]) -> bool:
        first_role = str(first.get("sfx_type") or first.get("sound_role") or first.get("attention_role") or "").lower()
        second_role = str(second.get("sfx_type") or second.get("sound_role") or second.get("attention_role") or "").lower()
        return bool(first_role and second_role and first_role == second_role)

    def _skip_group(self, group: list[dict[str, Any]], reason: str) -> None:
        for item in group:
            self._record_event_selection(item["event_id"], "skipped", reason)
            self._record_skipped_event(item["raw"], item["raw"].get("_commercial_decision"), reason)

    def _record_event_selection(self, event_id: str, status: str, reason: str) -> None:
        self.event_selection_notes.append(
            {
                "event_id": event_id,
                "status": status,
                "reason": reason,
            }
        )

    def _record_skipped_event(self, raw: dict[str, Any], decision: Any, reason: str) -> None:
        if decision is None:
            decision = commercial_value_decision(raw, self._event_text(raw))
        entry = decision_report_entry(raw, decision, "skipped", reason)
        event_key = (entry.get("event_id"), entry.get("timestamp_ms"), entry.get("reason"))
        existing = {
            (item.get("event_id"), item.get("timestamp_ms"), item.get("reason"))
            for item in self.skipped_events
        }
        if event_key not in existing:
            self.skipped_events.append(entry)

    def _plan_sfx_events(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        sfx_events = plan.get("sfx_events") if isinstance(plan.get("sfx_events"), list) else None
        if sfx_events is None:
            sfx_events = plan.get("events") if isinstance(plan.get("events"), list) else []
        normalized = []
        for raw in sfx_events:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            if "start" not in item and "timestamp_ms" in item:
                item["start"] = self._raw_start_seconds(item)
            if "duration" not in item and "duration_ms" in item:
                item["duration"] = max(0.001, self._safe_float(item.get("duration_ms"), 0.0) / 1000.0)
            if "why_effective" not in item and item.get("value_justification"):
                item["why_effective"] = item.get("value_justification")
            if "label" not in item and item.get("sfx_category"):
                item["label"] = item.get("sfx_category")
            normalized.append(item)
        return normalized

    def _planner_skipped_events(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        skipped = plan.get("skipped_events") if isinstance(plan.get("skipped_events"), list) else []
        entries = []
        for raw in skipped:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            if "start" not in item and "timestamp_ms" in item:
                item["start"] = self._raw_start_seconds(item)
            decision = commercial_value_decision(item, self._event_text(item))
            reason = str(item.get("skip_reason") or item.get("reason") or "planner skipped this moment")
            entries.append(decision_report_entry(item, decision, "planner_skipped", reason))
        return entries

    def _bounded_duration(self, raw: dict[str, Any]) -> float:
        try:
            requested = float(raw.get("duration", 0.8))
        except (TypeError, ValueError):
            requested = self._duration_fallback(raw)
        if requested <= 0:
            requested = self._duration_fallback(raw)

        text = self._event_text(raw)
        motion_duration = self._safe_float(raw.get("motion_duration"), 0.0)
        if motion_duration > 0:
            requested = max(requested, motion_duration)
        action_type = str(raw.get("action_type") or "").lower()
        sync_point = str(raw.get("sync_point") or "").lower()
        attention_role = str(raw.get("attention_role") or "").lower()
        if action_type == "transition" or attention_role == "transition":
            return max(0.65, min(2.20, requested))
        if action_type == "continuous":
            return max(0.80, min(2.60, requested))
        if action_type in {"instant", "ui"} or sync_point in {"contact", "impact", "ui_feedback"}:
            return max(0.40, min(1.35, requested))
        if attention_role == "hook":
            return max(0.55, min(1.80, requested))
        if any(word in text for word in ("megaphone", "callout", "shout", "yell", "voice", "speech")):
            return max(0.45, min(1.25, requested))
        if any(word in text for word in ("sting", "scratch", "clap", "slate", "click", "pop", "ding", "chime")):
            return max(0.45, min(1.55, requested))
        if any(word in text for word in ("splash", "water", "surf", "sand", "whoosh", "cinematic", "rush", "smoke")):
            return max(0.75, min(2.60, requested))
        if self._is_long_tail_sfx(raw):
            return max(0.70, min(2.60, requested))
        if any(word in text for word in ("emotional", "wonder", "soft", "gentle", "shimmer")):
            return max(0.60, min(2.10, requested))
        return max(0.55, min(2.40, requested))

    def _bounded_duration_with_visual_hint(
        self,
        raw: dict[str, Any],
        start: float,
        gemini_analysis: dict | None,
    ) -> float:
        duration = self._bounded_duration(raw)
        hint = self._gemini_duration_hint(start, gemini_analysis)
        if hint is None:
            return duration
        hinted_raw = dict(raw)
        hinted_raw["duration"] = (duration * 0.55) + (hint * 0.45)
        return self._bounded_duration(hinted_raw)

    def _gemini_duration_hint(self, start: float, gemini_analysis: dict | None) -> float | None:
        moment = self._nearest_gemini_moment(start, gemini_analysis, max_distance=0.18)
        if not moment:
            return None
        hint = self._safe_float(moment.get("duration_hint"), 0.0)
        end = self._safe_float(moment.get("end"), 0.0)
        time_value = self._safe_float(moment.get("time"), start)
        if hint <= 0 and end > time_value:
            hint = end - time_value
        if hint <= 0:
            return None
        return max(0.45, min(2.6, hint))

    def _duration_fallback(self, raw: dict[str, Any]) -> float:
        text = self._event_text(raw)
        if any(word in text for word in ("megaphone", "callout", "shout", "yell", "voice", "speech")):
            return 0.9
        if any(word in text for word in ("sting", "scratch", "clap", "slate", "click", "pop", "ding", "chime")):
            return 0.95
        if any(word in text for word in ("splash", "water", "surf", "sand", "whoosh", "cinematic", "rush", "smoke")):
            return 1.35
        if self._is_long_tail_sfx(raw):
            return 1.35
        if any(word in text for word in ("emotional", "wonder", "soft", "gentle", "shimmer")):
            return 1.15
        return 1.05

    def _is_long_tail_sfx(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return any(
            word in text
            for word in (
                "whoosh",
                "splash",
                "water",
                "surf",
                "sand",
                "skid",
                "screech",
                "tire",
                "engine",
                "cinematic",
                "impact",
                "rush",
                "smoke",
                "burst",
            )
        )

    def _is_overclustered(self, events: list[SFXEvent], start: float, raw: dict[str, Any]) -> bool:
        return False

    def _has_attention_purpose(self, raw: dict[str, Any]) -> bool:
        trigger = str(raw.get("visual_trigger") or "").strip().lower()
        purpose = " ".join(
            str(raw.get(key, ""))
            for key in ("why_effective", "attention_role", "label", "event_id", "prompt")
        ).strip().lower()
        if len(trigger) < 8:
            return False
        vague_trigger_words = (
            "nice moment",
            "cool shot",
            "visual change",
            "scene change",
            "b-roll",
            "something happens",
        )
        if self._is_vague_visual_trigger(trigger) or any(word in trigger for word in vague_trigger_words):
            return False
        return len(purpose) >= 6 and not self._is_vague_event_rationale(str(raw.get("why_effective") or "").lower())

    def _has_professional_sound_design_intent(self, raw: dict[str, Any]) -> bool:
        role = str(raw.get("sound_role") or "").strip().lower()
        material = str(raw.get("sound_source_material") or "").strip().lower()
        layer_intent = str(raw.get("layer_intent") or "").strip().lower()
        if role in {"", "none", "sound", "sfx", "accent", "generic"}:
            return False
        if len(material) < 6 or self._is_generic_sfx_prompt(material):
            return False
        if layer_intent and self._is_vague_event_rationale(layer_intent):
            return False
        return True

    def _is_vague_visual_trigger(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "visual moment",
                "visual change",
                "scene change",
                "interesting moment",
                "nice moment",
                "cool shot",
                "b-roll",
                "something happens",
                "visible action",
                "generic action",
                "画面变化",
                "视觉变化",
                "有动作",
                "普通动作",
            )
        )

    def _is_vague_event_rationale(self, text: str) -> bool:
        if not text:
            return False
        return any(
            word in text
            for word in (
                "makes the video better",
                "adds polish",
                "adds energy",
                "improves engagement",
                "more interesting",
                "enhances the moment",
                "helps the video",
                "can make the beat more tactile",
                "naturally implies a sound",
                "提升视频",
                "增加质感",
                "更有趣",
                "增强节奏",
                "提升吸引力",
                "让画面更好",
            )
        )

    def _event_budget(
        self,
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
        plan: dict[str, Any] | None = None,
    ) -> int:
        # 预算策略：音乐本身不怕，主要担心的是"口播/人声"被音效盖过。
        # - 有持续对话/人声：降预算，避免音效在语句之间来回抢
        # - 纯音乐/纯音效：不额外降预算
        audio = analysis.audio
        budget = max(0, self.max_events)

        # 有人声音轨 ≥ 40% 覆盖 — 这是"口播密集"视频，保守一点
        if self._audio_has_prominent_speech(analysis):
            budget = min(budget, max(2, budget // 2))
        return budget

    def _audio_has_prominent_speech(self, analysis: VideoAnalysis) -> bool:
        # 口播/人声检测（启发式）：
        # - 音频活跃比例高（≥35%），且没有被判断为"纯音乐" — 很可能是口播
        # - 在没有可靠语音分类器的情况下，这是保守够用的信号
        audio = analysis.audio
        if not audio.has_audio:
            return False
        active_ratio = audio.coverage or 0.0
        if audio.has_music and audio.music_confidence >= 0.6:
            # 高置信度是纯音乐 → 不是口播
            return False
        return active_ratio >= 0.35

    def _gemini_usable_moment_count(self, gemini_analysis: dict | None) -> int:
        if not gemini_analysis:
            return 0
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        sound_actions = (
            gemini_analysis.get("sound_actions") if isinstance(gemini_analysis.get("sound_actions"), list) else []
        )
        times: list[float] = []
        count = 0
        for moment in moments:
            if (
                isinstance(moment, dict)
                and str(moment.get("priority", "")).lower() != "low"
                and str(moment.get("type", "")).lower() != "ignore"
                and self._remember_distinct_time(times, self._safe_float(moment.get("time"), -1.0))
            ):
                count += 1
        for action in sound_actions:
            if (
                isinstance(action, dict)
                and str(action.get("priority", "")).lower() != "low"
                and self._remember_distinct_time(times, self._safe_float(action.get("time"), -1.0))
            ):
                count += 1
        return count

    def _gemini_high_value_moment_count(self, gemini_analysis: dict | None) -> int:
        if not gemini_analysis:
            return 0
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        sound_actions = (
            gemini_analysis.get("sound_actions") if isinstance(gemini_analysis.get("sound_actions"), list) else []
        )
        times: list[float] = []
        count = 0
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            text = " ".join(
                str(moment.get(key, ""))
                for key in (
                    "type",
                    "sync_point",
                    "structural_role",
                    "action_type",
                    "attention_role",
                    "visible_trigger",
                    "motion",
                    "sound_opportunity",
                )
            ).lower()
            structural = str(moment.get("structural_role", "")).lower() not in {"", "none", "supporting"}
            if (
                str(moment.get("priority", "")).lower() == "high"
                or structural
                or self._text_has_sound_action(text)
                or self._text_has_commercial_or_product_value(text)
            ) and self._remember_distinct_time(times, self._safe_float(moment.get("time"), -1.0)):
                count += 1
        for action in sound_actions:
            if (
                isinstance(action, dict)
                and str(action.get("priority", "")).lower() != "low"
                and self._remember_distinct_time(times, self._safe_float(action.get("time"), -1.0))
            ):
                count += 1
        return count

    def _remember_distinct_time(self, times: list[float], time_value: float, tolerance: float = 0.35) -> bool:
        if time_value < 0:
            return True
        if any(abs(time_value - existing) <= tolerance for existing in times):
            return False
        times.append(time_value)
        return True

    def _looks_static_or_single_image(
        self,
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
        plan: dict[str, Any] | None = None,
    ) -> bool:
        visual_read = plan.get("visual_read") if plan and isinstance(plan.get("visual_read"), dict) else {}
        plan_text = " ".join(
            str(visual_read.get(key, ""))
            for key in ("summary", "sound_design_strategy", "motion_or_transition_notes")
        ).lower()
        motion_words = (
            "motion",
            "move",
            "moving",
            "transition",
            "cut",
            "swipe",
            "tap",
            "impact",
            "reveal",
            "zoom",
            "pan",
            "animate",
            "animation",
        )
        plan_has_motion = any(word in plan_text for word in motion_words)
        if not gemini_analysis:
            static_words = ("static", "still image", "single image", "photo", "poster", "slideshow", "one image")
            return any(word in plan_text for word in static_words) and not plan_has_motion
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        usable = [
            moment
            for moment in moments
            if isinstance(moment, dict)
            and str(moment.get("priority", "")).lower() != "low"
            and str(moment.get("type", "")).lower() != "ignore"
        ]
        action_like = [
            moment
            for moment in usable
            if str(moment.get("action_type", "")).lower() in {"instant", "continuous", "transition", "ui"}
            or str(moment.get("sync_point", "")).lower()
            in {"contact", "impact", "splash", "skid_peak", "motion_peak", "ui_feedback", "section_change"}
        ]
        text = " ".join(
            str(gemini_analysis.get(key, ""))
            for key in ("summary", "video_type", "primary_goal", "sound_strategy")
        ).lower() + " " + plan_text
        static_words = ("static", "still image", "single image", "photo", "poster", "slideshow", "one image")
        if any(word in text for word in static_words):
            return len(action_like) <= 1 and not plan_has_motion
        if visual_read.get("is_static_or_near_static") is True:
            return len(action_like) == 0 and not plan_has_motion
        return len(analysis.scene_times) <= 1 and len(usable) <= 2 and not action_like

    def _minimum_spacing(self, raw: dict[str, Any]) -> float:
        if self._is_ui_accent(raw) or self._is_structural_beat(raw):
            return 0.28
        return 0.35

    def _too_dense(self, events: list[SFXEvent], start: float, raw: dict[str, Any]) -> bool:
        if self._is_structural_beat(raw):
            return False
        window = 3.0
        nearby = [event for event in events if 0 <= start - event.start <= window]
        if len(nearby) < 2:
            return False
        if self._is_ui_accent(raw) and all(self._is_ui_event(event) for event in nearby[-2:]):
            return len(nearby) >= 4
        return True

    def _is_ui_event(self, event: SFXEvent) -> bool:
        text = " ".join(
            [event.event_id, event.label, event.visual_trigger, event.why_effective, event.prompt]
        ).lower()
        return any(
            word in text
            for word in (
                "ui",
                "app",
                "tap",
                "button",
                "click",
                "ding",
                "pop",
                "cta",
                "install",
                "download",
                "purchase",
                "buy",
            )
        )

    def _prominent_mix_gain(self, mix_gain: float, raw: dict[str, Any]) -> float:
        text = self._event_text(raw)
        is_ui_accent = self._is_ui_accent(raw)
        structural_words = (
            "hook",
            "reveal",
            "title",
            "premise",
            "pivot",
            "cut",
            "sting",
            "impact",
            "splash",
            "screech",
            "skid",
            "whoosh",
            "cta",
            "brand",
            "ui",
            "app",
            "tap",
            "button",
            "click",
            "ding",
            "pop",
            "install",
            "download",
            "purchase",
            "buy",
            "price",
            "offer",
            "discount",
            "sale",
            "deal",
            "coupon",
            "promo",
            "selling point",
            "value proposition",
            "价格",
            "优惠",
            "折扣",
            "卖点",
            "到手价",
            "限时",
            "立减",
            "满减",
            "包邮",
            "下单",
        )
        delicate_words = ("dialogue", "emotional", "soft", "gentle", "subtle", "delicate")
        if is_ui_accent:
            mix_gain = max(mix_gain, 1.25)
        if any(word in text for word in structural_words):
            mix_gain = max(mix_gain, 0.95)
        if (
            not is_ui_accent
            and any(word in text for word in delicate_words)
            and not any(word in text for word in ("hook", "impact", "screech"))
        ):
            mix_gain = min(mix_gain, 0.8)
        return max(0.2, min(2.5, mix_gain))

    def _is_ui_accent(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return any(
            word in text
            for word in (
                "ui",
                "app",
                "tap",
                "button",
                "click",
                "ding",
                "pop",
                "cta",
                "install",
                "download",
                "purchase",
                "buy",
                "price",
                "offer",
                "discount",
                "sale",
                "deal",
                "coupon",
                "promo",
                "free shipping",
                "价格",
                "优惠",
                "折扣",
                "券",
                "包邮",
                "下单",
                "购买",
                "立即",
            )
        )

    def _is_structural_beat(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return any(
            word in text
            for word in (
                "hook",
                "title",
                "premise",
                "pivot",
                "reveal",
                "transition",
                "cta",
                "brand",
                "ending",
                "result",
                "punchline",
                "success",
            )
        ) or self._is_commercial_text_beat(raw) or self._is_product_appearance_beat(raw) or self._is_selling_point_or_motion_design_beat(raw)

    def _is_early_attention_beat(self, raw: dict[str, Any], start: float) -> bool:
        if start > 15.0:
            return False
        return (
            self._is_structural_beat(raw)
            or self._is_product_appearance_beat(raw)
            or self._is_commercial_text_beat(raw)
            or self._is_sound_producing_action(raw)
        )

    def _is_product_appearance_beat(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return any(
            word in text
            for word in (
                "product",
                "product reveal",
                "product appears",
                "product enters",
                "product shown",
                "hero product",
                "packshot",
                "package reveal",
                "brand reveal",
                "item appears",
                "main item",
                "主商品",
                "商品",
                "产品",
                "宝贝",
                "货品",
                "包装",
                "外观",
                "主图",
                "亮相",
                "出现",
                "展示",
                "露出",
                "上新",
                "品牌露出",
            )
        )

    def _is_commercial_text_beat(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return self._text_has_commercial_or_product_value(text)

    def _is_selling_point_or_motion_design_beat(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return self._text_has_selling_point_value(text) or self._text_has_motion_design_value(text)

    def _text_has_commercial_or_product_value(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "product",
                "product reveal",
                "product appears",
                "product enters",
                "product shown",
                "hero product",
                "packshot",
                "package reveal",
                "brand reveal",
                "item appears",
                "main item",
                "price",
                "pricing",
                "offer",
                "discount",
                "sale",
                "deal",
                "coupon",
                "promo",
                "promotion",
                "limited time",
                "save",
                "free shipping",
                "selling point",
                "value proposition",
                "benefit",
                "feature highlight",
                "cta text",
                "call to action",
                "$",
                "%",
                "价格",
                "优惠",
                "折扣",
                "卖点",
                "亮点",
                "到手价",
                "限时",
                "立减",
                "满减",
                "包邮",
                "领取",
                "下单",
                "购买",
                "立即",
                "券",
                "元",
                "￥",
                "主商品",
                "商品",
                "产品",
                "宝贝",
                "货品",
                "包装",
                "外观",
                "主图",
                "亮相",
                "出现",
                "展示",
                "露出",
                "上新",
                "品牌露出",
            )
        )

    def _text_has_selling_point_value(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "selling_point",
                "selling point",
                "key benefit",
                "benefit reveal",
                "feature highlight",
                "feature_reveal",
                "value proposition",
                "proof point",
                "comparison",
                "before after",
                "before/after",
                "result reveal",
                "demo result",
                "performance",
                "quality proof",
                "trust cue",
                "guarantee",
                "limited offer",
                "cta emphasis",
                "卖点",
                "核心卖点",
                "亮点",
                "优势",
                "功效",
                "效果",
                "对比",
                "前后对比",
                "结果展示",
                "功能",
                "保障",
                "优惠点",
                "利益点",
                "种草点",
            )
        )

    def _text_has_motion_design_value(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "motion_design",
                "motion design",
                "animation",
                "animated",
                "dynamic text",
                "kinetic typography",
                "sticker animation",
                "graphic animation",
                "pop-in",
                "pop in",
                "bounce",
                "scale up",
                "scale-up",
                "zoom",
                "zoom-in",
                "slide in",
                "slide-in",
                "swipe",
                "wipe",
                "transition landing",
                "motion peak",
                "movement accent",
                "speed ramp",
                "match cut",
                "动效",
                "动画",
                "弹出",
                "弹入",
                "弹跳",
                "放大",
                "缩放",
                "滑入",
                "划入",
                "扫入",
                "转场",
                "卡点",
                "落点",
                "运动峰值",
            )
        )

    def _is_sound_producing_action(self, raw: dict[str, Any]) -> bool:
        return self._text_has_sound_action(self._event_text(raw))

    def _text_has_sound_action(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "tap",
                "click",
                "press",
                "button",
                "swipe",
                "drag",
                "type",
                "typing",
                "keyboard",
                "mouse",
                "contact",
                "impact",
                "hit",
                "strike",
                "punch",
                "kick",
                "drop",
                "fall",
                "land",
                "bounce",
                "clap",
                "snap",
                "pop",
                "ding",
                "chime",
                "bell",
                "open",
                "close",
                "shut",
                "door",
                "drawer",
                "lid",
                "cap",
                "zip",
                "zipper",
                "tear",
                "rip",
                "unwrap",
                "unbox",
                "package",
                "pour",
                "splash",
                "spray",
                "water",
                "steam",
                "sizzle",
                "fry",
                "chop",
                "cut",
                "slice",
                "stir",
                "shake",
                "crack",
                "break",
                "crunch",
                "footstep",
                "walk",
                "run",
                "jump",
                "skid",
                "screech",
                "engine",
                "car",
                "vehicle",
                "wheel",
                "tire",
                "whoosh",
                "swish",
                "woosh",
                "碰",
                "撞",
                "敲",
                "打",
                "拍",
                "点",
                "点击",
                "按",
                "按下",
                "滑",
                "滑动",
                "拖拽",
                "落下",
                "掉落",
                "放下",
                "弹",
                "打开",
                "关闭",
                "开合",
                "盖子",
                "拉链",
                "撕",
                "拆",
                "开箱",
                "倒",
                "泼",
                "喷",
                "水",
                "滋滋",
                "煎",
                "切",
                "剁",
                "搅拌",
                "摇",
                "碎",
                "破",
                "脚步",
                "走",
                "跑",
                "跳",
                "刹车",
                "轮胎",
                "汽车",
                "引擎",
                "划过",
                "呼啸",
            )
        )

    def _is_speech_masking_sfx(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        return any(
            word in text
            for word in (
                "megaphone",
                "callout",
                "call out",
                "shout",
                "yell",
                "voice",
                "speech",
                "director says",
                "says cut",
            )
        )

    def _event_text(self, raw: dict[str, Any]) -> str:
        return " ".join(
            str(raw.get(key, ""))
            for key in (
                "event_id",
                "scene_id",
                "sfx_type",
                "sfx_category",
                "effect_type",
                "type",
                "label",
                "selling_point",
                "motion_design",
                "motion_design_role",
                "visual_trigger",
                "motion",
                "sync_point",
                "attention_role",
                "action_type",
                "readable_text",
                "product_or_brand",
                "material_cues",
                "sound_role",
                "sound_source_material",
                "layer_intent",
                "expected_perceptual_effect",
                "why_effective",
                "sound_opportunity",
                "prompt",
            )
        ).lower()

    def _sfx_type(self, raw: dict[str, Any]) -> str:
        explicit = str(raw.get("sfx_type") or raw.get("effect_type") or raw.get("sound_family") or "").strip().lower()
        normalized = explicit.replace("-", "_").replace(" ", "_")
        aliases = {
            "foley": "diegetic_foley",
            "real_foley": "diegetic_foley",
            "actual_event": "diegetic_foley",
            "real_event": "diegetic_foley",
            "diegetic": "diegetic_foley",
            "designed": "designed_effect",
            "special_effect": "designed_effect",
            "effect": "designed_effect",
            "transition": "transition_effect",
            "ui": "ui_feedback",
            "cta": "text_cta_accent",
            "text": "text_cta_accent",
            "emotional": "emotional_sweetener",
            "sweetener": "emotional_sweetener",
        }
        if normalized in {
            "diegetic_foley",
            "designed_effect",
            "transition_effect",
            "ui_feedback",
            "text_cta_accent",
            "emotional_sweetener",
            "rhythm_motif",
        }:
            return normalized
        if normalized in aliases:
            return aliases[normalized]

        text = self._event_text(raw)
        action_type = str(raw.get("action_type") or "").lower()
        sound_role = str(raw.get("sound_role") or raw.get("sound_role_hint") or "").lower()
        if self._is_ui_accent(raw):
            return "ui_feedback"
        if self._is_commercial_text_beat(raw):
            return "text_cta_accent"
        if action_type == "transition" or "transition" in sound_role or "transition" in text:
            return "transition_effect"
        if self._text_has_motion_design_value(text):
            return "transition_effect" if any(word in text for word in ("transition", "转场", "swipe", "wipe", "slide")) else "designed_effect"
        if "rhythm" in sound_role or "motif" in sound_role:
            return "rhythm_motif"
        if any(word in sound_role for word in ("emotion", "sweetener", "comedic")):
            return "emotional_sweetener"
        if self._is_sound_producing_action(raw):
            return "diegetic_foley"
        return "designed_effect"

    def _align_start(
        self,
        start: float,
        raw: dict[str, Any],
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
    ) -> float:
        allows_lead_in = self._allows_lead_in(raw)
        gemini_times = self._gemini_candidate_times(gemini_analysis)
        if allows_lead_in:
            matching_gemini_time = self._matching_gemini_time(start, raw, gemini_analysis)
            if matching_gemini_time is not None:
                return matching_gemini_time

            gemini_time = self._nearest_time(start, gemini_times, max_distance=0.08)
            if gemini_time is not None:
                return gemini_time

        else:
            voted_time = self._voted_alignment_time(start, raw, analysis, gemini_analysis)
            if voted_time is not None:
                return voted_time

        if self._is_scene_synced_beat(raw):
            if allows_lead_in:
                scene = self._nearest_time(start, analysis.scene_times, max_distance=0.10)
                if scene is not None:
                    return scene

        # B —— 对 instant/tap/click/pop-in 类事件主动用 motion_peak 对齐，
        # 容忍度放宽到 200ms，优先选"start 之后的第一个"。
        if self._can_use_transient_for_alignment(raw):
            local_times: list[float] = list(analysis.motion_times) + list(analysis.audio.transient_times)
            if local_times:
                # 优先 start 之后的最近
                after = [t for t in local_times if 0.0 <= t - start <= 0.20]
                if after:
                    return min(after)
                near = self._nearest_time(start, local_times, max_distance=0.15)
                if near is not None:
                    return near

        text = " ".join(
            str(raw.get(key, ""))
            for key in ("label", "visual_trigger", "why_effective", "event_id")
        ).lower()
        if any(word in text for word in ("cta", "button", "tap", "click", "download", "buy", "purchase", "install")):
            return start
        return start

    def _allows_lead_in(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        action_type = str(raw.get("action_type") or "").lower()
        sync_point = str(raw.get("sync_point") or "").lower()
        if action_type == "transition" or sync_point == "section_change":
            return True
        return any(
            word in text
            for word in (
                "transition",
                "whoosh bridge",
                "riser",
                "swell",
                "build",
                "lead-in",
                "anticipation",
                "bridge into",
            )
        )

    def _voted_alignment_time(
        self,
        start: float,
        raw: dict[str, Any],
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
    ) -> float | None:
        evidences = [{"source": "gpt_plan", "time": start}]

        gemini_time = self._matching_later_gemini_time(start, raw, gemini_analysis, max_distance=0.45)
        if gemini_time is not None:
            evidences.append({"source": "gemini_video", "time": gemini_time})

        local_time = self._matching_later_local_time(start, raw, analysis, max_distance=0.35)
        if local_time is not None:
            evidences.append({"source": "local_video_audio", "time": local_time})

        voted_time = self._best_evidence_cluster_time(evidences, tolerance=0.12)
        if voted_time is not None:
            return max(start, voted_time)
        return None

    def _matching_later_local_time(
        self,
        start: float,
        raw: dict[str, Any],
        analysis: VideoAnalysis,
        max_distance: float,
    ) -> float | None:
        local_times = []
        if self._is_scene_synced_beat(raw):
            local_times.extend(analysis.scene_times)
        if self._is_sound_producing_action(raw):
            local_times.extend(analysis.motion_times)
        if self._can_use_transient_for_alignment(raw):
            local_times.extend(analysis.audio.transient_times)
        return self._nearest_later_time(start, local_times, max_distance=max_distance)

    def _best_evidence_cluster_time(
        self,
        evidences: list[dict[str, Any]],
        tolerance: float,
    ) -> float | None:
        if len(evidences) < 2:
            return None
        best_cluster = []
        for evidence in evidences:
            center = self._safe_float(evidence.get("time"), -999.0)
            cluster = [
                item
                for item in evidences
                if abs(self._safe_float(item.get("time"), -999.0) - center) <= tolerance
            ]
            sources = {str(item.get("source")) for item in cluster}
            if len(sources) < 2:
                continue
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        if not best_cluster:
            return None
        return sum(self._safe_float(item.get("time"), 0.0) for item in best_cluster) / len(best_cluster)

    def _can_use_transient_for_alignment(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        sync_point = str(raw.get("sync_point") or "").lower()
        action_type = str(raw.get("action_type") or "").lower()
        if self._is_ui_accent(raw):
            return True
        if action_type in {"instant", "ui"}:
            return True
        if sync_point in {"contact", "impact", "ui_feedback", "motion_peak"}:
            return True
        return any(word in text for word in ("contact", "impact", "hit", "tap", "click", "pop", "ding", "clap"))

    def _is_scene_synced_beat(self, raw: dict[str, Any]) -> bool:
        text = self._event_text(raw)
        scene_words = (
            "cut",
            "scene cut",
            "title",
            "card",
            "text appears",
            "caption",
            "readable",
            "reveal",
            "transition",
            "cta",
            "brand",
            "logo",
            "price",
            "offer",
            "discount",
            "sale",
            "deal",
            "coupon",
            "selling point",
            "value proposition",
            "价格",
            "优惠",
            "折扣",
            "卖点",
            "到手价",
            "限时",
        )
        action_words = (
            "contact",
            "impact",
            "splash",
            "skid",
            "screech",
            "hit",
            "tap",
            "swipe",
            "click",
            "drop",
            "land",
            "motion peak",
            "peak motion",
        )
        return any(word in text for word in scene_words) and not any(word in text for word in action_words)

    def _matching_gemini_time(
        self,
        start: float,
        raw: dict[str, Any],
        gemini_analysis: dict | None,
    ) -> float | None:
        if not gemini_analysis:
            return None
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        event_tokens = self._text_tokens(
            " ".join(
                str(raw.get(key, ""))
                for key in (
                    "label",
                    "visual_trigger",
                    "sync_point",
                    "attention_role",
                    "action_type",
                    "why_effective",
                )
            )
        )
        best_time = None
        best_score = 0.0
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            moment_time = self._safe_float(moment.get("time"), -999.0)
            distance = abs(start - moment_time)
            if distance > 0.28:
                continue
            moment_tokens = self._text_tokens(
                " ".join(
                    str(moment.get(key, ""))
                    for key in (
                        "type",
                        "sync_point",
                        "structural_role",
                        "action_type",
                        "attention_role",
                        "visible_trigger",
                        "motion",
                        "sound_opportunity",
                    )
                )
            )
            overlap = len(event_tokens & moment_tokens)
            if overlap <= 0:
                continue
            score = overlap - (distance * 2.0)
            if score > best_score:
                best_score = score
                best_time = moment_time
        return best_time

    def _matching_later_gemini_time(
        self,
        start: float,
        raw: dict[str, Any],
        gemini_analysis: dict | None,
        max_distance: float,
    ) -> float | None:
        if not gemini_analysis:
            return None
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        event_tokens = self._text_tokens(
            " ".join(
                str(raw.get(key, ""))
                for key in (
                    "label",
                    "visual_trigger",
                    "sync_point",
                    "attention_role",
                    "action_type",
                    "why_effective",
                )
            )
        )
        best_time = None
        best_score = 0.0
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            moment_time = self._safe_float(moment.get("time"), -999.0)
            distance = moment_time - start
            if distance < 0.0 or distance > max_distance:
                continue
            moment_tokens = self._text_tokens(
                " ".join(
                    str(moment.get(key, ""))
                    for key in (
                        "type",
                        "sync_point",
                        "structural_role",
                        "action_type",
                        "attention_role",
                        "visible_trigger",
                        "motion",
                        "sound_opportunity",
                    )
                )
            )
            overlap = len(event_tokens & moment_tokens)
            if overlap <= 0:
                continue
            score = overlap + (1.0 if str(moment.get("priority", "")).lower() == "high" else 0.0) - distance
            if score > best_score:
                best_score = score
                best_time = moment_time
        return best_time

    def _text_tokens(self, text: str) -> set[str]:
        stopwords = {
            "the",
            "and",
            "with",
            "that",
            "this",
            "from",
            "into",
            "when",
            "where",
            "visual",
            "sound",
            "effect",
            "video",
            "moment",
        }
        normalized = []
        for char in text.lower():
            normalized.append(char if char.isalnum() else " ")
        return {token for token in "".join(normalized).split() if len(token) >= 3 and token not in stopwords}

    def _near_gemini_avoid(
        self,
        start: float,
        raw: dict[str, Any],
        gemini_analysis: dict | None,
    ) -> bool:
        if not gemini_analysis or self._is_structural_beat(raw):
            return False
        avoid = gemini_analysis.get("avoid") if isinstance(gemini_analysis.get("avoid"), list) else []
        for item in avoid:
            if not isinstance(item, dict):
                continue
            if abs(start - self._safe_float(item.get("time"), -999.0)) <= 0.30:
                return True
        return False

    def _nearest_gemini_moment(
        self,
        start: float,
        gemini_analysis: dict | None,
        max_distance: float,
    ) -> dict | None:
        if not gemini_analysis:
            return None
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        best = None
        best_distance = max_distance
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            distance = abs(start - self._safe_float(moment.get("time"), -999.0))
            if distance <= best_distance:
                best = moment
                best_distance = distance
        return best

    def _gemini_candidate_times(self, gemini_analysis: dict | None) -> list[float]:
        if not gemini_analysis:
            return []
        moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
        times = []
        for moment in moments:
            if not isinstance(moment, dict):
                continue
            if str(moment.get("priority", "")).lower() == "low":
                continue
            if str(moment.get("type", "")).lower() == "ignore":
                continue
            try:
                times.append(float(moment.get("time")))
            except (TypeError, ValueError):
                continue
        return times

    def _nearest_time(self, start: float, times: list[float], max_distance: float) -> float | None:
        if not times:
            return None
        nearest = min(times, key=lambda value: abs(value - start))
        if abs(nearest - start) <= max_distance:
            return nearest
        return None

    def _nearest_later_time(self, start: float, times: list[float], max_distance: float) -> float | None:
        candidates = [value for value in times if 0.0 <= value - start <= max_distance]
        if not candidates:
            return None
        return min(candidates, key=lambda value: value - start)

    def _near_existing_transient(self, audio: AudioAnalysis, start: float, window: float = 0.25) -> bool:
        if not audio.has_audio:
            return False
        return any(abs(start - value) <= window for value in audio.transient_times)

    def _active_audio_region_at(self, audio: AudioAnalysis, start: float) -> AudioRegion | None:
        if not audio.has_audio:
            return None
        for region in audio.active_regions:
            if region.start - 0.08 <= start <= region.end + 0.08:
                return region
        return None

    def _event_start_key(self, item: dict[str, Any]) -> float:
        if not isinstance(item, dict):
            return 0.0
        return self._raw_start_seconds(item)

    def _raw_start_seconds(self, item: dict[str, Any]) -> float:
        if "start" in item:
            return self._safe_float(item.get("start"), 0.0)
        if "timestamp_ms" in item:
            return self._safe_float(item.get("timestamp_ms"), 0.0) / 1000.0
        return self._safe_float(item.get("time"), 0.0)

    def _safe_float(self, value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _safe_int(self, value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _normalize_sfx_prompt(self, prompt: str, raw: dict[str, Any] | None = None) -> str:
        clean = " ".join(prompt.strip().split())
        raw = raw or {}
        material_override = str(raw.get("sound_source_material") or "").strip()
        if self._is_generic_sfx_prompt(clean):
            material = material_override or self._sound_material_hint(self._event_text(raw) or clean)
            trigger = str(raw.get("visual_trigger") or raw.get("label") or "the visible event").strip()
            clean = f"{material} matched to {trigger}, close-mic, specific, short, and naturally timed"
        elif material_override and material_override.lower() not in clean.lower():
            clean = f"{clean.rstrip('.')} Source material: {material_override}"
        return clean.rstrip(".") + "."

    def _is_generic_sfx_prompt(self, prompt: str) -> bool:
        text = prompt.lower()
        generic_words = (
            "whoosh",
            "swoosh",
            "swish",
            "woosh",
            "hum",
            "buzz",
            "riser",
            "swell",
            "ding",
            "chime",
            "pop",
            "generic",
            "simple accent",
            "clean accent",
            "bright accent",
            "tasteful accent",
            "short foley accent",
        )
        if not any(word in text for word in generic_words):
            return False
        specific_words = (
            "glass",
            "screen",
            "finger",
            "paper",
            "cardboard",
            "plastic",
            "package",
            "metal",
            "wood",
            "fabric",
            "cloth",
            "liquid",
            "water",
            "food",
            "camera",
            "cash",
            "register",
            "stamp",
            "keyboard",
            "button",
            "label",
            "zipper",
            "tape",
            "coin",
            "phone",
            "包装",
            "塑料",
            "纸",
            "纸盒",
            "金属",
            "玻璃",
            "布料",
            "水",
            "食物",
            "相机",
        )
        return not any(word in text for word in specific_words)

    def _sound_material_hint(self, text: str) -> str:
        lower = text.lower()
        if any(word in lower for word in ("price", "offer", "discount", "coupon", "cta", "buy", "purchase", "价格", "优惠", "券", "下单", "购买", "立即")):
            return "a soft paper stamp plus a small cash-register tick, clean and restrained"
        if any(word in lower for word in ("product", "package", "packshot", "box", "unbox", "unwrap", "label", "商品", "产品", "包装", "开箱", "露出")):
            return "subtle plastic packaging crinkle with a light cardboard box tap"
        if any(word in lower for word in ("phone", "screen", "ui", "tap", "button", "click", "手机", "屏幕", "点击", "按钮")) or " app " in f" {lower} ":
            return "a dry fingertip tap on glass with a tiny tactile haptic tick"
        if any(word in lower for word in ("metal", "clasp", "buckle", "key", "coin", "金属", "扣", "硬币")):
            return "a small metallic clasp click with a short natural ring"
        if any(word in lower for word in ("paper", "card", "title", "text", "sticker", "纸", "卡片", "文字", "贴纸")):
            return "a crisp paper card flick or rubber-stamp tap with a short tail"
        if any(word in lower for word in ("water", "liquid", "pour", "splash", "spray", "水", "液体", "倒", "泼", "喷")):
            return "a close-mic liquid splash or pour with natural droplets"
        if any(word in lower for word in ("food", "cook", "chop", "cut", "crunch", "sizzle", "食物", "切", "剁", "脆", "煎")):
            return "real kitchen foley such as a crisp chop, crunch, or light sizzle"
        if any(word in lower for word in ("cloth", "fabric", "fashion", "clothes", "布", "衣服", "服装")):
            return "a soft fabric rustle or sleeve brush, close and natural"
        if any(word in lower for word in ("camera", "photo", "shot", "zoom", "相机", "拍照", "镜头")):
            return "a compact camera shutter tick with a soft lens click"
        if any(word in lower for word in ("car", "vehicle", "tire", "engine", "汽车", "轮胎", "引擎")):
            return "real vehicle Foley such as a tight tire grip, latch click, or brief engine texture"
        return "a concrete close-mic object Foley sound matched to the visible material and action"

    def _decision(self, events: list[SFXEvent], music_plan: MusicPlan | None) -> str:
        if events and music_plan:
            return "ADD_SFX_MUSIC"
        if events:
            return "ADD_SFX"
        if music_plan:
            return "ADD_MUSIC"
        return "NO_ACTION"

    def _upload_if_needed(self, video_path: Path) -> tuple[str | None, str | None]:
        if not self.upload:
            return None, None
        return RemoteUploader().upload_video(video_path)
