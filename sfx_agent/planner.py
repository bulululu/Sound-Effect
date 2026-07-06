from __future__ import annotations

import json
import os

from .config import DEFAULT_GPT_API_VERSION, DEFAULT_GPT_BASE_URL, DEFAULT_GPT_MODEL
from .llm_client import ChatCompletionsClient
from .commercial import CAUTIOUS_SFX_CATEGORIES, FORBIDDEN_SFX_TERMS, PREFERRED_SFX_CATEGORIES
from .models import AudioAnalysis, AudioRegion, VideoAnalysis
from .utils import parse_json_object


SFX_TYPE_OPTIONS = (
    "diegetic_foley",
    "designed_effect",
    "transition_effect",
    "ui_feedback",
    "text_cta_accent",
    "emotional_sweetener",
    "rhythm_motif",
)

SYNC_POINT_OPTIONS = (
    "contact",
    "impact",
    "motion_peak",
    "readable_reveal",
    "transition_landing",
    "cta",
    "other",
)

SFX_CATEGORY_OPTIONS = PREFERRED_SFX_CATEGORIES + CAUTIOUS_SFX_CATEGORIES


class GPT5TimelinePlanner:
    def __init__(
        self,
        model: str = DEFAULT_GPT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GPT5_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("GPT5_BASE_URL") or DEFAULT_GPT_BASE_URL).rstrip("/")
        self.api_version = api_version or os.environ.get("GPT5_API_VERSION") or DEFAULT_GPT_API_VERSION
        if not self.api_key:
            raise RuntimeError("Set GPT5_API_KEY before planning the sound timeline.")
        self.client = ChatCompletionsClient(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            api_version=self.api_version,
            chat_completions_url=os.environ.get("GPT5_CHAT_COMPLETIONS_URL"),
            endpoint_style=os.environ.get("GPT5_ENDPOINT_STYLE", "azure"),
        )

    def plan_with_image(self, prompt: str, image_url: str) -> dict:
        return self.plan_with_images(prompt, [image_url])

    def plan_with_images(self, prompt: str, image_urls: list[str]) -> dict:
        content = [{"type": "text", "text": prompt}]
        for image_url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        return self._request(content)

    def plan_from_text(self, prompt: str) -> dict:
        content = [{"type": "text", "text": prompt}]
        return self._request(content)

    def _request(self, content: list[dict]) -> dict:
        raw = self.client.create(content, timeout=300)
        return parse_json_object(raw)


def build_planner_prompt(
    analysis: VideoAnalysis,
    max_events: int,
    visual_input: str,
    visual_context: str | None = None,
) -> str:
    info = analysis.info
    scene_text = ", ".join(f"{v:.2f}s" for v in analysis.scene_times[:12]) or "none"
    motion_text = ", ".join(f"{v:.2f}s" for v in analysis.motion_times[:16]) or "none"
    audio_text = format_audio_for_prompt(analysis.audio)
    scene_audio_text = format_scene_audio_for_prompt(analysis)
    visual_context = visual_context or ""
    cap = max(1, min(12, max_events))

    return f"""You add premium micro-SFX to short commercial videos.

Input:
- video: {info.duration:.2f}s {info.width}x{info.height} fps={info.fps} has_audio={info.has_audio}
- scene_cuts: [{scene_text}]
- motion_peaks: [{motion_text}]
- source_audio:
{audio_text}
- scene_audio_map:
{scene_audio_text}
- visual_evidence:
{visual_context}

Your task:
1. Find the strongest VISIBLE moments (tap, slide, pop-in, cut, text reveal, product contact).
2. Add 1 tiny SFX per chosen moment. Sound must match the visible material (glass/paper/fabric/metal/UI).
3. Keep sfx_events <= {cap}.

Hard rules:
- NO SFX unless something VISIBLE happens.
- forbidden styles: {", ".join(FORBIDDEN_SFX_TERMS)}.
- sfx_category from: {", ".join(SFX_CATEGORY_OPTIONS)}.
- sfx_type from: {", ".join(SFX_TYPE_OPTIONS)}.
- sync_point from: {", ".join(SYNC_POINT_OPTIONS)}.
- "prompt" = one concrete physical sound, <250 chars, close-mic dry isolated, English only.
- If source has continuous music or dialogue, max 2 events.

Output ONLY valid JSON, no prose:
{{
  "visual_read": {{"summary": "short", "sound_density": "sparse|balanced|rhythmic|dense", "creative_brief": "the idea", "sound_palette": ["glass", "paper", "tap"], "silence_strategy": "what stays silent"}},
  "decision": "ADD_SFX|NO_SFX",
  "reason": "short",
  "music": {{"needed": true, "description": "one-style instrumental loop, no vocals", "tags": ["advertising", "modern"], "mix_gain": 0.20}},
  "sfx_events": [
    {{"event_id": "lid_tap", "scene_id": "scene_01", "start": 1.25, "duration": 0.35, "label": "fingertip taps glass lid",
      "sfx_type": "diegetic_foley", "sfx_category": "Glass Tick",
      "priority": "high", "intensity": 0.55,
      "visual_trigger": "fingertip taps product glass lid once",
      "sync_point": "contact", "action_type": "instant",
      "sound_role": "micro-accent anchors the product contact",
      "sound_source_material": "fingertip + glass",
      "why_effective": "one tick at a visible contact reads as high-quality craft",
      "prompt": "Dry fingertip tap on thick glass, close-mic, short clean tail, isolated.",
      "mix_gain": 1.15, "generated_seconds": 3.0}}
  ],
  "skipped_events": [{{"start": 2.50, "visual_trigger": "slow product pan", "skip_reason": "silence reads as more premium"}}]
}}
""".strip()


def format_audio_for_prompt(audio: AudioAnalysis) -> str:
    if not audio.has_audio:
        return "- no source audio\n- has_music: False"
    lines = [
        f"- active coverage: {audio.coverage * 100:.0f}%",
        f"- noise floor: {audio.noise_floor_dbfs:.0f} dBFS",
        f"- has_music: {audio.has_music} (conf {audio.music_confidence:.2f})",
    ]
    if audio.active_regions:
        lines.append(
            "- active regions: " + "; ".join(format_audio_region(r) for r in audio.active_regions[:8])
        )
    if audio.transient_times:
        lines.append(
            "- transients: " + ", ".join(f"{t:.2f}s" for t in audio.transient_times[:12])
        )
    if audio.quiet_regions:
        lines.append(
            "- quiet windows: " + "; ".join(format_audio_region(r) for r in audio.quiet_regions[:6])
        )
    return "\n".join(lines)


def format_scene_audio_for_prompt(analysis: VideoAnalysis) -> str:
    windows = scene_windows(analysis.info.duration, analysis.scene_times, max_windows=12)
    if not windows:
        return "- no scene windows"
    lines = []
    for i, (start, end) in enumerate(windows, start=1):
        active = [r for r in analysis.audio.active_regions if _ranges_overlap(start, end, r.start, r.end)]
        transients = [t for t in analysis.audio.transient_times if start <= t < end]
        motion = [m for m in analysis.motion_times if start <= m < end]
        state = _scene_source_audio_state(analysis.audio, active, [], transients, start, end)
        active_text = "; ".join(format_audio_region(r) for r in active[:3]) or "none"
        transient_text = ", ".join(f"{t:.2f}s" for t in transients[:6]) or "none"
        motion_text = ", ".join(f"{t:.2f}s" for t in motion[:6]) or "none"
        lines.append(
            f"- scene_{i:02d} {start:.2f}-{end:.2f}s: state={state}; active={active_text}; "
            f"transients={transient_text}; motion={motion_text}"
        )
    return "\n".join(lines)


def format_audio_region(region: AudioRegion) -> str:
    return f"{region.start:.2f}-{region.end:.2f}s avg{region.avg_dbfs:.0f}dBFS peak{region.peak_dbfs:.0f}dBFS"


def scene_windows(duration: float, scene_times: list[float], max_windows: int) -> list[tuple[float, float]]:
    if duration <= 0:
        return []
    cuts = [0.0]
    for v in scene_times:
        try:
            tv = float(v)
        except (TypeError, ValueError):
            continue
        if 0.08 < tv < duration - 0.08:
            cuts.append(tv)
    cuts.append(duration)
    deduped = []
    for v in sorted(cuts):
        if not deduped or abs(v - deduped[-1]) > 0.12:
            deduped.append(v)
    windows = []
    for start, end in zip(deduped, deduped[1:]):
        if end - start >= 0.18:
            windows.append((start, end))
    return windows[:max_windows]


def _ranges_overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
    return max(start_a, start_b) < min(end_a, end_b)


def _scene_source_audio_state(
    audio: AudioAnalysis,
    active_regions: list[AudioRegion],
    quiet_regions: list[AudioRegion],
    transients: list[float],
    start: float,
    end: float,
) -> str:
    if not audio.has_audio:
        return "none"
    duration = max(0.001, end - start)
    active_duration = sum(max(0.0, min(end, r.end) - max(start, r.start)) for r in active_regions)
    active_ratio = active_duration / duration
    if audio.has_music and active_ratio >= 0.45:
        return "likely_music"
    if transients and active_ratio < 0.35:
        return "likely_existing_sfx"
    if active_ratio >= 0.45:
        return "active_source"
    return "quiet" if active_ratio < 0.20 else "active_source"
