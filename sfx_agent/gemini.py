from __future__ import annotations

import os

from .config import DEFAULT_GEMINI_API_VERSION, DEFAULT_GEMINI_BASE_URL, DEFAULT_GEMINI_MODEL
from .llm_client import ChatCompletionsClient
from .models import VideoAnalysis
from .utils import parse_json_object


class GeminiVideoAnalyzer:
    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str | None = None,
    ):
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GPT5_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY before using Gemini video analysis.")
        self.model = model
        self.video_content_type = os.environ.get("GEMINI_VIDEO_CONTENT_TYPE", "file_url")
        self.video_fps = os.environ.get("GEMINI_VIDEO_FPS")
        endpoint_style = os.environ.get("GEMINI_ENDPOINT_STYLE", "azure")
        self.client = ChatCompletionsClient(
            model=model,
            api_key=key,
            base_url=base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL,
            api_version=api_version or os.environ.get("GEMINI_API_VERSION") or DEFAULT_GEMINI_API_VERSION,
            chat_completions_url=os.environ.get("GEMINI_CHAT_COMPLETIONS_URL"),
            endpoint_style=endpoint_style,
        )

    def analyze(self, video_url: str, analysis: VideoAnalysis) -> dict:
        content = [
            {"type": "text", "text": build_gemini_video_prompt(analysis)},
            self._video_part(video_url),
        ]
        raw = self.client.create(content, timeout=600)
        return parse_json_object(raw)

    def _video_part(self, video_url: str) -> dict:
        if self.video_content_type == "image_url":
            return {"type": "image_url", "image_url": {"url": video_url}}

        file_url = {"mime_type": "video/mp4", "url": video_url}
        if self.video_fps:
            file_url["extra"] = f'{{"videoMetaData":{{"fps":{self.video_fps}}}}}'
        return {"type": "file_url", "file_url": file_url}


def build_gemini_video_prompt(analysis: VideoAnalysis) -> str:
    info = analysis.info
    scene_text = ", ".join(f"{v:.2f}s" for v in analysis.scene_times[:12]) or "none"
    motion_text = ", ".join(f"{v:.2f}s" for v in analysis.motion_times[:16]) or "none"
    scene_window_text = format_scene_windows_for_prompt(analysis.info.duration, analysis.scene_times)

    return f"""You watch the video and report ONLY what is VISIBLE. No sound design, no invention.

Video: {info.duration:.2f}s {info.width}x{info.height} fps={info.fps}
scene_cuts: [{scene_text}]
motion_peaks: [{motion_text}]
scenes_to_check:
{scene_window_text}

What to report:
- For each MOMENT with a clear visible action (tap, slide, pop-in, cut, text appear, product contact, screen change), give: time, visible action, materials, any readable text.
- Mark priority high only if the action is sharp or carries commercial meaning (price, CTA, product reveal).
- Note which moments already have music or dialogue — those are bad places to add SFX.

Output ONLY valid JSON, English, short fields:
{{
  "summary": "one sentence",
  "video_type": "product_ad|app_demo|fashion|unboxing|other",
  "pacing": "slow|medium|fast",
  "moments": [
    {{"time": 1.25, "end": 1.50, "priority": "high",
      "visible_trigger": "fingertip taps product glass lid once",
      "readable_text": "$29.90 or empty",
      "product_or_brand": "skincare jar or empty",
      "material_cues": ["glass", "fingertip"],
      "evidence_confidence": "high"}}
  ],
  "avoid": [{{"time": 2.50, "reason": "continuous music or dialogue already"}}],
  "music_brief": {{"description": "instrumental loop, one style, no vocals", "tags": ["advertising"]}}
}}
""".strip()


def format_gemini_context(result: dict | None) -> str:
    if not result:
        return "Gemini video analysis: not used."
    moments = result.get("moments") if isinstance(result.get("moments"), list) else []
    avoid = result.get("avoid") if isinstance(result.get("avoid"), list) else []
    lines = [
        "Gemini direct-video analysis:",
        f"- summary: {result.get('summary', '')}",
        f"- video_type: {result.get('video_type', '')}",
        f"- type_confidence: {result.get('type_confidence', '')}",
        f"- primary_goal: {result.get('primary_goal', '')}",
        f"- sound_strategy: {result.get('sound_strategy', '')}",
        f"- pacing: {result.get('pacing', '')}",
    ]
    palette = result.get("visual_sound_palette") if isinstance(result.get("visual_sound_palette"), list) else []
    if palette:
        lines.append(f"- visible sound palette evidence: {palette[:10]}")
    scenes = result.get("scenes") if isinstance(result.get("scenes"), list) else []
    if scenes:
        lines.append("- observed scenes:")
        for scene in scenes[:18]:
            if not isinstance(scene, dict):
                continue
            start = _safe_time(scene.get("start"))
            end = _safe_time(scene.get("end"))
            lines.append(
                f"  - {start:.3f}s{f'-{end:.3f}s' if end > start else ''}: "
                f"{scene.get('visual', '')} | text={scene.get('text', '')} | "
                f"product={scene.get('product_or_brand', '')} | audio={scene.get('audio_state', '')}"
            )
    selling_points = result.get("selling_points") if isinstance(result.get("selling_points"), list) else []
    if selling_points:
        lines.append("- selling points / value proposition beats:")
        for item in selling_points[:12]:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"  - {_safe_time(item.get('time')):.3f}s: "
                f"{item.get('text_or_visual', '')} | matters={item.get('why_it_matters', '')} | "
                f"sound={item.get('sound_relevance', '')}"
            )
    motion_design = result.get("motion_design_notes") if isinstance(result.get("motion_design_notes"), list) else []
    if motion_design:
        lines.append("- motion-design / animation beats:")
        for item in motion_design[:12]:
            if not isinstance(item, dict):
                continue
            time = _safe_time(item.get("time"))
            end = _safe_time(item.get("end"))
            lines.append(
                f"  - {time:.3f}s"
                f"{f'-{end:.3f}s' if end > time else ''}: "
                f"{item.get('motion', '')} | sync={item.get('sync_point', '')} | "
                f"sound={item.get('sound_relevance', '')}"
            )
    scene_analysis = result.get("scene_analysis") if isinstance(result.get("scene_analysis"), list) else []
    if scene_analysis:
        lines.append("- scene-by-scene audiovisual analysis:")
        for scene in scene_analysis[:18]:
            if not isinstance(scene, dict):
                continue
            start = _safe_time(scene.get("start"))
            end = _safe_time(scene.get("end"))
            lines.append(
                f"  - {scene.get('scene_id', '') or f'{start:.3f}s'} {start:.3f}s"
                f"{f'-{end:.3f}s' if end > start else ''}: "
                f"changed={scene.get('what_changed_from_previous', '')} | "
                f"purpose={scene.get('scene_purpose', '')} | "
                f"visual={scene.get('visual_summary', '')} | "
                f"selling_point={scene.get('selling_point', '')} | "
                f"motion_design={scene.get('motion_design', '')} | "
                f"source_audio={scene.get('source_audio_state', '')} "
                f"confidence={scene.get('source_audio_confidence', '')} | "
                f"existing_sfx={scene.get('existing_sfx_evidence', '')} | "
                f"opportunities={scene.get('sound_opportunities', [])} | "
                f"silence={scene.get('silence_reason', '')}"
            )
    silence_strategy = str(result.get("silence_strategy") or "").strip()
    if silence_strategy:
        lines.append(f"- silence strategy: {silence_strategy}")
    readable_text = result.get("readable_text_inventory") if isinstance(result.get("readable_text_inventory"), list) else []
    if readable_text:
        lines.append("- readable text / commercial copy:")
        for item in readable_text[:12]:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"  - {_safe_time(item.get('time')):.3f}s confidence={item.get('confidence', '')}: "
                f"{item.get('text', '')} | {item.get('sound_relevance', '')}"
            )
    products = result.get("product_appearances") if isinstance(result.get("product_appearances"), list) else []
    if products:
        lines.append("- product / brand appearances:")
        for item in products[:12]:
            if not isinstance(item, dict):
                continue
            time = _safe_time(item.get("time"))
            end = _safe_time(item.get("end"))
            lines.append(
                f"  - {time:.3f}s"
                f"{f'-{end:.3f}s' if end > time else ''} {item.get('visibility', '')} "
                f"{item.get('product_or_brand', '')}: materials={item.get('material_cues', [])} | "
                f"{item.get('sound_relevance', '')}"
            )
    music = result.get("music_brief") if isinstance(result.get("music_brief"), dict) else {}
    if music:
        lines.append(f"- visual music brief: {music.get('description', '')}; tags={music.get('tags', [])}")
    motifs = result.get("repeated_motifs") if isinstance(result.get("repeated_motifs"), list) else []
    if not motifs:
        motifs = result.get("motifs") if isinstance(result.get("motifs"), list) else []
    if motifs:
        lines.append("- repeated visual motifs:")
        for motif in motifs[:10]:
            if not isinstance(motif, dict):
                continue
            lines.append(
                f"  - motif_id={motif.get('motif_id', '')} policy={motif.get('motif_policy', '')} "
                f"times={motif.get('times', [])}: {motif.get('reason', '') or motif.get('description', '')}"
            )
    sound_actions = result.get("sound_actions") if isinstance(result.get("sound_actions"), list) else []
    if sound_actions:
        lines.append("- sound-producing action inventory:")
        for action in sound_actions[:18]:
            if not isinstance(action, dict):
                continue
            time = _safe_time(action.get("time"))
            end = _safe_time(action.get("end"))
            lines.append(
                f"  - {time:.3f}s"
                f"{f'-{end:.3f}s' if end > time else ''} "
                f"{action.get('priority', '')} {action.get('action_family', '')}: "
                f"{action.get('visible_trigger', '')} | sync={action.get('sync_point', '')} | "
                f"selling_point={action.get('selling_point', '')} | "
                f"motion_design={action.get('motion_design', '')} | "
                f"role_hint={action.get('sound_role_hint', '')} | "
                f"source_material={action.get('source_material_hint', '')} | "
                f"materials={action.get('material_cues', [])} | "
                f"confidence={action.get('evidence_confidence', '')} | "
                f"{action.get('sound_opportunity', '')}"
            )
    if moments:
        lines.append("- candidate visual moments:")
        for moment in moments[:18]:
            time = _safe_time(moment.get("time"))
            end = _safe_time(moment.get("end"))
            duration_hint = _safe_time(moment.get("duration_hint"))
            if duration_hint <= 0 and end > time:
                duration_hint = end - time
            lines.append(
                f"  - {time:.3f}s"
                f"{f'-{end:.3f}s' if end > time else ''} "
                f"{moment.get('priority', '')} {moment.get('type', '')}: "
                f"{moment.get('visible_trigger', '')} | role={moment.get('structural_role', '')} | "
                f"sync={moment.get('sync_point', '')} | action_type={moment.get('action_type', '')} | "
                f"attention={moment.get('attention_role', '')} | "
                f"selling_point={moment.get('selling_point', '')} | "
                f"motion_design={moment.get('motion_design', '')} | "
                f"motif_id={moment.get('motif_id', '')} | motif_policy={moment.get('motif_policy', '')} | "
                f"text={moment.get('readable_text', '')} | product={moment.get('product_or_brand', '')} | "
                f"role_hint={moment.get('sound_role_hint', '')} | "
                f"source_material={moment.get('source_material_hint', '')} | "
                f"materials={moment.get('material_cues', [])} | confidence={moment.get('evidence_confidence', '')} | "
                f"motion_duration={_safe_time(moment.get('motion_duration')):.2f}s | "
                f"duration_hint={duration_hint:.2f}s | "
                f"{moment.get('sound_opportunity', '')}"
            )
    if avoid:
        lines.append("- visual moments to avoid:")
        for item in avoid[:10]:
            lines.append(f"  - {_safe_time(item.get('time')):.3f}s: {item.get('reason', '')}")
    return "\n".join(lines)


def _safe_time(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def format_scene_windows_for_prompt(duration: float, scene_times: list[float], max_windows: int = 18) -> str:
    if duration <= 0:
        return "- no valid scene windows detected"
    cuts = [0.0]
    for value in scene_times:
        try:
            time_value = float(value)
        except (TypeError, ValueError):
            continue
        if 0.08 < time_value < duration - 0.08:
            cuts.append(time_value)
    cuts.append(duration)
    deduped = []
    for value in sorted(cuts):
        if not deduped or abs(value - deduped[-1]) > 0.12:
            deduped.append(value)
    lines = []
    for index, (start, end) in enumerate(zip(deduped, deduped[1:]), start=1):
        if index > max_windows:
            break
        if end - start < 0.18:
            continue
        previous = "opening scene" if index == 1 else "compare against previous scene"
        lines.append(f"- scene_{index:02d}: {start:.3f}-{end:.3f}s ({previous})")
    return "\n".join(lines) if lines else "- no valid scene windows detected"
