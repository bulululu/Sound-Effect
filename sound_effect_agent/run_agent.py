from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sound_effect_agent.agent import SoundEffectAgent
from sound_effect_agent.llm_client import DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL
from sound_effect_agent.renderer import render_cache_dir, render_with_sfx
from sound_effect_agent.uploader import RemoteUploader


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Detect short-ad SFX nodes, match labels, and recall effects.")
    parser.add_argument("video", help="Public video URL, or a local video path with --upload-local.")
    parser.add_argument("--library", default=str(default_library_csv(root)), help="SFX library CSV path.")
    parser.add_argument("--output", default=str(root / "runs" / "latest_result.json"), help="Output JSON path.")
    parser.add_argument("--node-model", default=DEFAULT_GEMINI_MODEL, help="Model for first-round video node detection.")
    parser.add_argument("--match-model", default=DEFAULT_GPT_MODEL, help="Model for second-round SFX tag matching.")
    parser.add_argument("--min-confidence", type=float, default=0.55, help="Minimum node confidence to keep.")
    parser.add_argument("--recall-limit", type=int, default=3, help="Number of effects to recall per node.")
    parser.add_argument("--upload-local", action="store_true", help="Upload a local video path before sending it to the model.")
    parser.add_argument("--no-frame-context", action="store_true", help="Do not extract node frames for the second prompt.")
    parser.add_argument("--summary", action="store_true", help="Print a compact summary instead of the full JSON payload.")
    parser.add_argument("--render", action="store_true", help="Render a video with top recalled SFX mixed over the original audio.")
    parser.add_argument("--render-output", default=str(root / "runs" / "latest_with_sfx.mp4"), help="Rendered video path.")
    parser.add_argument("--sfx-volume", type=float, default=1.0, help="Global multiplier for added SFX tracks after intensity volume.")
    parser.add_argument("--upload-result", action="store_true", help="Upload the rendered video and print its URL.")
    parser.add_argument("--pipeline", choices=["two_stage"], default="two_stage", help="Prompt pipeline to run.")
    args = parser.parse_args()

    video_url = args.video
    local_path = Path(args.video)
    if local_path.exists():
        if not args.upload_local:
            raise SystemExit("Local video paths require --upload-local so the model can read a URL.")
        video_url = RemoteUploader().upload_to_sg(local_path)
    else:
        local_path = None

    agent = SoundEffectAgent(
        library_csv=Path(args.library),
        work_dir=root,
        node_model=args.node_model,
        match_model=args.match_model,
        min_confidence=args.min_confidence,
        recall_limit=args.recall_limit,
        use_frame_context=not args.no_frame_context,
        pipeline_mode=args.pipeline,
    )
    result = agent.run(video_url, output_path=Path(args.output), frame_source=local_path)
    rendered_url = None
    rendered_path = None
    if args.render:
        source_video = local_path or render_cache_dir(video_url, root / "runs" / "frame_cache") / "source.mp4"
        rendered_path = Path(args.render_output)
        render_with_sfx(
            source_video=source_video,
            result=result,
            output_video=rendered_path,
            cache_dir=render_cache_dir(video_url, root / "runs" / "render_cache"),
            sfx_volume=args.sfx_volume,
        )
        result["rendered_video"] = str(rendered_path)
        if args.upload_result:
            rendered_url = RemoteUploader().upload_to_sg(rendered_path)
            result["rendered_url"] = rendered_url
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.summary:
        summary = {
            "output": args.output,
            "pipeline": args.pipeline,
            "video_duration": result.get("video_duration"),
            "rendered_video": str(rendered_path) if rendered_path else None,
            "rendered_url": rendered_url,
            "nodes": [
                [node.get("node_type"), node.get("timestamp"), node.get("confidence")]
                for node in result.get("filtered_nodes", [])
            ],
            "top_effects": [
                (item.get("recalled_effects") or [{}])[0].get("sfx_id")
                for item in result.get("result", [])
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


def default_library_csv(root: Path) -> Path:
    return root / "library" / "sfx_library.csv"


if __name__ == "__main__":
    main()
