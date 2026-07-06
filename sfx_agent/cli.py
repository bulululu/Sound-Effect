from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL
from .pipeline import SFXAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Add only new SFX/music to a video with GPT-5 + ElevenLabs.")
    parser.add_argument("video", help="Input video URL or local video path.")
    parser.add_argument("--work-root", default="runs", help="Directory for agent run artifacts.")
    parser.add_argument("--gpt-model", default=DEFAULT_GPT_MODEL, help="GPT-5 model name for timeline planning.")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help="Gemini model name for direct video analysis.")
    parser.add_argument("--max-events", type=int, default=12, help="Maximum SFX events to add.")
    parser.add_argument("--sfx-offset-ms", type=int, default=0, help="Global SFX timing offset in milliseconds. Positive delays SFX.")
    parser.add_argument("--skip-music", action="store_true", help="Do not call V2M even when source music is missing.")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload final rendered video and return uploaded_url.",
    )
    parser.add_argument("--upload-input", action="store_true", help="Upload input video first and send that stable URL to Gemini.")
    parser.add_argument(
        "--analysis-mode",
        choices=["frames", "video", "gemini-video"],
        default="frames",
        help="frames: GPT plans from frame board. video/gemini-video: Gemini analyzes video, GPT plans audio.",
    )
    parser.add_argument("--video-url", help="Public/video-service URL to send to Gemini when using --analysis-mode video.")
    args = parser.parse_args()

    agent = SFXAgent(
        work_root=Path(args.work_root).resolve(),
        gpt_model=args.gpt_model,
        max_events=args.max_events,
        upload=args.upload,
        upload_input=args.upload_input,
        add_music=not args.skip_music,
        analysis_mode=args.analysis_mode,
        video_url=args.video_url,
        gemini_model=args.gemini_model,
        sfx_offset_ms=args.sfx_offset_ms,
    )
    result = agent.run(args.video)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
