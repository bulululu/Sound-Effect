#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_segmenter import VisualSceneSegmenter


def build_segmenter(args) -> VisualSceneSegmenter:
    return VisualSceneSegmenter(
        frame_diff_threshold=args.frame_diff_threshold,
        hist_threshold=args.hist_threshold,
        downsample_factor=args.downsample,
        pyscene_threshold=args.pyscene_threshold,
        secondary_pyscene_threshold=args.secondary_pyscene_threshold,
        pyscene_min_scene_len_sec=args.pyscene_min_scene_len,
        ffmpeg_scene_threshold=args.ffmpeg_scene_threshold,
        min_segment_sec=args.min_segment_sec,
        boundary_merge_sec=args.boundary_merge_sec,
        secondary_pyscene_min_distance_sec=args.secondary_pyscene_min_distance_sec,
        ffmpeg_min_distance_sec=args.ffmpeg_min_distance_sec,
        opencv_min_distance_sec=args.opencv_min_distance_sec,
        opencv_onset_ratio=args.opencv_onset_ratio,
        opencv_onset_window_sec=args.opencv_onset_window_sec,
        action_merge_hist_threshold=args.action_merge_hist_threshold,
        action_merge_mad_threshold=args.action_merge_mad_threshold,
        action_merge_window_sec=args.action_merge_window_sec,
        action_merge_short_segment_sec=args.action_merge_short_segment_sec,
    )


def main():
    parser = argparse.ArgumentParser(description="批量纯视觉视频分段")
    parser.add_argument("--video-dir", default="videos_raw", help="输入视频目录")
    parser.add_argument("--output-dir", default="segmentation_results", help="输出目录")
    parser.add_argument("--pattern", default="*.mp4", help="视频文件匹配模式")
    parser.add_argument("--suffix", default="visual_clean", help="输出文件名后缀")
    parser.add_argument("--pyscene-threshold", type=float, default=15.0)
    parser.add_argument("--secondary-pyscene-threshold", type=float, default=12.0)
    parser.add_argument("--pyscene-min-scene-len", type=float, default=0.25)
    parser.add_argument("--ffmpeg-scene-threshold", type=float, default=0.25)
    parser.add_argument("--frame-diff-threshold", type=float, default=25.0)
    parser.add_argument("--hist-threshold", type=float, default=0.35)
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--min-segment-sec", type=float, default=0.3)
    parser.add_argument("--boundary-merge-sec", type=float, default=0.12)
    parser.add_argument("--secondary-pyscene-min-distance-sec", type=float, default=0.3)
    parser.add_argument("--ffmpeg-min-distance-sec", type=float, default=0.45)
    parser.add_argument("--opencv-min-distance-sec", type=float, default=0.75)
    parser.add_argument("--opencv-onset-ratio", type=float, default=0.72)
    parser.add_argument("--opencv-onset-window-sec", type=float, default=0.7)
    parser.add_argument("--action-merge-hist-threshold", type=float, default=0.28)
    parser.add_argument("--action-merge-mad-threshold", type=float, default=50.0)
    parser.add_argument("--action-merge-window-sec", type=float, default=5.0)
    parser.add_argument("--action-merge-short-segment-sec", type=float, default=1.0)
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(video_dir.glob(args.pattern))
    if not videos:
        raise SystemExit(f"没有找到视频: {video_dir / args.pattern}")

    segmenter = build_segmenter(args)
    summary = []
    for index, video_path in enumerate(videos, 1):
        base = video_path.stem
        json_path = output_dir / f"{base}_{args.suffix}_segments.json"
        clips_dir = output_dir / f"{base}_{args.suffix}_clips"

        print("\n" + "=" * 72)
        print(f"[{index}/{len(videos)}] {video_path}")
        print("=" * 72)
        try:
            result = segmenter.segment(str(video_path), verbose=True)
            segmenter.export(result, str(json_path))
            clip_paths = segmenter.cut_clips(result, str(clips_dir))
            item = {
                "video": str(video_path),
                "json": str(json_path),
                "clips_dir": str(clips_dir),
                "duration_sec": round(result["duration_sec"], 3),
                "num_segments": len(result["segments"]),
                "sum_segment_durations": round(
                    sum(seg.duration for seg in result["segments"]), 3
                ),
                "num_clips": len(clip_paths),
            }
            print(
                f"DONE {base}: {item['num_segments']} clips, "
                f"sum={item['sum_segment_durations']}s"
            )
        except Exception as exc:
            item = {"video": str(video_path), "error": str(exc)}
            print(f"FAILED {base}: {exc}")
        summary.append(item)

    summary_path = output_dir / f"{args.suffix.upper()}_BATCH_SUMMARY.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"批量摘要已保存: {summary_path}")
    for item in summary:
        if "error" in item:
            print(f"ERROR {item['video']}: {item['error']}")
        else:
            print(
                f"{Path(item['video']).stem}: {item['num_clips']} clips, "
                f"duration={item['duration_sec']}s -> {item['clips_dir']}"
            )


if __name__ == "__main__":
    main()
