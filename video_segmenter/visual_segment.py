#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_segmenter import VisualSceneSegmenter


def main():
    parser = argparse.ArgumentParser(description="纯视觉场景完整分段工具")
    parser.add_argument("video_path", help="输入视频文件路径")
    parser.add_argument("--output", "-o", default="visual_segments.json", help="输出 JSON 路径")
    parser.add_argument("--clips-dir", help="输出分段 mp4 的目录")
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

    segmenter = VisualSceneSegmenter(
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
    result = segmenter.segment(args.video_path, verbose=True)
    segmenter.export(result, args.output)

    clip_paths = []
    if args.clips_dir:
        clip_paths = segmenter.cut_clips(result, args.clips_dir)
        print(f"分段视频已保存: {args.clips_dir}")

    summary = {
        "json": args.output,
        "clips_dir": args.clips_dir,
        "clip_count": len(clip_paths),
        "sum_segment_durations": round(
            sum(seg.duration for seg in result["segments"]), 3
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
