import json
import os
import subprocess
from typing import Dict, List, Optional

import cv2

from .datatypes import Segment
from .ffmpeg_scene_detector import FFmpegSceneDetector
from .pyscenedetect_detector import PySceneDetectAdapter
from .signal_detector import SignalDetector


class VisualSceneSegmenter:
    """Full-video visual scene partitioning.

    This segmenter is intentionally limited to visual scene-change signals:
    PySceneDetect, ffmpeg scene detection, and OpenCV frame/histogram diffs.
    It returns continuous segments that cover the whole video.
    """

    def __init__(
        self,
        frame_diff_threshold: float = 25.0,
        hist_threshold: float = 0.35,
        downsample_factor: int = 1,
        pyscene_threshold: float = 15.0,
        secondary_pyscene_threshold: float = 12.0,
        pyscene_min_scene_len_sec: float = 0.25,
        ffmpeg_scene_threshold: float = 0.25,
        min_segment_sec: float = 0.3,
        boundary_merge_sec: float = 0.12,
        secondary_pyscene_min_distance_sec: float = 0.3,
        ffmpeg_min_distance_sec: float = 0.45,
        opencv_min_distance_sec: float = 0.75,
        opencv_onset_ratio: float = 0.72,
        opencv_onset_window_sec: float = 0.7,
        action_merge_hist_threshold: float = 0.28,
        action_merge_mad_threshold: float = 50.0,
        action_merge_window_sec: float = 5.0,
        action_merge_short_segment_sec: float = 1.0,
        transition_max_segment_sec: float = 0.95,
        transition_frame_diff_threshold: float = 14.0,
        transition_min_high_ratio: float = 0.65,
        use_pyscenedetect: bool = True,
        use_secondary_pyscenedetect: bool = True,
        use_ffmpeg_scene: bool = True,
        use_opencv_diff: bool = True,
    ):
        self.signal_detector = SignalDetector(
            frame_diff_threshold=frame_diff_threshold,
            hist_threshold=hist_threshold,
        )
        self.frame_diff_threshold = frame_diff_threshold
        self.hist_threshold = hist_threshold
        self.pyscene_detector = PySceneDetectAdapter(
            threshold=pyscene_threshold,
            min_scene_len=pyscene_min_scene_len_sec,
        )
        self.secondary_pyscene_detector = PySceneDetectAdapter(
            threshold=secondary_pyscene_threshold,
            min_scene_len=pyscene_min_scene_len_sec,
        )
        self.ffmpeg_scene_detector = FFmpegSceneDetector(
            scene_threshold=ffmpeg_scene_threshold
        )
        self.downsample_factor = downsample_factor
        self.min_segment_sec = min_segment_sec
        self.boundary_merge_sec = boundary_merge_sec
        self.secondary_pyscene_min_distance_sec = secondary_pyscene_min_distance_sec
        self.ffmpeg_min_distance_sec = ffmpeg_min_distance_sec
        self.opencv_min_distance_sec = opencv_min_distance_sec
        self.opencv_onset_ratio = opencv_onset_ratio
        self.opencv_onset_window_sec = opencv_onset_window_sec
        self.action_merge_hist_threshold = action_merge_hist_threshold
        self.action_merge_mad_threshold = action_merge_mad_threshold
        self.action_merge_window_sec = action_merge_window_sec
        self.action_merge_short_segment_sec = action_merge_short_segment_sec
        self.transition_max_segment_sec = transition_max_segment_sec
        self.transition_frame_diff_threshold = transition_frame_diff_threshold
        self.transition_min_high_ratio = transition_min_high_ratio
        self.use_pyscenedetect = use_pyscenedetect
        self.use_secondary_pyscenedetect = use_secondary_pyscenedetect
        self.use_ffmpeg_scene = use_ffmpeg_scene
        self.use_opencv_diff = use_opencv_diff

    def segment(self, video_path: str, verbose: bool = True) -> Dict:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        fps, total_frames, total_duration = self._probe_video(video_path)
        boundary_sources: Dict[str, List[float]] = {
            "pyscenedetect": [],
            "pyscenedetect_secondary": [],
            "ffmpeg_scene": [],
            "opencv_diff": [],
            "transition_hint": [],
        }

        if verbose:
            print("=" * 60)
            print(f"视觉场景分段: {os.path.basename(video_path)}")
            print(f"FPS: {fps:.2f}, frames: {total_frames}, duration: {total_duration:.3f}s")
            print("=" * 60)

        if self.use_pyscenedetect and self.pyscene_detector.is_available():
            scenes = self.pyscene_detector.detect_scenes(video_path, fps)
            for scene in scenes:
                boundary_sources["pyscenedetect"].append(scene["start_time"])
                boundary_sources["pyscenedetect"].append(scene["end_time"])
            if verbose:
                print(f"PySceneDetect scenes: {len(scenes)}")
        elif self.use_pyscenedetect and verbose:
            print("PySceneDetect unavailable, skipped")

        if (
            self.use_secondary_pyscenedetect
            and self.secondary_pyscene_detector.is_available()
        ):
            scenes = self.secondary_pyscene_detector.detect_scenes(video_path, fps)
            for scene in scenes:
                boundary_sources["pyscenedetect_secondary"].append(scene["start_time"])
                boundary_sources["pyscenedetect_secondary"].append(scene["end_time"])
            if verbose:
                print(f"Secondary PySceneDetect scenes: {len(scenes)}")

        if self.use_ffmpeg_scene:
            scenes = self.ffmpeg_scene_detector.detect_scenes(video_path, fps)
            boundary_sources["ffmpeg_scene"] = [scene["time"] for scene in scenes]
            if verbose:
                print(f"ffmpeg scene boundaries: {len(scenes)}")

        signals = []
        if self.use_opencv_diff:
            signals, boundary_frames = self._detect_opencv_visual_boundaries(
                video_path, fps
            )
            boundary_sources["opencv_diff"] = [frame / fps for frame in boundary_frames]
            if verbose:
                print(f"OpenCV sampled signals: {len(signals)}")
                print(f"OpenCV diff boundaries: {len(boundary_frames)}")

        boundaries = self._merge_boundaries(
            boundary_sources,
            total_duration=total_duration,
        )
        merged_boundaries = boundaries
        boundaries = self._filter_same_action_boundaries(
            video_path,
            boundaries,
            boundary_sources,
            total_duration,
        )
        boundaries = self._recover_short_hard_cut_boundaries(
            video_path,
            boundaries,
            merged_boundaries,
            boundary_sources,
            total_duration,
        )
        boundaries = self._adjust_transition_start_boundaries(
            boundaries,
            boundary_sources,
            total_duration,
        )
        boundaries = self._adjust_similar_boundary_forward(
            video_path,
            boundaries,
            boundary_sources,
            total_duration,
        )
        boundaries = self._drop_too_close_boundaries(boundaries, total_duration)
        segments = self._boundaries_to_segments(boundaries, fps)
        segments = self._mark_transition_segments(
            video_path,
            segments,
            boundary_sources,
            total_duration,
        )
        segments = self._merge_adjacent_transition_segments(segments)
        boundaries = self._segments_to_boundaries(segments)

        if verbose:
            print(f"Final full-cover visual segments: {len(segments)}")
            for i, seg in enumerate(segments, 1):
                print(
                    f"  [{i:02d}] {seg.start_time:6.3f}s - {seg.end_time:6.3f}s "
                    f"({seg.duration:6.3f}s) {seg.label}"
                )

        return {
            "video": video_path,
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": total_duration,
            "boundary_sources": boundary_sources,
            "accepted_boundaries": boundaries,
            "segments": segments,
            "signals": signals,
        }

    def export(self, result: Dict, output_path: str) -> None:
        data = {
            "video": result["video"],
            "fps": round(result["fps"], 3),
            "total_frames": result["total_frames"],
            "duration_sec": round(result["duration_sec"], 3),
            "num_segments": len(result["segments"]),
            "sum_segment_durations": round(
                sum(seg.duration for seg in result["segments"]), 3
            ),
            "boundary_sources": {
                key: [round(value, 3) for value in values]
                for key, values in result["boundary_sources"].items()
            },
            "accepted_boundaries": [
                round(value, 3) for value in result["accepted_boundaries"]
            ],
            "segments": [
                {
                    "id": i + 1,
                    "start_time": round(seg.start_time, 3),
                    "end_time": round(seg.end_time, 3),
                    "duration": round(seg.duration, 3),
                    "start_frame": seg.start_frame,
                    "end_frame": seg.end_frame,
                    "label": seg.label,
                }
                for i, seg in enumerate(result["segments"])
            ],
        }

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"JSON结果已保存: {output_path}")

    def cut_clips(self, result: Dict, output_dir: str) -> List[str]:
        os.makedirs(output_dir, exist_ok=True)
        for filename in os.listdir(output_dir):
            if filename.startswith("segment_") and filename.endswith(".mp4"):
                os.remove(os.path.join(output_dir, filename))
        outputs = []
        has_audio = self._has_audio_stream(result["video"])
        for i, seg in enumerate(result["segments"], 1):
            label_suffix = "_transition" if seg.label == "transition" else ""
            output_path = os.path.join(
                output_dir,
                f"segment_{i:03d}_{seg.start_time:.3f}s_{seg.end_time:.3f}s{label_suffix}.mp4",
            )
            command = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                result["video"],
            ]
            if has_audio:
                filter_complex = (
                    f"[0:v:0]trim=start_frame={seg.start_frame}:end_frame={seg.end_frame},"
                    "setpts=PTS-STARTPTS[v];"
                    f"[0:a:0]atrim=start={seg.start_time:.6f}:end={seg.end_time:.6f},"
                    "asetpts=PTS-STARTPTS[a]"
                )
                command.extend(
                    [
                        "-filter_complex",
                        filter_complex,
                        "-map",
                        "[v]",
                        "-map",
                        "[a]",
                    ]
                )
            else:
                filter_complex = (
                    f"[0:v:0]trim=start_frame={seg.start_frame}:end_frame={seg.end_frame},"
                    "setpts=PTS-STARTPTS[v]"
                )
                command.extend(["-filter_complex", filter_complex, "-map", "[v]"])

            command.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-movflags",
                    "+faststart",
                    output_path,
                ]
            )
            subprocess.run(command, check=True)
            outputs.append(output_path)
        return outputs

    def _merge_boundaries(
        self,
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[float]:
        accepted = self._cluster_times(
            [0.0, total_duration] + boundary_sources["pyscenedetect"],
            total_duration,
        )

        accepted = self._add_supplemental_boundaries(
            accepted,
            self._cluster_times(
                boundary_sources["pyscenedetect_secondary"], total_duration
            ),
            total_duration,
            self.secondary_pyscene_min_distance_sec,
        )
        accepted = self._add_supplemental_boundaries(
            accepted,
            boundary_sources["ffmpeg_scene"],
            total_duration,
            self.ffmpeg_min_distance_sec,
        )
        accepted = self._add_supplemental_boundaries(
            accepted,
            self._cluster_times(boundary_sources["opencv_diff"], total_duration),
            total_duration,
            self.opencv_min_distance_sec,
        )

        cleaned = self._drop_too_close_boundaries(accepted, total_duration)
        cleaned[0] = 0.0
        cleaned[-1] = total_duration
        return cleaned

    def _filter_same_action_boundaries(
        self,
        video_path: str,
        boundaries: List[float],
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[float]:
        if len(boundaries) <= 2:
            return boundaries

        secondary = self._cluster_times(
            boundary_sources.get("pyscenedetect_secondary", []),
            total_duration,
        )
        primary = self._cluster_times(
            boundary_sources.get("pyscenedetect", []),
            total_duration,
        )

        result = [boundaries[0]]
        for index in range(1, len(boundaries) - 1):
            boundary = boundaries[index]
            metrics = self._boundary_visual_metrics(video_path, boundary)
            secondary_distance = self._nearest_distance(boundary, secondary)
            primary_distance = self._nearest_distance(boundary, primary)

            if (
                secondary_distance <= self.boundary_merge_sec
                and self._is_protected_secondary_boundary(
                    boundaries,
                    index,
                    metrics,
                    is_secondary_only=primary_distance > self.boundary_merge_sec,
                )
            ):
                result.append(boundary)
                continue

            if self._is_same_action_boundary(
                boundaries,
                index,
                metrics,
            ):
                continue

            result.append(boundary)

        result.append(boundaries[-1])
        return result

    def _recover_short_hard_cut_boundaries(
        self,
        video_path: str,
        boundaries: List[float],
        merged_boundaries: List[float],
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[float]:
        clustered_sources = {
            key: self._cluster_times(values, total_duration)
            for key, values in boundary_sources.items()
        }
        result = list(boundaries)
        for candidate in merged_boundaries[1:-1]:
            if self._nearest_distance(candidate, result) <= self.boundary_merge_sec:
                continue
            insertion_index = self._insertion_index(result, candidate)
            if insertion_index <= 0 or insertion_index >= len(result):
                continue

            segment_duration = result[insertion_index] - result[insertion_index - 1]
            if segment_duration > 3.0:
                continue

            support = self._boundary_support_count(candidate, clustered_sources)
            if support < 3:
                continue

            stability = self._boundary_stability_metrics(video_path, candidate)
            if stability is None:
                continue

            stable_photo_cut = (
                max(stability["before_motion"], stability["after_motion"]) < 3.0
                and stability["across_motion"] >= 24.0
            )
            short_hard_cut = (
                stability["ratio"] >= 2.3
                and stability["across_motion"] >= 30.0
                and segment_duration <= 2.6
            )
            if not (stable_photo_cut or short_hard_cut):
                continue

            result.insert(insertion_index, candidate)

        return sorted(result)

    def _adjust_transition_start_boundaries(
        self,
        boundaries: List[float],
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[float]:
        source_candidates = self._cluster_times(
            boundary_sources.get("pyscenedetect_secondary", []),
            total_duration,
        )
        opencv = self._cluster_times(
            boundary_sources.get("opencv_diff", []),
            total_duration,
        )
        adjusted = list(boundaries)
        for index in range(1, len(boundaries) - 1):
            boundary = boundaries[index]
            next_boundary = boundaries[index + 1]
            if next_boundary - boundary > 1.05:
                continue
            if self._nearest_distance(boundary, opencv) > self.boundary_merge_sec:
                continue

            inner_candidates = [
                value for value in source_candidates
                if boundary + 0.18 <= value <= min(boundary + 0.5, next_boundary - 0.25)
            ]
            if not inner_candidates:
                continue

            shifted = inner_candidates[0]
            if shifted - adjusted[index - 1] < self.min_segment_sec:
                continue
            if next_boundary - shifted < self.min_segment_sec:
                continue
            adjusted[index] = shifted

        return sorted(adjusted)

    def _adjust_similar_boundary_forward(
        self,
        video_path: str,
        boundaries: List[float],
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[float]:
        primary = self._cluster_times(
            boundary_sources.get("pyscenedetect", []),
            total_duration,
        )
        secondary = self._cluster_times(
            boundary_sources.get("pyscenedetect_secondary", []),
            total_duration,
        )
        ffmpeg = self._cluster_times(
            boundary_sources.get("ffmpeg_scene", []),
            total_duration,
        )
        opencv = self._cluster_times(
            boundary_sources.get("opencv_diff", []),
            total_duration,
        )

        adjusted = list(boundaries)
        remove_boundaries = set()
        for index in range(1, len(boundaries) - 1):
            boundary = adjusted[index]
            next_boundary = adjusted[index + 1]
            prev_boundary = adjusted[index - 1]
            if next_boundary - boundary < 0.9:
                continue
            if boundary - prev_boundary < 0.9:
                continue

            primary_support = self._nearest_distance(boundary, primary) <= self.boundary_merge_sec
            secondary_support = self._nearest_distance(boundary, secondary) <= self.boundary_merge_sec
            ffmpeg_support = self._nearest_distance(boundary, ffmpeg) <= self.boundary_merge_sec
            opencv_support = self._nearest_distance(boundary, opencv) <= self.boundary_merge_sec

            metrics = self._boundary_visual_metrics(video_path, boundary)
            if metrics is None:
                continue

            shifted: Optional[float] = None
            if (
                (primary_support or secondary_support)
                and not ffmpeg_support
                and not opencv_support
                and metrics["hist_diff"] < 0.18
            ):
                next_has_strong_support = (
                    self._nearest_distance(next_boundary, ffmpeg) <= self.boundary_merge_sec
                    or self._nearest_distance(next_boundary, opencv) <= self.boundary_merge_sec
                )
                if next_has_strong_support and next_boundary - boundary <= 2.2:
                    remove_boundaries.add(boundary)
                continue

            if (
                shifted is None
                and opencv_support
                and not primary_support
                and not secondary_support
                and not ffmpeg_support
                and metrics["hist_diff"] >= 0.35
            ):
                shifted = self._find_forward_dissimilar_time(
                    video_path,
                    boundary,
                    min(next_boundary - 0.35, boundary + 0.9),
                )

            if shifted is None:
                continue
            if shifted - boundary < self.min_segment_sec:
                continue
            if next_boundary - shifted < self.min_segment_sec:
                continue
            adjusted.append(shifted)
            boundary_sources.setdefault("transition_hint", []).extend([boundary, shifted])

        return sorted(
            value for value in adjusted
            if value not in remove_boundaries
        )

    def _next_pyscene_candidate(
        self,
        boundary: float,
        next_boundary: float,
        candidates: List[float],
    ) -> Optional[float]:
        inner_candidates = sorted(
            value for value in candidates
            if boundary + 0.25 <= value <= min(boundary + 1.7, next_boundary - 0.35)
        )
        return inner_candidates[-1] if inner_candidates else None

    def _find_forward_dissimilar_time(
        self,
        video_path: str,
        boundary: float,
        search_end: float,
    ) -> Optional[float]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        ref = self._read_frame(cap, int(round(max(0.0, boundary - 0.1) * fps)))
        if ref is None:
            cap.release()
            return None
        ref = cv2.resize(ref, (160, 284))
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)

        start_frame = int(round(boundary * fps))
        end_frame = int(round(search_end * fps))
        for frame in range(start_frame, max(start_frame, end_frame) + 1):
            image = self._read_frame(cap, frame)
            if image is None:
                continue
            image = cv2.resize(image, (160, 284))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mean_abs_diff = float(cv2.absdiff(ref_gray, gray).mean())
            hist_diff = self._histogram_diff(ref, image)
            if mean_abs_diff >= 80.0 or hist_diff >= 0.75:
                cap.release()
                return frame / fps

        cap.release()
        return None

    def _is_protected_secondary_boundary(
        self,
        boundaries: List[float],
        index: int,
        metrics: Optional[Dict],
        is_secondary_only: bool,
    ) -> bool:
        if metrics is None:
            return False
        prev_duration = boundaries[index] - boundaries[index - 1]
        next_duration = boundaries[index + 1] - boundaries[index]
        local_window = boundaries[index + 1] - boundaries[index - 1]
        if (
            metrics["hist_diff"] >= 0.24
            and prev_duration < 0.5
            and next_duration < 1.5
        ):
            return True
        if not is_secondary_only:
            return False
        if local_window < 1.2:
            return False
        if metrics["hist_diff"] >= 0.24:
            return True
        return boundaries[index] < 2.0 and local_window >= 2.0

    def _is_same_action_boundary(
        self,
        boundaries: List[float],
        index: int,
        metrics: Optional[Dict],
    ) -> bool:
        boundary = boundaries[index]
        prev_duration = boundary - boundaries[index - 1]
        next_duration = boundaries[index + 1] - boundary

        if metrics is None:
            return False

        soft_visual_change = (
            metrics["hist_diff"] < 0.225
            and metrics["mean_abs_diff"] < self.action_merge_mad_threshold
            and next_duration < 2.0
            and prev_duration < 2.7
        )
        short_local_change = (
            metrics["hist_diff"] < self.action_merge_hist_threshold
            and metrics["mean_abs_diff"] < 45.0
            and (
                prev_duration < self.action_merge_short_segment_sec
                or next_duration < self.action_merge_short_segment_sec
            )
        )
        local_motion_only = (
            metrics["hist_diff"] < 0.16
            and (
                prev_duration < 0.8
                or next_duration < 0.8
            )
        )
        return (
            soft_visual_change
            or short_local_change
            or local_motion_only
        )

    def _mark_transition_segments(
        self,
        video_path: str,
        segments: List[Segment],
        boundary_sources: Dict[str, List[float]],
        total_duration: float,
    ) -> List[Segment]:
        clustered_sources = {
            key: self._cluster_times(values, total_duration)
            for key, values in boundary_sources.items()
        }

        marked = []
        for index, seg in enumerate(segments):
            label = seg.label
            if self._is_transition_segment(
                video_path,
                segments,
                index,
                clustered_sources,
            ):
                label = "transition"

            marked.append(
                Segment(
                    start_frame=seg.start_frame,
                    end_frame=seg.end_frame,
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    label=label,
                    confidence=seg.confidence,
                )
            )
        return marked

    @staticmethod
    def _merge_adjacent_transition_segments(segments: List[Segment]) -> List[Segment]:
        if not segments:
            return segments

        merged: List[Segment] = []
        for seg in segments:
            if (
                merged
                and merged[-1].label == "transition"
                and seg.label == "transition"
            ):
                prev = merged[-1]
                merged[-1] = Segment(
                    start_frame=prev.start_frame,
                    end_frame=seg.end_frame,
                    start_time=prev.start_time,
                    end_time=seg.end_time,
                    label="transition",
                    confidence=max(prev.confidence, seg.confidence),
                )
                continue
            merged.append(seg)
        return merged

    @staticmethod
    def _segments_to_boundaries(segments: List[Segment]) -> List[float]:
        if not segments:
            return []
        boundaries = [segments[0].start_time]
        boundaries.extend(seg.end_time for seg in segments)
        return boundaries

    def _is_transition_segment(
        self,
        video_path: str,
        segments: List[Segment],
        index: int,
        clustered_sources: Dict[str, List[float]],
    ) -> bool:
        if index <= 0 or index >= len(segments) - 1:
            return False

        segment = segments[index]
        prev_segment = segments[index - 1]
        next_segment = segments[index + 1]

        if segment.duration < 0.25:
            return False

        left_support = self._boundary_support_count(
            segment.start_time,
            clustered_sources,
        )
        right_support = self._boundary_support_count(
            segment.end_time,
            clustered_sources,
        )
        hinted_transition = (
            self._nearest_distance(
                segment.start_time,
                clustered_sources.get("transition_hint", []),
            ) <= self.boundary_merge_sec
            and self._nearest_distance(
                segment.end_time,
                clustered_sources.get("transition_hint", []),
            ) <= self.boundary_merge_sec
            and segment.duration <= 1.8
        )
        if hinted_transition:
            return True

        if segment.duration > self.transition_max_segment_sec:
            return False

        stats = self._segment_motion_stats(
            video_path,
            segment.start_time,
            segment.end_time,
        )
        if stats is None:
            return False

        isolated_transition = (
            prev_segment.duration >= 1.0
            and next_segment.duration >= 1.0
            and left_support >= 2
            and right_support >= 2
            and stats["num_pairs"] >= 4
            and stats["high_frame_ratio"] >= self.transition_min_high_ratio
            and stats["avg_frame_diff"] >= max(16.0, self.transition_frame_diff_threshold)
            and stats["max_frame_diff"] >= 22.0
            and stats["max_hist_diff"] < 0.50
        )
        rapid_transition_run = (
            stats["num_pairs"] >= 4
            and stats["max_frame_diff"] >= 50.0
            and (
                stats["avg_frame_diff"] >= 24.0
                or stats["max_hist_diff"] >= 0.65
                or (
                    stats["high_frame_ratio"] >= 0.85
                    and stats["avg_frame_diff"] >= 15.0
                )
            )
        )
        subtle_transition_effect = (
            stats["num_pairs"] >= 4
            and segment.duration <= 0.95
            and (
                (
                    stats["high_frame_ratio"] >= 0.85
                    and stats["avg_frame_diff"] >= 14.0
                )
                or (
                    stats["max_hist_diff"] >= 0.40
                    and stats["max_frame_diff"] >= 40.0
                )
            )
        )
        dense_ffmpeg_transition = (
            segment.duration <= 0.9
            and self._source_count_inside(
                clustered_sources.get("ffmpeg_scene", []),
                segment.start_time,
                segment.end_time,
            ) >= 2
            and stats["max_frame_diff"] >= 40.0
        )

        return (
            isolated_transition
            or rapid_transition_run
            or subtle_transition_effect
            or dense_ffmpeg_transition
        )

    @staticmethod
    def _source_count_inside(values: List[float], start_time: float, end_time: float) -> int:
        return sum(1 for value in values if start_time <= value <= end_time)

    @staticmethod
    def _has_audio_stream(video_path: str) -> bool:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                video_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return bool(result.stdout.strip())

    def _boundary_support_count(
        self,
        boundary: float,
        clustered_sources: Dict[str, List[float]],
    ) -> int:
        support = 0
        for values in clustered_sources.values():
            if self._nearest_distance(boundary, values) <= self.boundary_merge_sec:
                support += 1
        return support

    @staticmethod
    def _insertion_index(values: List[float], candidate: float) -> int:
        for index, value in enumerate(values):
            if candidate < value:
                return index
        return len(values)

    def _boundary_stability_metrics(
        self,
        video_path: str,
        boundary: float,
    ) -> Optional[Dict]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)

        frames = {
            "before_far": self._read_frame(cap, int(round((boundary - 0.36) * fps))),
            "before_near": self._read_frame(cap, int(round((boundary - 0.12) * fps))),
            "after_near": self._read_frame(cap, int(round((boundary + 0.12) * fps))),
            "after_far": self._read_frame(cap, int(round((boundary + 0.36) * fps))),
        }
        cap.release()

        if any(image is None for image in frames.values()):
            return None

        gray = {}
        for key, image in frames.items():
            resized = cv2.resize(image, (160, 284))
            gray[key] = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        before_motion = float(
            cv2.absdiff(gray["before_far"], gray["before_near"]).mean()
        )
        after_motion = float(
            cv2.absdiff(gray["after_near"], gray["after_far"]).mean()
        )
        across_motion = float(
            cv2.absdiff(gray["before_near"], gray["after_near"]).mean()
        )
        return {
            "before_motion": before_motion,
            "after_motion": after_motion,
            "across_motion": across_motion,
            "ratio": across_motion / max(before_motion, after_motion, 1e-6),
        }

    def _segment_motion_stats(
        self,
        video_path: str,
        start_time: float,
        end_time: float,
    ) -> Optional[Dict]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = max(0, int(round(start_time * fps)))
        end_frame = max(start_frame + 1, int(round(end_time * fps)))
        step_frames = max(1, int(round(fps / 15.0)))

        prev_image = self._read_frame(cap, start_frame)
        if prev_image is None:
            cap.release()
            return None

        prev_image = cv2.resize(prev_image, (160, 284))
        prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY)

        frame_diffs = []
        hist_diffs = []
        for frame in range(start_frame + step_frames, end_frame, step_frames):
            image = self._read_frame(cap, frame)
            if image is None:
                continue

            image = cv2.resize(image, (160, 284))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            frame_diffs.append(float(cv2.absdiff(prev_gray, gray).mean()))
            hist_diffs.append(self._histogram_diff(prev_image, image))

            prev_image = image
            prev_gray = gray

        cap.release()

        if not frame_diffs:
            return None

        high_count = sum(
            1 for value in frame_diffs
            if value >= self.transition_frame_diff_threshold
        )

        return {
            "num_pairs": len(frame_diffs),
            "avg_frame_diff": sum(frame_diffs) / len(frame_diffs),
            "max_frame_diff": max(frame_diffs),
            "max_hist_diff": max(hist_diffs) if hist_diffs else 0.0,
            "high_frame_ratio": high_count / len(frame_diffs),
        }

    @staticmethod
    def _boundary_visual_metrics(video_path: str, boundary: float) -> Optional[Dict]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)

        def read_at(time_sec: float):
            frame = max(0, int(round(time_sec * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            return image if ok else None

        before = read_at(max(0.0, boundary - 0.18))
        after = read_at(boundary + 0.18)
        cap.release()
        if before is None or after is None:
            return None

        before = cv2.resize(before, (160, 284))
        after = cv2.resize(after, (160, 284))
        before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
        mean_abs_diff = float(cv2.absdiff(before_gray, after_gray).mean())

        hist_diff = VisualSceneSegmenter._histogram_diff(before, after)
        return {"hist_diff": hist_diff, "mean_abs_diff": mean_abs_diff}

    @staticmethod
    def _histogram_diff(before, after) -> float:
        hist_diff = 0.0
        for ch in range(3):
            h1 = cv2.calcHist([before], [ch], None, [32], [0, 256])
            h2 = cv2.calcHist([after], [ch], None, [32], [0, 256])
            cv2.normalize(h1, h1)
            cv2.normalize(h2, h2)
            hist_diff += cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
        return hist_diff / 3.0

    @staticmethod
    def _read_frame(cap, frame: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        return image if ok else None

    def _cluster_times(self, values: List[float], total_duration: float) -> List[float]:
        values = sorted(max(0.0, min(total_duration, value)) for value in values)
        clusters = []
        for value in values:
            if not clusters or value - clusters[-1][-1] > self.boundary_merge_sec:
                clusters.append([value])
            else:
                clusters[-1].append(value)
        return [sum(cluster) / len(cluster) for cluster in clusters]

    def _add_supplemental_boundaries(
        self,
        accepted: List[float],
        candidates: List[float],
        total_duration: float,
        min_distance_sec: float,
    ) -> List[float]:
        result = sorted(set(round(value, 6) for value in accepted))
        for candidate in sorted(candidates):
            candidate = max(0.0, min(total_duration, candidate))
            if candidate <= 0.0 or candidate >= total_duration:
                continue
            if self._nearest_distance(candidate, result) < min_distance_sec:
                continue
            result.append(candidate)
            result.sort()
        return result

    def _drop_too_close_boundaries(
        self,
        boundaries: List[float],
        total_duration: float,
    ) -> List[float]:
        result = list(boundaries)
        while True:
            short_idx: Optional[int] = None
            for i in range(len(result) - 1):
                if result[i + 1] - result[i] < self.min_segment_sec:
                    short_idx = i
                    break
            if short_idx is None:
                return result

            left = result[short_idx]
            right = result[short_idx + 1]
            if left <= 0.0:
                result.pop(short_idx + 1)
            elif right >= total_duration:
                result.pop(short_idx)
            else:
                result.pop(short_idx + 1)

    @staticmethod
    def _nearest_distance(value: float, boundaries: List[float]) -> float:
        if not boundaries:
            return float("inf")
        return min(abs(value - boundary) for boundary in boundaries)

    def _detect_opencv_visual_boundaries(
        self,
        video_path: str,
        fps: float,
    ) -> tuple[List[Dict], List[int]]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return [], []

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        frame_idx = 0
        signals = []

        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % self.downsample_factor != 0:
                prev_frame = curr_frame
                prev_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                continue

            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            frame_diff = self.signal_detector.frame_difference(prev_gray, curr_gray)
            hist_diff = self.signal_detector.histogram_diff(prev_frame, curr_frame)
            item = {
                "frame": frame_idx,
                "time": frame_idx / fps,
                "frame_diff": frame_diff,
                "hist_diff": hist_diff,
            }
            signals.append(item)

            prev_frame = curr_frame
            prev_gray = curr_gray

        cap.release()
        boundaries = self._opencv_signals_to_onset_boundaries(signals, fps)
        return signals, boundaries

    def _opencv_signals_to_onset_boundaries(
        self,
        signals: List[Dict],
        fps: float,
    ) -> List[int]:
        boundaries = []
        last_boundary = -10**9
        min_gap_frames = max(1, int(round(self.opencv_min_distance_sec * fps)))

        for index, item in enumerate(signals):
            high_change = (
                item["frame_diff"] > self.frame_diff_threshold
                or item["hist_diff"] > self.hist_threshold
            )
            if not high_change:
                continue

            onset_frame = self._refine_opencv_onset(signals, index, fps)
            if onset_frame - last_boundary < min_gap_frames:
                continue
            boundaries.append(onset_frame)
            last_boundary = onset_frame

        return boundaries

    def _refine_opencv_onset(
        self,
        signals: List[Dict],
        peak_index: int,
        fps: float,
    ) -> int:
        peak = signals[peak_index]
        onset_threshold = max(
            self.hist_threshold * self.opencv_onset_ratio,
            0.08,
        )
        max_back = max(1, int(round(self.opencv_onset_window_sec * fps)))
        start_index = max(0, peak_index - max_back)

        onset_index = peak_index
        for index in range(peak_index, start_index - 1, -1):
            if signals[index]["hist_diff"] >= onset_threshold:
                onset_index = index
                continue
            if peak_index - index >= 2:
                break

        return signals[onset_index]["frame"]

    @staticmethod
    def _boundaries_to_segments(boundaries: List[float], fps: float) -> List[Segment]:
        segments = []
        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            segments.append(
                Segment(
                    start_frame=int(round(start * fps)),
                    end_frame=int(round(end * fps)),
                    start_time=start,
                    end_time=end,
                    label="visual_scene",
                    confidence=1.0,
                )
            )
        return segments

    @staticmethod
    def _probe_video(video_path: str) -> tuple[float, int, float]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                video_path,
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        duration = float(result.stdout.strip())
        return fps, total_frames, duration
