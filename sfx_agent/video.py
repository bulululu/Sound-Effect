from __future__ import annotations

import array
import json
import math
import re
import shutil
import subprocess
import sys
import urllib.request
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import AudioAnalysis, AudioRegion, VideoAnalysis, VideoInfo
from .utils import run_cmd


class VideoDownloader:
    def download(self, source: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        local = Path(source).expanduser()
        if local.exists():
            shutil.copy2(local, output_path)
            return output_path

        request = urllib.request.Request(
            source,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
                )
            },
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            output_path.write_bytes(response.read())
        return output_path


class VideoAnalyzer:
    def probe(self, video_path: Path) -> VideoInfo:
        result = run_cmd(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(video_path),
            ]
        )
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration") or 0)
        video_stream = next(s for s in data["streams"] if s.get("codec_type") == "video")
        audio_stream = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
        return VideoInfo(
            duration=duration,
            width=int(video_stream.get("width") or 0),
            height=int(video_stream.get("height") or 0),
            fps=str(video_stream.get("r_frame_rate") or ""),
            has_audio=audio_stream is not None,
        )

    def analyze(self, video_path: Path, run_dir: Path) -> VideoAnalysis:
        info = self.probe(video_path)
        scene_times = self.scene_changes(video_path, info)
        motion_times = self.motion_peaks(video_path, info)
        audio = self.audio_activity(video_path, run_dir, info)
        contact_sheets = self.contact_sheets(video_path, run_dir, info)
        contact_sheet = Path(contact_sheets[0]) if contact_sheets else self.contact_sheet(video_path, run_dir / "analysis_board.jpg", info)
        (run_dir / "video_analysis.json").write_text(
            json.dumps(
                {
                    "info": asdict(info),
                    "scene_times": scene_times,
                    "motion_times": motion_times,
                    "audio": asdict(audio),
                    "contact_sheet": str(contact_sheet),
                    "contact_sheets": [str(item) for item in contact_sheets],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return VideoAnalysis(
            info=info,
            scene_times=scene_times,
            motion_times=motion_times,
            audio=audio,
            contact_sheet=str(contact_sheet),
            contact_sheets=[str(item) for item in contact_sheets],
        )

    def audio_activity(self, video_path: Path, run_dir: Path, info: VideoInfo) -> AudioAnalysis:
        if not info.has_audio or info.duration <= 0:
            return AudioAnalysis(
                has_audio=False,
                active_regions=[],
                quiet_regions=[AudioRegion(0.0, max(0.0, info.duration), -96.0, -96.0, "quiet")],
                transient_times=[],
                coverage=0.0,
                noise_floor_dbfs=-96.0,
                has_music=False,
                music_confidence=0.0,
                notes="source video has no audio stream",
            )

        analysis_wav = run_dir / "source_audio.analysis.wav"
        try:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(video_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(analysis_wav),
                ]
            )
            frames = self._read_audio_frames(analysis_wav, frame_seconds=0.05)
        except Exception as exc:
            return AudioAnalysis(
                has_audio=True,
                active_regions=[],
                quiet_regions=[],
                transient_times=[],
                coverage=0.0,
                noise_floor_dbfs=-96.0,
                has_music=False,
                music_confidence=0.0,
                notes=f"audio analysis failed: {exc}",
            )
        finally:
            try:
                analysis_wav.unlink()
            except FileNotFoundError:
                pass

        if not frames:
            return AudioAnalysis(
                has_audio=True,
                active_regions=[],
                quiet_regions=[AudioRegion(0.0, max(0.0, info.duration), -96.0, -96.0, "quiet")],
                transient_times=[],
                coverage=0.0,
                noise_floor_dbfs=-96.0,
                has_music=False,
                music_confidence=0.0,
                notes="audio stream decoded as silence",
            )

        rms_values = [frame["rms_dbfs"] for frame in frames]
        noise_floor = self._percentile(rms_values, 20)
        active_threshold = min(-28.0, max(-42.0, noise_floor + 10.0))
        loud_threshold = min(-14.0, max(-30.0, noise_floor + 18.0))
        active_predicate = lambda frame: frame["rms_dbfs"] >= active_threshold
        quiet_predicate = lambda frame: frame["rms_dbfs"] < active_threshold - 4.0
        active_regions = self._regions_from_frames(
            frames,
            predicate=active_predicate,
            kind="existing_audio",
            min_duration=0.12,
            merge_gap=0.16,
            max_regions=24,
        )
        quiet_regions = self._regions_from_frames(
            frames,
            predicate=quiet_predicate,
            kind="quiet",
            min_duration=0.35,
            merge_gap=0.10,
            max_regions=16,
        )
        transient_times = self._transient_times(frames, noise_floor, loud_threshold, max_times=24)
        active_duration = sum(
            max(0.0, frame["end"] - frame["start"]) for frame in frames if active_predicate(frame)
        )
        coverage = min(1.0, active_duration / max(info.duration, 0.001))
        has_music, music_confidence = self._estimate_music(frames, active_regions, transient_times, info.duration)

        return AudioAnalysis(
            has_audio=True,
            active_regions=active_regions,
            quiet_regions=quiet_regions,
            transient_times=transient_times,
            coverage=coverage,
            noise_floor_dbfs=round(noise_floor, 1),
            has_music=has_music,
            music_confidence=music_confidence,
            notes=(
                "existing_audio regions include dialogue, ambience, or prior SFX; "
                "transient_times are likely original accents/impacts/clicks; "
                "has_music is a local heuristic for continuous background music"
            ),
        )

    def _estimate_music(
        self,
        frames: list[dict[str, float]],
        active_regions: list[AudioRegion],
        transient_times: list[float],
        duration: float,
    ) -> tuple[bool, float]:
        if not frames or duration <= 0:
            return False, 0.0

        active_frames = [frame for frame in frames if frame["rms_dbfs"] > -44.0]
        active_coverage = sum(frame["end"] - frame["start"] for frame in active_frames) / max(duration, 0.001)
        longest_region = max((region.end - region.start for region in active_regions), default=0.0)
        transient_density = len(transient_times) / max(duration, 1.0)
        rms_values = [frame["rms_dbfs"] for frame in active_frames] or [frame["rms_dbfs"] for frame in frames]
        mean = sum(rms_values) / len(rms_values)
        variance = sum((value - mean) ** 2 for value in rms_values) / max(len(rms_values), 1)
        stddev = math.sqrt(variance)

        confidence = 0.0
        if active_coverage >= 0.75:
            confidence += 0.35
        elif active_coverage >= 0.55:
            confidence += 0.22
        if longest_region >= min(duration * 0.45, 8.0):
            confidence += 0.30
        elif longest_region >= min(duration * 0.30, 5.0):
            confidence += 0.18
        if stddev <= 7.5:
            confidence += 0.22
        elif stddev <= 11.0:
            confidence += 0.12
        if transient_density <= 0.9:
            confidence += 0.13
        elif transient_density <= 1.4:
            confidence += 0.06

        confidence = round(min(1.0, confidence), 2)
        return confidence >= 0.62, confidence

    def _read_audio_frames(self, wav_path: Path, frame_seconds: float) -> list[dict[str, float]]:
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            samples = array.array("h")
            samples.frombytes(wf.readframes(wf.getnframes()))
        if sys.byteorder != "little":
            samples.byteswap()
        if not samples:
            return []

        frame_size = max(1, int(sample_rate * frame_seconds))
        frames = []
        for offset in range(0, len(samples), frame_size):
            chunk = samples[offset : offset + frame_size]
            if not chunk:
                continue
            rms = math.sqrt(sum(float(x) * float(x) for x in chunk) / len(chunk))
            peak = max(abs(int(x)) for x in chunk)
            frames.append(
                {
                    "start": offset / sample_rate,
                    "end": min(len(samples), offset + len(chunk)) / sample_rate,
                    "rms_dbfs": self._dbfs(rms),
                    "peak_dbfs": self._dbfs(float(peak)),
                }
            )
        return frames

    def _regions_from_frames(
        self,
        frames: list[dict[str, float]],
        predicate: Any,
        kind: str,
        min_duration: float,
        merge_gap: float,
        max_regions: int,
    ) -> list[AudioRegion]:
        regions = []
        current: list[dict[str, float]] = []
        last_end = None
        for frame in frames:
            if predicate(frame):
                if current and last_end is not None and frame["start"] - last_end > merge_gap:
                    regions.append(self._audio_region(current, kind))
                    current = []
                current.append(frame)
                last_end = frame["end"]
            elif current:
                regions.append(self._audio_region(current, kind))
                current = []
                last_end = None
        if current:
            regions.append(self._audio_region(current, kind))

        filtered = [region for region in regions if region.end - region.start >= min_duration]
        filtered.sort(key=lambda region: (region.start, region.end))
        return filtered[:max_regions]

    def _audio_region(self, frames: list[dict[str, float]], kind: str) -> AudioRegion:
        return AudioRegion(
            start=round(frames[0]["start"], 3),
            end=round(frames[-1]["end"], 3),
            avg_dbfs=round(sum(frame["rms_dbfs"] for frame in frames) / len(frames), 1),
            peak_dbfs=round(max(frame["peak_dbfs"] for frame in frames), 1),
            kind=kind,
        )

    def _transient_times(
        self,
        frames: list[dict[str, float]],
        noise_floor: float,
        loud_threshold: float,
        max_times: int,
    ) -> list[float]:
        transients = []
        last_time = -999.0
        floor_threshold = max(-38.0, noise_floor + 14.0)
        for index, frame in enumerate(frames):
            previous = frames[max(0, index - 1)]
            next_frame = frames[min(len(frames) - 1, index + 1)]
            local_jump = frame["rms_dbfs"] - min(previous["rms_dbfs"], next_frame["rms_dbfs"])
            peak_margin = frame["peak_dbfs"] - frame["rms_dbfs"]
            is_transient = (
                frame["rms_dbfs"] >= floor_threshold
                and frame["peak_dbfs"] >= loud_threshold
                and (local_jump >= 5.5 or peak_margin >= 11.0)
            )
            if is_transient and frame["start"] - last_time >= 0.28:
                transients.append(round((frame["start"] + frame["end"]) / 2.0, 3))
                last_time = frame["start"]
                if len(transients) >= max_times:
                    break
        return transients

    def _percentile(self, values: list[float], percentile: float) -> float:
        if not values:
            return -96.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round((percentile / 100.0) * (len(ordered) - 1)))))
        return ordered[index]

    def _dbfs(self, value: float) -> float:
        if value <= 0:
            return -96.0
        return max(-96.0, 20.0 * math.log10(value / 32768.0))

    def scene_changes(self, video_path: Path, info: VideoInfo, max_scenes: int = 18) -> list[float]:
        if info.duration <= 0:
            return []
        thresholds = [0.22, 0.16, 0.10]
        for threshold in thresholds:
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(video_path),
                "-filter:v",
                f"select='gt(scene,{threshold})',showinfo",
                "-an",
                "-f",
                "null",
                "-",
            ]
            result = subprocess.run(cmd, text=True, capture_output=True)
            if result.returncode != 0:
                continue
            times = []
            for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", result.stderr):
                value = float(match.group(1))
                if 0.15 <= value <= max(0.15, info.duration - 0.15):
                    times.append(round(value, 3))
            deduped = self._dedupe_times(times, min_gap=0.45)
            if len(deduped) >= 3 or threshold == thresholds[-1]:
                return deduped[:max_scenes]
        return []

    def motion_peaks(self, video_path: Path, info: VideoInfo, max_peaks: int = 36) -> list[float]:
        if info.duration <= 0:
            return []
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-filter:v",
            "select='gt(scene,0.035)',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode != 0:
            return []
        times = []
        for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", result.stderr):
            value = float(match.group(1))
            if 0.08 <= value <= max(0.08, info.duration - 0.08):
                times.append(round(value, 3))
        return self._dedupe_times(times, min_gap=0.22)[:max_peaks]

    def contact_sheet(self, video_path: Path, output_path: Path, info: VideoInfo) -> Path:
        pages = self.contact_sheets(video_path, output_path.parent, info, stem=output_path.stem)
        return Path(pages[0]) if pages else output_path

    def contact_sheets(
        self,
        video_path: Path,
        output_dir: Path,
        info: VideoInfo,
        stem: str = "analysis_board",
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        if info.duration <= 0:
            output_path = output_dir / f"{stem}.jpg"
            self._contact_sheet_segment(video_path, output_path, info, 0.0, 1.0, frame_count=12, page_index=1, page_count=1)
            return [output_path]

        target_total_frames = min(120, max(24, math.ceil(info.duration * 2.5)))
        frames_per_page = 24
        page_count = max(1, min(5, math.ceil(target_total_frames / frames_per_page)))
        segment_duration = info.duration / page_count
        paths: list[Path] = []
        for index in range(page_count):
            start = index * segment_duration
            end = info.duration if index == page_count - 1 else (index + 1) * segment_duration
            segment_frames = max(8, min(frames_per_page, math.ceil((end - start) * 2.5)))
            suffix = "" if index == 0 else f"_p{index + 1}"
            output_path = output_dir / f"{stem}{suffix}.jpg"
            self._contact_sheet_segment(
                video_path,
                output_path,
                info,
                start,
                end,
                frame_count=segment_frames,
                page_index=index + 1,
                page_count=page_count,
            )
            paths.append(output_path)
        return paths

    def _contact_sheet_segment(
        self,
        video_path: Path,
        output_path: Path,
        info: VideoInfo,
        start: float,
        end: float,
        frame_count: int,
        page_index: int,
        page_count: int,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        segment_duration = max(0.1, end - start)
        sample_fps = max(0.25, min(3.0, frame_count / segment_duration))
        cols = 6
        rows = max(1, math.ceil(frame_count / cols))
        timestamp = (
            "drawbox=x=0:y=0:w=iw:h=58:color=black@0.75:t=fill,"
            "drawtext=text='%{pts\\:hms}':x=8:y=8:fontsize=28:fontcolor=yellow:"
            "box=1:boxcolor=black@0.65:boxborderw=4"
        )
        select_expr = f"select='between(t,{start:.3f},{end:.3f})'"
        vf_with_time = (
            f"{select_expr},fps={sample_fps:.4f},scale=260:-1,{timestamp},"
            f"tile={cols}x{rows}:padding=4:margin=4:color=black"
        )
        vf_plain = (
            f"{select_expr},fps={sample_fps:.4f},scale=260:-1,"
            f"tile={cols}x{rows}:padding=4:margin=4:color=black"
        )
        try:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(video_path),
                    "-vf",
                    vf_with_time,
                    "-frames:v",
                    "1",
                    str(output_path),
                ]
            )
        except RuntimeError:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(video_path),
                    "-vf",
                    vf_plain,
                    "-frames:v",
                    "1",
                    str(output_path),
                ]
            )
        return output_path

    def _dedupe_times(self, times: list[float], min_gap: float) -> list[float]:
        deduped = []
        for value in sorted(set(times)):
            if not deduped or value - deduped[-1] >= min_gap:
                deduped.append(value)
        return deduped
