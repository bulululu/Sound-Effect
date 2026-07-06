from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path

from .utils import run_cmd


class SFXTrimmer:
    MAX_DURATION = 2.8

    def trim_best_moment(self, source_audio: Path, output_wav: Path, desired_duration: float) -> Path:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        analysis_wav = output_wav.with_suffix(".analysis.wav")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-i",
                str(source_audio),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(analysis_wav),
            ]
        )
        start, duration = self._pick_window(analysis_wav, desired_duration)
        try:
            analysis_wav.unlink()
        except FileNotFoundError:
            pass

        fade = min(0.22, max(0.07, duration * 0.18))
        fade_start = max(0.0, duration - fade)
        audio_filter = (
            "aresample=48000,"
            "aformat=sample_rates=48000:channel_layouts=stereo,"
            "afade=t=in:st=0:d=0.008,"
            f"afade=t=out:st={fade_start:.3f}:d={fade:.3f},"
            "alimiter=limit=0.90:level=false"
        )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                str(source_audio),
                "-af",
                audio_filter,
                "-ac",
                "2",
                "-ar",
                "48000",
                str(output_wav),
            ]
        )
        return output_wav

    def _pick_window(self, wav_path: Path, desired_duration: float) -> tuple[float, float]:
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        if not samples:
            return 0.0, max(0.55, min(self.MAX_DURATION, desired_duration))

        window = max(1, int(sample_rate * 0.05))
        hop = max(1, int(sample_rate * 0.025))
        rms_values: list[tuple[float, float]] = []
        for offset in range(0, max(1, len(samples) - window), hop):
            chunk = samples[offset : offset + window]
            energy = math.sqrt(sum(float(x) * float(x) for x in chunk) / len(chunk))
            rms_values.append((offset / sample_rate, energy))

        peak = max((v for _, v in rms_values), default=0.0)
        if peak <= 0:
            return 0.0, max(0.55, min(self.MAX_DURATION, desired_duration))
        threshold = max(peak * 0.18, 250.0)
        active = [(t, v) for t, v in rms_values if v >= threshold]
        if not active:
            peak_time = max(rms_values, key=lambda item: item[1])[0]
            duration = max(0.55, min(self.MAX_DURATION, desired_duration))
            return max(0.0, peak_time - 0.03), duration

        groups: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []
        last_t = None
        for item in active:
            t, _ = item
            if last_t is None or t - last_t <= 0.10:
                current.append(item)
            else:
                groups.append(current)
                current = [item]
            last_t = t
        if current:
            groups.append(current)

        def score(group: list[tuple[float, float]]) -> float:
            group_duration = group[-1][0] - group[0][0] + 0.05
            peak_rms = max(v for _, v in group)
            mean_rms = sum(v for _, v in group) / len(group)
            return peak_rms * 0.65 + mean_rms * 0.35 + min(group_duration, 1.2) * 600

        best = max(groups, key=score)
        group_start = best[0][0]
        group_end = best[-1][0] + 0.05
        group_duration = group_end - group_start
        max_duration = max(0.55, min(self.MAX_DURATION, desired_duration))
        tail = 0.45 if desired_duration >= 1.0 else 0.28
        duration = min(max_duration, max(0.55, desired_duration, min(max_duration, group_duration + tail)))
        start = max(0.0, group_start)
        total_duration = len(samples) / sample_rate
        if start + duration > total_duration:
            start = max(0.0, total_duration - duration)
        return start, duration
