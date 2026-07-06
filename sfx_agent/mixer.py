from __future__ import annotations

import array
import json
import math
import shutil
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import AudioAnalysis, SFXEvent, VideoInfo
from .utils import run_cmd


@dataclass
class EventMixPlan:
    event_id: str
    gain: float
    limiter: float
    tone_filter: str
    source_rms_dbfs: float
    sfx_rms_dbfs: float
    sfx_peak_dbfs: float
    reason: str


class VideoMixer:
    def mix(
        self,
        input_video: Path,
        output_video: Path,
        info: VideoInfo,
        audio: AudioAnalysis,
        events: list[SFXEvent],
        cut_files: list[Path],
        music_file: Path | None = None,
        music_gain: float = 0.22,
    ) -> Path:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        if not events and not music_file:
            shutil.copy2(input_video, output_video)
            return output_video

        cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(input_video)]
        music_index = None
        if music_file:
            music_index = 1
            cmd.extend(["-stream_loop", "-1", "-i", str(music_file)])
        sfx_input_start = 1 + (1 if music_file else 0)
        for cut_file in cut_files:
            cmd.extend(["-i", str(cut_file)])

        mix_plans = self._event_mix_plans(input_video, output_video.parent, info, audio, events, cut_files)

        filters = []
        if info.has_audio:
            filters.append("[0:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo[base]")
        else:
            filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{info.duration:.3f}[base]")

        mix_labels = ["[base]"]
        if music_file and music_index is not None:
            gain = max(0.05, min(0.60, music_gain))
            filters.append(
                f"[{music_index}:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{info.duration:.3f},asetpts=N/SR/TB,"
                f"highpass=f=70,lowpass=f=15500,volume={gain:.3f},"
                "alimiter=limit=0.94:level=false[music0]"
            )
            music_label = "music0"
            duck_index = 0
            for region in audio.active_regions[:20]:
                duck_index += 1
                next_label = f"music{duck_index}"
                filters.append(
                    f"[{music_label}]volume=volume=0.55:"
                    f"enable='between(t,{region.start:.3f},{region.end:.3f})'[{next_label}]"
                )
                music_label = next_label
            for event in events:
                duck_index += 1
                next_label = f"music{duck_index}"
                start = max(0.0, event.start - 0.08)
                end = min(info.duration, event.start + event.duration + 0.16)
                filters.append(
                    f"[{music_label}]volume=volume=0.62:"
                    f"enable='between(t,{start:.3f},{end:.3f})'[{next_label}]"
                )
                music_label = next_label
            mix_labels.append(f"[{music_label}]")

        for index, event in enumerate(events):
            delay_ms = max(0, int(round(event.start * 1000)))
            plan = mix_plans[index]
            gain = plan.gain
            input_index = sfx_input_start + index
            label = f"s{index + 1}"
            filters.append(
                f"[{input_index}:a]aresample=48000,{plan.tone_filter}volume={gain:.3f},"
                f"alimiter=limit={plan.limiter:.2f}:level=false,adelay={delay_ms}|{delay_ms}[{label}]"
            )
            mix_labels.append(f"[{label}]")

        filters.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
            "alimiter=limit=0.96:level=false[aout]"
        )
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_video),
            ]
        )
        run_cmd(cmd)
        if mix_plans:
            (output_video.parent / "mix_report.json").write_text(
                json.dumps([asdict(plan) for plan in mix_plans], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return output_video

    def _event_mix_plans(
        self,
        input_video: Path,
        work_dir: Path,
        info: VideoInfo,
        audio: AudioAnalysis,
        events: list[SFXEvent],
        cut_files: list[Path],
    ) -> list[EventMixPlan]:
        source_samples, source_rate = self._decode_source_audio(input_video, work_dir, info)
        plans = []
        for event, cut_file in zip(events, cut_files):
            text = self._event_text(event)
            sfx_stats = self._audio_stats(cut_file)
            source_stats = self._source_window_stats(
                source_samples,
                source_rate,
                audio,
                event.start,
                max(0.25, event.duration),
            )
            gain, reason = self._adaptive_gain(event, text, source_stats, sfx_stats)
            tone_filter, limiter = self._tone_and_limiter(text, sfx_stats)
            plans.append(
                EventMixPlan(
                    event_id=event.event_id,
                    gain=gain,
                    limiter=limiter,
                    tone_filter=tone_filter,
                    source_rms_dbfs=source_stats["rms_dbfs"],
                    sfx_rms_dbfs=sfx_stats["rms_dbfs"],
                    sfx_peak_dbfs=sfx_stats["peak_dbfs"],
                    reason=reason,
                )
            )
        return plans

    def _adaptive_gain(
        self,
        event: SFXEvent,
        text: str,
        source_stats: dict[str, float],
        sfx_stats: dict[str, float],
    ) -> tuple[float, str]:
        source_rms = source_stats["rms_dbfs"]
        sfx_rms = sfx_stats["rms_dbfs"]
        sfx_peak = sfx_stats["peak_dbfs"]
        if sfx_rms <= -90.0:
            return max(0.8, min(1.4, event.mix_gain)), "fallback: generated SFX stats unavailable"

        is_ui = self._is_ui_text(text)
        is_speech = self._is_speech_text(text)
        is_delicate = any(word in text for word in ("soft", "gentle", "delicate", "emotional", "wonder", "shimmer"))
        is_early_attention = event.start <= 15.0 and self._is_attention_text(text)
        is_action = any(
            word in text
            for word in (
                "hook",
                "reveal",
                "impact",
                "splash",
                "skid",
                "screech",
                "whoosh",
                "sting",
                "clap",
                "cut",
                "cta",
                "product",
                "商品",
                "产品",
                "卖点",
                "价格",
                "优惠",
            )
        )

        if is_early_attention:
            target_rms = min(-15.5, max(-25.0, source_rms + 5.0))
            min_gain, max_gain = 1.15, 1.85
            reason = "early hook/product/CTA accent kept clearly audible"
        elif is_ui:
            target_rms = min(-16.5, max(-26.0, source_rms + 4.5))
            min_gain, max_gain = 1.10, 1.70
            reason = "foreground UI/app micro-accent"
        elif is_speech:
            target_rms = min(-24.0, source_rms - 7.0)
            min_gain, max_gain = 0.35, 0.78
            reason = "voice-like SFX protected under source audio"
        elif is_delicate:
            target_rms = min(-23.0, source_rms - 4.0)
            min_gain, max_gain = 0.45, 0.95
            reason = "delicate accent kept behind source audio"
        elif is_action:
            target_rms = min(-18.0, max(-29.0, source_rms + 1.5))
            min_gain, max_gain = 0.65, 1.35
            reason = "structural/action accent balanced against source audio"
        else:
            target_rms = min(-21.0, max(-31.0, source_rms - 1.0))
            min_gain, max_gain = 0.45, 1.10
            reason = "general SFX balanced against source audio"

        gain = 10 ** ((target_rms - sfx_rms) / 20.0)
        gain = (gain * 0.75) + (event.mix_gain * 0.25)

        peak_after_gain = sfx_peak + 20.0 * math.log10(max(gain, 0.001))
        peak_ceiling = -2.0 if is_ui or is_early_attention else -1.5
        if peak_after_gain > peak_ceiling:
            gain *= 10 ** ((peak_ceiling - peak_after_gain) / 20.0)
            reason += "; peak capped"

        sharp_cap = 1.18 if is_early_attention else 1.05
        if sfx_stats["zero_crossing_rate"] > 0.22 and gain > sharp_cap:
            gain = sharp_cap
            reason += "; sharpness capped"

        return max(min_gain, min(max_gain, gain)), reason

    def _tone_and_limiter(self, text: str, sfx_stats: dict[str, float]) -> tuple[str, float]:
        if self._is_ui_text(text):
            eq_gain = 1.2 if sfx_stats["zero_crossing_rate"] > 0.20 else 2.0
            return f"highpass=f=650,equalizer=f=3400:t=q:w=1.2:g={eq_gain:.1f},", 0.82
        if sfx_stats["zero_crossing_rate"] > 0.24:
            return "lowpass=f=10500,", 0.84
        return "", 0.90

    def _decode_source_audio(self, input_video: Path, work_dir: Path, info: VideoInfo) -> tuple[array.array, int]:
        if not info.has_audio:
            return array.array("h"), 16000
        wav_path = work_dir / "source_mix_analysis.wav"
        try:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(input_video),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav_path),
                ]
            )
            samples, sample_rate = self._read_wav_mono(wav_path)
            return samples, sample_rate
        except Exception:
            return array.array("h"), 16000
        finally:
            try:
                wav_path.unlink()
            except FileNotFoundError:
                pass

    def _source_window_stats(
        self,
        samples: array.array,
        sample_rate: int,
        audio: AudioAnalysis,
        start: float,
        duration: float,
    ) -> dict[str, float]:
        if samples:
            window_start = max(0, int((start - 0.05) * sample_rate))
            window_end = min(len(samples), int((start + duration + 0.10) * sample_rate))
            if window_end > window_start:
                return self._sample_stats(samples[window_start:window_end], sample_rate)
        region = self._active_audio_region_at(audio, start)
        if region:
            return {"rms_dbfs": region.avg_dbfs, "peak_dbfs": region.peak_dbfs, "zero_crossing_rate": 0.0}
        return {"rms_dbfs": max(-48.0, audio.noise_floor_dbfs if audio.has_audio else -60.0), "peak_dbfs": -48.0, "zero_crossing_rate": 0.0}

    def _audio_stats(self, wav_path: Path) -> dict[str, float]:
        try:
            samples, sample_rate = self._read_wav_mono(wav_path)
        except Exception:
            return {"rms_dbfs": -96.0, "peak_dbfs": -96.0, "zero_crossing_rate": 0.0}
        return self._sample_stats(samples, sample_rate)

    def _read_wav_mono(self, wav_path: Path) -> tuple[array.array, int]:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        if channels > 1:
            samples = array.array("h", samples[::channels])
        return samples, sample_rate

    def _sample_stats(self, samples: array.array, sample_rate: int) -> dict[str, float]:
        if not samples:
            return {"rms_dbfs": -96.0, "peak_dbfs": -96.0, "zero_crossing_rate": 0.0}
        peak = max(abs(value) for value in samples)
        rms = math.sqrt(sum(float(value) * float(value) for value in samples) / len(samples))
        crossings = 0
        previous = samples[0]
        for value in samples[1:]:
            if (previous < 0 <= value) or (previous >= 0 > value):
                crossings += 1
            previous = value
        return {
            "rms_dbfs": self._dbfs(rms),
            "peak_dbfs": self._dbfs(peak),
            "zero_crossing_rate": crossings / max(len(samples), 1),
            "duration": len(samples) / max(sample_rate, 1),
        }

    def _dbfs(self, value: float) -> float:
        if value <= 0:
            return -96.0
        return round(20.0 * math.log10(min(value, 32767.0) / 32767.0), 1)

    def _is_ui_accent(self, event: SFXEvent) -> bool:
        return self._is_ui_text(self._event_text(event))

    def _event_text(self, event: SFXEvent) -> str:
        return " ".join(
            [
                event.event_id,
                event.scene_id,
                event.sfx_type,
                event.selling_point,
                event.motion_design,
                event.sound_role,
                event.sync_point,
                event.action_type,
                event.sound_source_material,
                event.layer_intent,
                event.sfx_category,
                event.value_justification,
                event.priority,
                event.label,
                event.visual_trigger,
                event.why_effective,
                event.prompt,
            ]
        ).lower()

    def _is_ui_text(self, text: str) -> bool:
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
                "product",
                "商品",
                "产品",
                "价格",
                "优惠",
                "折扣",
                "卖点",
                "到手价",
                "限时",
                "下单",
            )
        )

    def _is_attention_text(self, text: str) -> bool:
        return any(
            word in text
            for word in (
                "hook",
                "cta",
                "reveal",
                "product",
                "brand",
                "price",
                "offer",
                "discount",
                "sale",
                "deal",
                "coupon",
                "promo",
                "download",
                "install",
                "purchase",
                "buy",
                "商品",
                "产品",
                "品牌",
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
                "购买",
                "立即",
            )
        )

    def _is_speech_text(self, text: str) -> bool:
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

    def _active_audio_region_at(self, audio: AudioAnalysis, start: float):
        if not audio.has_audio:
            return None
        for region in audio.active_regions:
            if region.start - 0.08 <= start <= region.end + 0.08:
                return region
        return None
