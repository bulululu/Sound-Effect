from __future__ import annotations

import array
import math
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from .commercial import contains_forbidden_sound
from .models import AudioAnalysis, SFXEvent, VideoAnalysis


@dataclass
class QualityIssue:
    event_id: str
    category: str
    severity: str
    message: str


class SFXQualityGuard:
    MAX_RETRY_PER_EVENT = 2

    def apply(
        self,
        analysis: VideoAnalysis,
        gemini_analysis: dict | None,
        events: list[SFXEvent],
        cut_files: list[Path],
    ) -> list[dict]:
        issues: list[QualityIssue] = []
        audio_stats = {
            event.event_id: self._audio_stats(path)
            for event, path in zip(events, cut_files)
        }

        for event in events:
            text = self._event_text(event)
            stats = audio_stats.get(event.event_id, {})
            active_region = self._active_audio_region_at(analysis.audio, event.start)

            if contains_forbidden_sound(text):
                issues.append(QualityIssue(event.event_id, "style_violation", "P0", "Forbidden commercial SFX style appeared in the event text."))

            # D —— sharp attack check: for click / chime / tick / pop 类事件，
            # 要求前 100ms RMS > 平均 RMS 的 1.8x（即有清晰瞬态）。
            if self._is_sharp_attack_event(event) and "peak_100ms_dbfs" in stats and "rms_dbfs" in stats:
                peak_head = stats.get("peak_100ms_dbfs", -96.0)
                rms_all = stats.get("rms_dbfs", -96.0)
                if peak_head - rms_all < 3.0 and rms_all > -60.0:
                    issues.append(QualityIssue(event.event_id, "mushy_attack", "P1",
                                               f"Missing sharp attack (headroom={peak_head - rms_all:.1f}dB); ElevenLabs may need retry."))
                    event.metadata = {**(event.metadata or {}), "needs_retry": True, "retry_reason": "mushy_attack"}

            # D —— 完全静音 / 过小能量：可能是生成失败
            if stats.get("peak_dbfs", -96.0) < -38.0:
                issues.append(QualityIssue(event.event_id, "too_quiet", "P1",
                                           f"Generated SFX peak_dbfs={stats.get('peak_dbfs'):.1f}; likely a bad generation."))
                md = event.metadata or {}
                md["needs_retry"] = True
                md["retry_reason"] = "too_quiet"
                event.metadata = md

            if active_region and active_region.avg_dbfs > -18.0 and event.mix_gain > 1.65:
                issues.append(QualityIssue(event.event_id, "source_masking", "P0", "Extreme gain was capped over loud source audio."))
                event.mix_gain = 1.65

            if self._is_speech_masking_sfx(text) and active_region:
                if event.mix_gain > 1.0:
                    issues.append(QualityIssue(event.event_id, "source_masking", "P0", "Voice-like SFX was capped over original dialogue."))
                    event.mix_gain = 1.0

            if stats.get("peak_dbfs", -96.0) > -0.5 and event.mix_gain > 1.0:
                issues.append(QualityIssue(event.event_id, "harsh", "P0", "Hot generated SFX was lowered to avoid clipping-like loudness."))
                event.mix_gain = min(event.mix_gain, 1.0)

            if stats.get("zero_crossing_rate", 0.0) > 0.30 and event.mix_gain > 1.45:
                issues.append(QualityIssue(event.event_id, "harsh", "P0", "Very sharp SFX was lowered to reduce piercing tone."))
                event.mix_gain = min(event.mix_gain, 1.45)

        return [asdict(issue) for issue in issues]

    def _audio_stats(self, wav_path: Path) -> dict[str, float]:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
        except Exception:
            return {"peak_dbfs": -96.0, "rms_dbfs": -96.0, "zero_crossing_rate": 0.0}

        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        if channels > 1:
            samples = array.array("h", samples[::channels])
        if not samples:
            return {"peak_dbfs": -96.0, "rms_dbfs": -96.0, "zero_crossing_rate": 0.0}

        peak = max(abs(value) for value in samples)
        rms = math.sqrt(sum(float(value) * float(value) for value in samples) / len(samples))
        crossings = 0
        previous = samples[0]
        for value in samples[1:]:
            if (previous < 0 <= value) or (previous >= 0 > value):
                crossings += 1
            previous = value

        # D —— 计算前 100ms 的 peak（sharp attack）
        head_n = max(1, int(sample_rate * 0.10))
        head = samples[:head_n] if len(samples) >= head_n else samples
        peak_head = max((abs(v) for v in head), default=0)

        return {
            "peak_dbfs": self._dbfs(peak),
            "rms_dbfs": self._dbfs(rms),
            "peak_100ms_dbfs": self._dbfs(peak_head),
            "zero_crossing_rate": crossings / max(len(samples), 1),
            "duration": len(samples) / max(sample_rate, 1),
        }

    def _dbfs(self, value: float) -> float:
        if value <= 0:
            return -96.0
        return round(20.0 * math.log10(min(value, 32767.0) / 32767.0), 1)

    def _active_audio_region_at(self, audio: AudioAnalysis, start: float):
        if not audio.has_audio:
            return None
        for region in audio.active_regions:
            if region.start - 0.08 <= start <= region.end + 0.08:
                return region
        return None

    def _far_from_visual_evidence(self, event: SFXEvent, analysis: VideoAnalysis, gemini_analysis: dict | None) -> bool:
        evidence = list(analysis.scene_times)
        if gemini_analysis:
            moments = gemini_analysis.get("moments") if isinstance(gemini_analysis.get("moments"), list) else []
            for moment in moments:
                try:
                    evidence.append(float(moment.get("time")))
                except (TypeError, ValueError):
                    pass
        if not evidence:
            return False
        text = self._event_text(event)
        if any(word in text for word in ("splash", "skid", "screech", "surf", "water", "motion", "impact")):
            return False
        return min(abs(event.start - value) for value in evidence) > 0.35

    def _has_concrete_trigger(self, event: SFXEvent) -> bool:
        trigger = event.visual_trigger.strip().lower()
        if len(trigger) < 12:
            return False
        vague_words = ("nice moment", "cool shot", "b-roll", "visual change", "scene")
        return not any(word in trigger for word in vague_words)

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

    def _is_ui_accent(self, text: str) -> bool:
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
                "product",
                "brand",
                "商品",
                "产品",
                "品牌",
                "价格",
                "优惠",
                "折扣",
                "卖点",
                "到手价",
                "限时",
                "下单",
            )
        )

    def _is_attention_accent(self, text: str, start: float) -> bool:
        if start > 15.0:
            return False
        return any(
            word in text
            for word in (
                "hook",
                "reveal",
                "cta",
                "product",
                "brand",
                "price",
                "offer",
                "discount",
                "sale",
                "deal",
                "coupon",
                "商品",
                "产品",
                "品牌",
                "价格",
                "优惠",
                "折扣",
                "卖点",
                "到手价",
                "限时",
                "下单",
                "购买",
            )
        )

    def _is_speech_masking_sfx(self, text: str) -> bool:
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

    def _is_sharp_attack_event(self, event: SFXEvent) -> bool:
        text = " ".join(
            [
                event.event_id,
                event.sfx_type,
                event.sfx_category,
                event.action_type,
                event.sync_point,
                event.label,
                event.visual_trigger,
                event.prompt,
            ]
        ).lower()
        return any(
            word in text
            for word in (
                "click",
                "tap",
                "tick",
                "ding",
                "chime",
                "pop",
                "snap",
                "pluck",
                "tap click",
                "glass tick",
                "price reveal",
                "offer reveal",
                "cta",
                "button",
                "instant",
                "contact",
                "impact",
            )
        )
