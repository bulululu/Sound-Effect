from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


INTENSITY_VOLUME = {"light": 0.32, "medium": 0.48, "strong": 0.62}
ACOUSTIC_FORM_GAIN = {
    "impact": 1.05,
    "hit": 0.95,
    "whoosh": 0.88,
    "rise": 0.82,
    "fall": 0.82,
    "pop": 0.82,
    "click": 0.76,
    "ding": 0.72,
    "glitch": 0.82,
    "sweep": 0.86,
    "sparkle": 0.70,
    "lock": 0.84,
}
ACOUSTIC_FORM_OFFSET_MS = {
    "whoosh": -120,
    "rise": -220,
    "sweep": -150,
    "fall": 40,
    "ding": 40,
    "lock": 40,
}
ACOUSTIC_FORM_FADE_MS = {
    "whoosh": (20, 90),
    "rise": (30, 120),
    "sweep": (20, 90),
    "fall": (10, 120),
    "ding": (5, 80),
    "sparkle": (5, 100),
}


def render_with_sfx(source_video: Path, result: dict, output_video: Path, cache_dir: Path, sfx_volume: float = 1.0) -> Path:
    events = top_effect_events(result)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if not events:
        shutil.copyfile(source_video, output_video)
        return output_video

    cache_dir.mkdir(parents=True, exist_ok=True)
    sfx_paths = [download_asset(event["url"], cache_dir / f"sfx_{index:02d}.mp4") for index, event in enumerate(events, start=1)]
    has_source_audio = has_audio_stream(source_video)
    source_duration = probe_media_duration(source_video)
    filter_parts = ["[0:a]anull[a0]"] if has_source_audio else []
    sfx_inputs = []
    for index, event in enumerate(events, start=1):
        acoustic_form = primary_acoustic_form(event)
        offset_ms = ACOUSTIC_FORM_OFFSET_MS.get(acoustic_form, 0)
        delay_ms = max(0, int(round(parse_timestamp(event["timestamp"]) * 1000)) + offset_ms)
        source_gain = source_audio_gain(source_video, event["timestamp"], acoustic_form)
        form_gain = ACOUSTIC_FORM_GAIN.get(acoustic_form, 0.9)
        volume = clamp(event["volume"] * form_gain * source_gain * sfx_volume, 0.12, 1.15)
        fade_in_ms, fade_out_ms = ACOUSTIC_FORM_FADE_MS.get(acoustic_form, (8, 55))
        duration = probe_audio_duration(sfx_paths[index - 1])
        fade_filters = [f"afade=t=in:st=0:d={fade_in_ms / 1000:.3f}"]
        if duration and duration > fade_out_ms / 1000:
            fade_filters.append(f"afade=t=out:st={max(0, duration - fade_out_ms / 1000):.3f}:d={fade_out_ms / 1000:.3f}")
        label = f"s{index}"
        filter_parts.append(f"[{index}:a]{','.join(fade_filters)},adelay={delay_ms}:all=1,volume={volume:.3f}[{label}]")
        sfx_inputs.append(f"[{label}]")
    if len(sfx_inputs) == 1:
        filter_parts.append(f"{sfx_inputs[0]}alimiter=limit=0.72:level=0[sfxbus]")
    else:
        filter_parts.append(f"{''.join(sfx_inputs)}amix=inputs={len(sfx_inputs)}:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.72:level=0[sfxbus]")
    if has_source_audio:
        filter_parts.append("[a0][sfxbus]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]")
    else:
        filter_parts.append("[sfxbus]anull[aout]")

    cmd = build_render_command(source_video, sfx_paths, filter_parts, output_video, video_codec="copy", duration=source_duration)
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0 and is_video_copy_container_error(result.stderr):
        cmd = build_render_command(source_video, sfx_paths, filter_parts, output_video, video_codec="h264", duration=source_duration)
        result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed:\n{result.stderr[-4000:]}")
    return output_video


def build_render_command(source_video: Path, sfx_paths: list[Path], filter_parts: list[str], output_video: Path, video_codec: str, duration: float | None) -> list[str]:
    cmd = ["ffmpeg", "-y", "-i", str(source_video)]
    for path in sfx_paths:
        cmd.extend(["-i", str(path)])
    video_args = ["-c:v", "copy"] if video_codec == "copy" else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v",
            "-map",
            "[aout]",
            *video_args,
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
        ]
    )
    if duration:
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.append(str(output_video))
    return cmd


def is_video_copy_container_error(stderr: str) -> bool:
    text = stderr.lower()
    return (
        "could not find tag for codec" in text
        or "codec not currently supported in container" in text
        or "could not write header for output file" in text
    )


def top_effect_events(result: dict) -> list[dict]:
    events = []
    for item in result.get("result", []):
        effects = item.get("recalled_effects") or []
        if not effects:
            continue
        try:
            timestamp = parse_timestamp(item["timestamp"])
        except (KeyError, TypeError, ValueError):
            continue
        events.append(
            {
                "timestamp": timestamp,
                "sfx_id": effects[0]["sfx_id"],
                "url": effects[0]["path"],
                "acoustic_form": (item.get("sfx_match") or {}).get("acoustic_form") or [],
                "volume": INTENSITY_VOLUME.get((item.get("sfx_match") or {}).get("intensity"), 0.48),
            }
        )
    return events


def primary_acoustic_form(event: dict) -> str:
    forms = event.get("acoustic_form") or []
    if isinstance(forms, str):
        forms = [forms]
    for form in forms:
        text = str(form).strip()
        if text:
            return text
    return ""


def source_audio_gain(source_video: Path, timestamp: float, acoustic_form: str) -> float:
    start, duration = source_audio_window(timestamp, acoustic_form)
    stats = measure_audio_window(source_video, start, duration)
    mean_volume = stats.get("mean_volume")
    max_volume = stats.get("max_volume")
    if mean_volume is None or max_volume is None:
        return 1.0
    if max_volume > -3.0 or mean_volume > -13.0:
        return 0.58
    if mean_volume > -18.0:
        return 0.72
    if mean_volume > -24.0:
        return 0.88
    if mean_volume < -36.0 and max_volume < -14.0:
        return 1.08
    return 1.0


def source_audio_window(timestamp: float, acoustic_form: str) -> tuple[float, float]:
    if acoustic_form in {"whoosh", "rise", "sweep"}:
        return max(0.0, timestamp - 0.45), 1.10
    if acoustic_form in {"fall", "lock", "ding", "sparkle"}:
        return max(0.0, timestamp - 0.15), 1.05
    return max(0.0, timestamp - 0.25), 0.85


def measure_audio_window(source_video: Path, start: float, duration: float) -> dict:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(source_video),
        "-vn",
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    except OSError:
        return {}
    text = result.stderr or ""
    return {
        "mean_volume": extract_volume(text, "mean_volume"),
        "max_volume": extract_volume(text, "max_volume"),
    }


def extract_volume(text: str, name: str) -> float | None:
    match = re.search(rf"{re.escape(name)}:\s*(-?\d+(?:\.\d+)?)\s*dB", text)
    return float(match.group(1)) if match else None


def probe_audio_duration(path: Path) -> float | None:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            check=True,
            text=True,
            capture_output=True,
        )
        return float(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def probe_media_duration(path: Path) -> float | None:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            check=True,
            text=True,
            capture_output=True,
        )
        return float(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def has_audio_stream(path: Path) -> bool:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError:
        return False
    return bool(result.stdout.strip())


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def download_asset(url: str, output_path: Path) -> Path:
    if urlparse(url).scheme not in {"http", "https"}:
        path = Path(url)
        if path.exists():
            return path
        raise FileNotFoundError(f"SFX asset not found: {url}")
    if output_path.exists():
        return output_path
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        output_path.write_bytes(response.read())
    return output_path


def parse_timestamp(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        raise ValueError("empty timestamp")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    match = re.fullmatch(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})(?:\.(\d{1,3}))?", text)
    if not match:
        raise ValueError(f"invalid timestamp: {value}")
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int((match.group(4) or "0").ljust(3, "0"))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def render_cache_dir(video_url: str, root: Path) -> Path:
    digest = hashlib.sha1(video_url.encode("utf-8")).hexdigest()[:12]
    path = root / digest
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
