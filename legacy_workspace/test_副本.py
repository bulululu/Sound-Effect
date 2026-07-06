# -*- coding: utf-8 -*-
"""Simple ElevenLabs Sound Effects and Video-to-Music test cases."""

from __future__ import annotations

import json
import os
import uuid
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API_KEY_ENV = "ELEVENLABS_API_KEY"
SFX_URL = "https://api.elevenlabs.io/v1/sound-generation"
VIDEO_MUSIC_URL = "https://api.elevenlabs.io/v1/music/video-to-music"


def generate_sound_effect(
    text: str,
    output_path: str | Path,
    duration_seconds: float | None = 1.0,
    prompt_influence: float = 0.45,
    output_format: str = "mp3_44100_128",
    api_key: str | None = None,
) -> None:
    """Generate one sound effect from text."""
    api_key = api_key or os.environ.get(API_KEY_ENV)
    url = f"{SFX_URL}?{urllib.parse.urlencode({'output_format': output_format})}"
    payload = {
        "text": text,
        "prompt_influence": prompt_influence,
        "model_id": "eleven_text_to_sound_v2",
    }
    if duration_seconds is not None:
        payload["duration_seconds"] = duration_seconds

    if not api_key:
        print("[dry-run] sound effect")
        print("POST", url)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        save_audio(output_path, response.read())


def generate_video_music(
    video_path: str | Path,
    output_path: str | Path,
    description: str = "",
    tags: list[str] | None = None,
    output_format: str = "mp3_44100_128",
    api_key: str | None = None,
) -> None:
    """Generate music from one video."""
    api_key = api_key or os.environ.get(API_KEY_ENV)
    video_path = Path(video_path)
    tags = tags or []
    url = f"{VIDEO_MUSIC_URL}?{urllib.parse.urlencode({'output_format': output_format})}"

    if not api_key:
        print("[dry-run] video to music")
        print("POST", url)
        print(f"videos={video_path}")
        print(f"description={description}")
        print(f"tags={tags}")
        return

    boundary = f"----elevenlabs-{uuid.uuid4().hex}"
    body = build_video_music_body(boundary, video_path, description, tags)
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        save_audio(output_path, response.read())


def build_video_music_body(
    boundary: str,
    video_path: Path,
    description: str,
    tags: list[str],
) -> bytes:
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="videos"; filename="{video_path.name}"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(video_path.read_bytes())
    parts.append(b"\r\n")

    if description:
        add_field("description", description)
    for tag in tags:
        add_field("tags", tag)
    add_field("model_id", "music_v1")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts)


def save_audio(output_path: str | Path, audio: bytes) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio)
    print(f"saved {output_path} ({len(audio)} bytes)")


def main() -> None:
    jobs = [
        (
            "One-shot premium app UI pop. Crisp glass tap with a tiny bright digital sparkle. Clean close-up sound effect, short decay, no music, no voice.",
            "generated_sfx/xtrend_11labs_5s_prompt/01_hook_pop.mp3",
            5.0,
            0.45,
        ),
        (
            "One-shot trading chart reveal sound. Soft digital whoosh with a small glass bling at the end. Clean finance app UI sound effect, no music, no voice.",
            "generated_sfx/xtrend_11labs_5s_prompt/02_chart_reveal.mp3",
            5.0,
            0.45,
        ),
        (
            "One-shot stock market drop alert. Quick downward electronic sweep followed by a tight warning tick. Clean app notification sound effect, no music, no voice.",
            "generated_sfx/xtrend_11labs_5s_prompt/03_market_drop.mp3",
            5.0,
            0.45,
        ),
        (
            "One-shot finance app menu reveal. Smooth digital interface swipe with two tiny clean clicks. Subtle glass texture, modern UI sound effect, no music, no voice.",
            "generated_sfx/xtrend_11labs_5s_prompt/04_indicators_menu.mp3",
            5.0,
            0.45,
        ),
        (
            "One-shot app install confirmation sound. Crisp digital button tap followed by one bright success chime. Premium glass UI sound effect, no music, no voice.",
            "generated_sfx/xtrend_11labs_5s_prompt/05_install_cta.mp3",
            5.0,
            0.45,
        ),
    ]

    for text, output_path, duration_seconds, prompt_influence in jobs:
        generate_sound_effect(
            text=text,
            output_path=output_path,
            duration_seconds=duration_seconds,
            prompt_influence=prompt_influence,
        )


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {body[:1000]}") from exc
