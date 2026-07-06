from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .commercial import fit_elevenlabs_prompt
from .config import ELEVENLABS_SFX_URL, ELEVENLABS_VIDEO_MUSIC_URL
from .models import MusicPlan, SFXEvent


class ElevenLabsSFXGenerator:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ELEVENLABS_API_KEY before generating sound effects.")

    def generate(self, event: SFXEvent, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": self._generation_prompt(event),
            "duration_seconds": event.generated_seconds,
            "prompt_influence": 0.3,
            "model_id": "eleven_text_to_sound_v2",
        }
        query = urllib.parse.urlencode({"output_format": "mp3_44100_128"})
        request = urllib.request.Request(
            f"{ELEVENLABS_SFX_URL}?{query}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                output_path.write_bytes(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs SFX HTTP {exc.code}: {body[:1000]}") from exc
        return output_path

    def _generation_prompt(self, event: SFXEvent) -> str:
        return fit_elevenlabs_prompt(event.prompt.strip(), max_chars=450)


class ElevenLabsMusicGenerator:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ELEVENLABS_API_KEY before generating music.")

    def generate(self, video_path: Path, plan: MusicPlan, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        boundary = f"----elevenlabs-{uuid.uuid4().hex}"
        query = urllib.parse.urlencode({"output_format": "mp3_44100_128"})
        request = urllib.request.Request(
            f"{ELEVENLABS_VIDEO_MUSIC_URL}?{query}",
            data=self._multipart_body(boundary, video_path, plan),
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                output_path.write_bytes(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs V2M HTTP {exc.code}: {body[:1000]}") from exc
        return output_path

    def _multipart_body(self, boundary: str, video_path: Path, plan: MusicPlan) -> bytes:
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
        add_field("description", plan.description)
        for tag in plan.tags:
            add_field("tags", tag)
        add_field("model_id", "music_v1")
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts)
