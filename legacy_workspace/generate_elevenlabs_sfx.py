import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.elevenlabs.io/v1/sound-generation"
OUT_DIR = Path("generated_sfx/elevenlabs_tests")

JOBS = [
    {
        "file": "01_ai_reveal.mp3",
        "duration": 0.8,
        "prompt": (
            "Dark futuristic AI character reveal, subtle mechanical digital shimmer, "
            "cinematic short impact, premium sci-fi texture, no music, very short tail"
        ),
    },
    {
        "file": "02_app_transition.mp3",
        "duration": 0.7,
        "prompt": (
            "Clean mobile app interface appearing, soft digital swipe transition, "
            "premium UI whoosh, light high frequency sparkle, no music, short tail"
        ),
    },
    {
        "file": "03_record_tap.mp3",
        "duration": 0.5,
        "prompt": (
            "Voice recording button tap confirmation, soft electronic blip, rounded UI click, "
            "short bright transient, no music"
        ),
    },
    {
        "file": "04_live_scene_transition.mp3",
        "duration": 0.8,
        "prompt": (
            "Smooth transition from app demo to real person scene, airy digital whoosh, "
            "modern advertising transition, light and clean, no music"
        ),
    },
    {
        "file": "05_success_chime.mp3",
        "duration": 0.7,
        "prompt": (
            "Positive success chime, friendly premium confirmation, short glassy sparkle, "
            "uplifting but not musical, no melody, short tail"
        ),
    },
]


def generate_sound_effect(api_key: str, job: dict) -> bytes:
    payload = {
        "text": job["prompt"],
        "duration_seconds": job["duration"],
        "prompt_influence": 0.45,
        "model_id": "eleven_text_to_sound_v2",
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def main() -> None:
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise SystemExit("Set ELEVENLABS_API_KEY before running this script.")

    OUT_DIR.mkdir(exist_ok=True)
    for index, job in enumerate(JOBS, start=1):
        out_path = OUT_DIR / job["file"]
        print(f"[{index}/{len(JOBS)}] Generating {out_path}...")
        try:
            audio = generate_sound_effect(api_key, job)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise SystemExit(f"ElevenLabs HTTP {exc.code}: {body}") from exc
        out_path.write_bytes(audio)
        print(f"Saved {out_path} ({len(audio)} bytes)")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
