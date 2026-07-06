from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from uploader import RemoteUploader
except ImportError:
    from sound_effect_agent.uploader import RemoteUploader


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_CANDIDATES = [
    SCRIPT_DIR / "catalog_music - Sheet1.csv",
    SCRIPT_DIR.parent / "catalog_music - Sheet1.csv",
]
DEFAULT_CSV = next((path for path in DEFAULT_CSV_CANDIDATES if path.exists()), DEFAULT_CSV_CANDIDATES[0])
ELEVEN_VIDEO_TO_MUSIC_URL = "https://api.elevenlabs.io/v1/music/video-to-music"


def main() -> int:
    args = parse_args()
    load_env(Path(args.env_file) if args.env_file else Path(__file__).with_name(".env"))

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv) if args.output_csv else default_output_csv(input_csv)
    if args.in_place:
        output_csv = input_csv

    run_dir = Path(args.run_dir) if args.run_dir else Path(__file__).with_name("runs") / f"catalog_music_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows, fieldnames = read_csv(input_csv)
    ensure_columns(fieldnames, [args.output_column, args.status_column, args.error_column])
    if args.limit != 0 and not os.getenv("ELEVENLABS_API_KEY"):
        raise RuntimeError("ELEVENLABS_API_KEY is missing. Put it in sound_effect_agent/.env or export it.")

    uploader = None if args.no_upload else RemoteUploader()
    pending = pending_rows(rows, args)
    total_pending = len(pending)

    for progress_index, (index, row) in enumerate(pending, start=1):
        progress = format_progress(progress_index, total_pending, index, len(rows))

        row_dir = run_dir / safe_row_id(row, index)
        row_dir.mkdir(parents=True, exist_ok=True)
        try:
            video_url = (row.get(args.video_column) or "").strip()
            print(f"{progress} processing {video_url}", flush=True)
            source_video = download_file(video_url, row_dir / "source.mp4")
            duration = probe_duration(source_video)
            if duration <= 0:
                raise RuntimeError("could not probe video duration")

            music_path = row_dir / "music.mp3"
            generate_music_from_video(
                video_path=source_video,
                output_path=music_path,
                api_key=os.environ["ELEVENLABS_API_KEY"],
                model_id=args.model_id,
                output_format=args.music_output_format,
            )

            output_video = row_dir / "video_with_music.mp4"
            render_with_music(
                source_video=source_video,
                music_path=music_path,
                output_video=output_video,
                duration=duration,
                bgm_volume=args.bgm_volume,
                source_volume=args.source_volume,
            )

            uploaded_url = str(output_video) if args.no_upload else uploader.upload_to_sg(output_video)
            row[args.output_column] = uploaded_url
            row[args.status_column] = "success"
            row[args.error_column] = ""
            write_csv(output_csv, rows, fieldnames)
            print(f"{progress} success {uploaded_url}", flush=True)
        except Exception as exc:
            row[args.status_column] = "failed"
            row[args.error_column] = str(exc)[:1000]
            write_csv(output_csv, rows, fieldnames)
            print(f"{progress} failed: {exc}", file=sys.stderr, flush=True)
            if args.fail_fast:
                raise

    write_csv(output_csv, rows, fieldnames)
    print(f"wrote {output_csv}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ElevenLabs background music for catalog gen_videos and write uploaded video URLs back to CSV.")
    parser.add_argument("--input-csv", default=str(DEFAULT_CSV))
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--video-column", default="gen_videos")
    parser.add_argument("--output-column", default="music_video_url")
    parser.add_argument("--status-column", default="music_status")
    parser.add_argument("--error-column", default="music_error")
    parser.add_argument("--start-row", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--model-id", default="music_v1")
    parser.add_argument("--music-output-format", default="mp3_44100_128")
    parser.add_argument("--bgm-volume", type=float, default=0.22)
    parser.add_argument("--source-volume", type=float, default=1.0)
    return parser.parse_args()


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        if not reader.fieldnames:
            raise RuntimeError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def ensure_columns(fieldnames: list[str], columns: list[str]) -> None:
    for column in columns:
        if column and column not in fieldnames:
            fieldnames.append(column)


def pending_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[tuple[int, dict[str, str]]]:
    pending = []
    for index, row in enumerate(rows, start=1):
        if args.start_row and index < args.start_row:
            continue
        if not (row.get(args.video_column) or "").strip():
            row[args.status_column] = "skipped_empty_video"
            continue
        if (row.get(args.output_column) or "").strip() and not args.rerun:
            continue
        pending.append((index, row))
        if args.limit is not None and len(pending) >= args.limit:
            break
    return pending


def format_progress(progress_index: int, total_pending: int, row_index: int, total_rows: int) -> str:
    return f"[{progress_index}/{total_pending} row={row_index}/{total_rows}]"


def default_output_csv(input_csv: Path) -> Path:
    return input_csv.with_name(f"{input_csv.stem}_with_music{input_csv.suffix}")


def safe_row_id(row: dict[str, str], index: int) -> str:
    raw = row.get("unique_id") or row.get("product_id") or f"row_{index:04d}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return f"{index:04d}_{safe[:80] or 'row'}"


def download_file(url: str, output_path: Path) -> Path:
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=600) as response:
        output_path.write_bytes(response.read())
    return output_path


def generate_music_from_video(
    *,
    api_key: str,
    video_path: Path,
    output_path: Path,
    model_id: str,
    output_format: str,
) -> Path:
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path
    boundary = f"----sound-effect-agent-{int(time.time() * 1000)}"
    body = multipart_body(
        boundary=boundary,
        fields={"model_id": model_id},
        files=[("videos", video_path.name, video_path, "video/mp4")],
    )
    query = f"?output_format={urllib.parse.quote(output_format)}" if output_format else ""
    request = urllib.request.Request(
        ELEVEN_VIDEO_TO_MUSIC_URL + query,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "xi-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            output_path.write_bytes(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ElevenLabs music generation failed: HTTP {exc.code} {detail}") from exc
    return output_path


def multipart_body(boundary: str, fields: dict[str, str], files: list[tuple[str, str, Path, str]]) -> bytes:
    chunks = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, filename, path, content_type in files:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8"))
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True,
        text=True,
        capture_output=True,
    )
    return float(result.stdout.strip())


def has_audio_stream(path: Path) -> bool:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        check=False,
        text=True,
        capture_output=True,
    )
    return bool(result.stdout.strip())


def render_with_music(source_video: Path, music_path: Path, output_video: Path, duration: float, bgm_volume: float, source_volume: float) -> Path:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    audio_exists = has_audio_stream(source_video)
    cmd = build_ffmpeg_command(source_video, music_path, output_video, duration, bgm_volume, source_volume, audio_exists, video_codec="copy")
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0 and is_video_copy_container_error(result.stderr):
        cmd = build_ffmpeg_command(source_video, music_path, output_video, duration, bgm_volume, source_volume, audio_exists, video_codec="h264")
        result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed:\n{result.stderr[-4000:]}")
    return output_video


def build_ffmpeg_command(
    source_video: Path,
    music_path: Path,
    output_video: Path,
    duration: float,
    bgm_volume: float,
    source_volume: float,
    audio_exists: bool,
    video_codec: str,
) -> list[str]:
    fade_out_start = max(0.0, duration - 0.8)
    music_filter = (
        f"[1:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
        f"afade=t=in:st=0:d=0.250,afade=t=out:st={fade_out_start:.3f}:d=0.800,"
        f"volume={bgm_volume:.4f}[bgm]"
    )
    if audio_exists:
        filter_complex = (
            f"{music_filter};"
            f"[0:a]volume={source_volume:.4f}[src];"
            "[src][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.92:level=0[aout]"
        )
    else:
        filter_complex = f"{music_filter};[bgm]alimiter=limit=0.92:level=0[aout]"

    video_args = ["-c:v", "copy"] if video_codec == "copy" else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(source_video),
        "-stream_loop",
        "-1",
        "-i",
        str(music_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        *video_args,
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_video),
    ]


def is_video_copy_container_error(stderr: str) -> bool:
    text = stderr.lower()
    return (
        "could not find tag for codec" in text
        or "codec not currently supported in container" in text
        or "could not write header for output file" in text
    )


if __name__ == "__main__":
    raise SystemExit(main())
