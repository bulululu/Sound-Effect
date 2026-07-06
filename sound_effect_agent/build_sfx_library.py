from __future__ import annotations

import argparse
import csv
import json
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


FIELDS = [
    "sfx_id",
    "file_name",
    "source",
    "path",
    "function",
    "acoustic_form",
    "style",
    "intensity",
    "duration",
    "tail",
    "voice_conflict",
    "description",
    "recommended_industries",
    "restricted_industries",
    "sensitive_safe",
    "status",
    "notes",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build the canonical local SFX library.")
    parser.add_argument("--source", required=True, help="Source tagging CSV.")
    parser.add_argument("--output", default=str(root / "library" / "sfx_library.csv"), help="Canonical output CSV.")
    parser.add_argument("--assets-dir", default=str(root / "library" / "assets"), help="Local asset directory.")
    parser.add_argument("--download-timeout", type=int, default=300, help="Download timeout seconds.")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = read_rows(source)
    canonical_rows = []
    for index, row in enumerate(rows, start=1):
        canonical_rows.append(build_row(index, row, root, assets_dir, args.download_timeout))

    with output.open("w", encoding="utf-8-sig", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(canonical_rows)

    ready = sum(1 for row in canonical_rows if row["status"] == "ready")
    print(json.dumps({"output": str(output), "total": len(canonical_rows), "ready": ready, "not_ready": len(canonical_rows) - ready}, ensure_ascii=False))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file_obj:
        return list(csv.DictReader(file_obj))


def build_row(index: int, row: dict, root: Path, assets_dir: Path, timeout: int) -> dict:
    function = clean(row.get("function"))
    acoustic_form = parse_list(row.get("acoustic_form"))
    style = parse_list(row.get("style"))
    intensity = clean(row.get("intensity"))
    duration = clean(row.get("duration"))
    voice_conflict = clean(row.get("voice_conflict"))
    extension = local_extension(clean(row.get("path")))
    sfx_id = f"sfx_{index:04d}"
    file_name = f"{sfx_id}__{slug(function)}__{slug('_'.join(acoustic_form))}__{slug(intensity)}__{slug(duration)}__{slug(voice_conflict)}{extension}"
    asset_path = assets_dir / file_name
    raw_path = clean(row.get("path"))
    source = clean(row.get("source"))
    status = clean(row.get("status")) or "ready"
    notes = clean(row.get("notes"))

    if is_url(raw_path):
        ok, note = download(raw_path, asset_path, timeout)
        if not ok:
            status = "missing_asset"
            notes = append_note(notes, note)
    else:
        found = find_local_asset(raw_path, root, assets_dir, index)
        if found:
            if found.resolve() != asset_path.resolve():
                shutil.copyfile(found, asset_path)
        else:
            status = "missing_asset"
            notes = append_note(notes, f"asset not found: {raw_path}")

    return {
        "sfx_id": sfx_id,
        "file_name": file_name,
        "source": source,
        "path": str(asset_path.relative_to(root)),
        "function": function,
        "acoustic_form": json.dumps(acoustic_form, ensure_ascii=False),
        "style": json.dumps(style, ensure_ascii=False),
        "intensity": intensity,
        "duration": duration,
        "tail": clean(row.get("tail")),
        "voice_conflict": voice_conflict,
        "description": clean(row.get("description") or row.get("音效描述")),
        "recommended_industries": json.dumps(parse_list(row.get("recommended_industries")), ensure_ascii=False),
        "restricted_industries": json.dumps(parse_list(row.get("restricted_industries")), ensure_ascii=False),
        "sensitive_safe": "true" if parse_bool(row.get("sensitive_safe"), default=True) else "false",
        "status": status,
        "notes": notes,
    }


def download(url: str, output_path: Path, timeout: int) -> tuple[bool, str]:
    if output_path.exists() and output_path.stat().st_size > 0:
        return True, ""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            output_path.write_bytes(response.read())
    except Exception as exc:
        if output_path.exists() and output_path.stat().st_size == 0:
            output_path.unlink()
        return False, f"download failed: {type(exc).__name__}: {exc}"
    return output_path.exists() and output_path.stat().st_size > 0, ""


def find_local_asset(raw_path: str, root: Path, assets_dir: Path, index: int) -> Path | None:
    candidates = [
        Path(raw_path),
        root / raw_path,
        assets_dir / raw_path,
        root / "Downloads" / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    legacy_matches = sorted(assets_dir.glob(f"*{index:04d}*"))
    for candidate in legacy_matches:
        if candidate.is_file():
            return candidate
    return None


def parse_list(value: str | None) -> list[str]:
    text = clean(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [str(parsed).strip()] if str(parsed).strip() else []


def parse_bool(value: str | None, default: bool = False) -> bool:
    text = clean(value).lower()
    if not text:
        return default
    return text in {"1", "true", "yes", "y", "t"}


def clean(value: str | None) -> str:
    return str(value or "").strip()


def is_url(value: str) -> bool:
    return urlparse(value).scheme in {"http", "https"}


def local_extension(raw_path: str) -> str:
    suffix = Path(urlparse(raw_path).path).suffix.lower()
    return suffix if suffix in {".mp3", ".mp4", ".m4a", ".wav", ".aac"} else ".mp3"


def slug(value: str) -> str:
    text = "".join(char.lower() if char.isalnum() else "_" for char in value)
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_") or "na"


def append_note(notes: str, note: str) -> str:
    return f"{notes}; {note}" if notes else note


if __name__ == "__main__":
    main()
