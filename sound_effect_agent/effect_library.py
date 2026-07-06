from __future__ import annotations

import csv
import difflib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.parse import urlparse


@dataclass
class Effect:
    sfx_id: str
    file_name: str
    path: str
    function: str
    acoustic_form: list[str]
    style: list[str]
    intensity: str
    duration: str
    tail: str
    voice_conflict: str
    description: str
    recommended_industries: list[str]
    restricted_industries: list[str]
    sensitive_safe: bool
    status: str
    source_index: int

    def to_dict(self) -> dict:
        return asdict(self)


class EffectLibrary:
    def __init__(self, csv_path: Path, downloads_dir: Path | None = None) -> None:
        self.csv_path = csv_path
        self.downloads_dir = downloads_dir or csv_path.parent / "Downloads"
        self.effects = self._load(csv_path)

    def recall(self, match: dict, limit: int = 3, primary_industry: str = "", sensitive: bool = False) -> list[dict]:
        scored = []
        for effect in self.effects:
            if effect.status and effect.status != "ready":
                continue
            if primary_industry and primary_industry in effect.restricted_industries:
                continue
            if sensitive and not effect.sensitive_safe:
                continue
            score = self._score(effect, match, primary_industry=primary_industry)
            if score > 0:
                item = effect.to_dict()
                item["score"] = score
                scored.append(item)
        scored.sort(key=lambda item: (-item["score"], item["sfx_id"]))
        return scored[:limit]

    def _score(self, effect: Effect, match: dict, primary_industry: str = "") -> int:
        score = 0
        function = str(match.get("function") or "")
        acoustic_form = set(match.get("acoustic_form") or [])
        style = set(match.get("style") or [])
        intensity = str(match.get("intensity") or "")
        duration = str(match.get("duration") or "")
        tail = str(match.get("tail") or "")
        voice_conflict = str(match.get("voice_conflict") or "")

        if primary_industry and primary_industry in effect.recommended_industries:
            score += 4
        if effect.function == function:
            score += 5
        score += 3 * len(acoustic_form.intersection(effect.acoustic_form))
        score += 2 * len(style.intersection(effect.style))
        if effect.intensity == intensity:
            score += 2
        if effect.duration == duration:
            score += 1
        if effect.tail == tail:
            score += 1
        if effect.voice_conflict == voice_conflict:
            score += 1
        return score

    def _load(self, csv_path: Path) -> list[Effect]:
        with csv_path.open(encoding="utf-8-sig", newline="") as file_obj:
            raw_rows = list(csv.reader(file_obj))
        header_index = next((index for index, row in enumerate(raw_rows) if "sfx_id" in row), None)
        if header_index is None:
            raise ValueError(f"{csv_path} does not contain a sfx_id header row.")
        header = dedupe_header(raw_rows[header_index])
        effects = []
        for source_index, values in enumerate(raw_rows[header_index + 1 :], start=1):
            if not any(value.strip() for value in values):
                continue
            row = dict(zip(header, values))
            if not any(row.get(key) for key in ("file_name", "path", "original_file_name", "canonical_file_name", "asset_path", "original_path")):
                continue
            effects.append(self._row_to_effect(row, source_index))
        return effects

    def _row_to_effect(self, row: dict, source_index: int) -> Effect:
        file_name = clean_text(row.get("file_name") or row.get("original_file_name") or row.get("canonical_file_name"))
        raw_path = clean_text(row.get("asset_path") or row.get("path") or row.get("original_path"))
        path = self._resolve_path(raw_path, file_name, source_index)
        return Effect(
            sfx_id=clean_text(row.get("sfx_id")) or f"SFX_{source_index:04d}",
            file_name=file_name,
            path=path,
            function=clean_text(row.get("function")),
            acoustic_form=parse_list(row.get("acoustic_form")),
            style=parse_list(row.get("style")),
            intensity=clean_text(row.get("intensity")),
            duration=clean_text(row.get("duration")),
            tail=clean_text(row.get("tail")),
            voice_conflict=clean_text(row.get("voice_conflict")),
            description=clean_text(row.get("description") or row.get("音效描述")),
            recommended_industries=parse_list(row.get("recommended_industries")),
            restricted_industries=parse_list(row.get("restricted_industries")),
            sensitive_safe=parse_bool(row.get("sensitive_safe"), default=True),
            status=clean_text(row.get("status")),
            source_index=source_index,
        )

    def _resolve_path(self, raw_path: str, file_name: str, source_index: int) -> str:
        if raw_path and not is_url(raw_path):
            candidate = self.csv_path.parent / raw_path
            if candidate.exists():
                return str(candidate)
            candidate = self.csv_path.parent.parent / raw_path
            if candidate.exists():
                return str(candidate)
        if source_index <= 15 and raw_path:
            return raw_path
        if file_name:
            candidate = self.downloads_dir / file_name
            if candidate.exists():
                return str(candidate)
            fuzzy = find_close_file(self.downloads_dir, file_name)
            if fuzzy:
                return str(fuzzy)
        if raw_path and is_url(raw_path):
            return raw_path
        if raw_path:
            candidate = self.downloads_dir / raw_path
            if candidate.exists():
                return str(candidate)
        return raw_path

    def validation_report(self) -> dict:
        missing = []
        for effect in self.effects:
            if not is_url(effect.path) and not Path(effect.path).exists():
                missing.append({"sfx_id": effect.sfx_id, "file_name": effect.file_name, "path": effect.path})
        return {"total": len(self.effects), "missing_files": missing}


def dedupe_header(header: list[str]) -> list[str]:
    seen = {}
    result = []
    for value in header:
        key = clean_text(value) or "extra"
        count = seen.get(key, 0)
        seen[key] = count + 1
        result.append(key if count == 0 else f"{key}_{count}")
    return result


def parse_list(value: str | None) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [str(parsed).strip()]


def parse_bool(value: str | None, default: bool = False) -> bool:
    text = clean_text(value).lower()
    if not text:
        return default
    return text in {"1", "true", "yes", "y", "t"}


def clean_text(value: str | None) -> str:
    return str(value or "").strip()


def is_url(value: str) -> bool:
    return urlparse(value).scheme in {"http", "https"}


def find_close_file(directory: Path, file_name: str) -> Path | None:
    if not directory.exists():
        return None
    names = [path.name for path in directory.iterdir() if path.is_file()]
    matches = difflib.get_close_matches(file_name, names, n=1, cutoff=0.72)
    if not matches:
        return None
    return directory / matches[0]
