from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
import json
import sys
from pathlib import Path
from threading import Lock


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfx_agent.config import DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL
from sfx_agent.pipeline import SFXAgent


DEFAULT_CSV_PATH = "/mnt/bn/genai-nebula/wangjie/Enhancement/video_super_resolution/data/output/all_url.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch add SFX/music for videos listed in a CSV.")
    parser.add_argument("--csv-path", default=DEFAULT_CSV_PATH, help="Input CSV path.")
    parser.add_argument("--output-csv", help="Output CSV path. Defaults to overwriting --csv-path.")
    parser.add_argument("--url-column", default="output_url", help="Column containing input video URLs.")
    parser.add_argument("--result-column", default="result", help="Column to store agent decision/status.")
    parser.add_argument("--result-url-column", default="result_url", help="Column to store uploaded final video URL.")
    parser.add_argument("--result-json-column", default="result_json", help="Column to store the full raw agent JSON result.")
    parser.add_argument("--work-root", default="runs_csv", help="Directory for run artifacts.")
    parser.add_argument("--gpt-model", default=DEFAULT_GPT_MODEL)
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--max-events", type=int, default=12)
    parser.add_argument("--sfx-offset-ms", type=int, default=0)
    parser.add_argument("--analysis-mode", choices=["frames", "video", "gemini-video"], default="video")
    parser.add_argument("--skip-music", action="store_true")
    parser.add_argument("--no-upload", action="store_true", help="Do not upload final rendered video.")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess rows that already have result_url.")
    parser.add_argument("--limit", type=int, help="Only process first N eligible rows.")
    parser.add_argument("--workers", type=int, default=4, help="Number of videos to process concurrently.")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    output_csv = Path(args.output_csv) if args.output_csv else csv_path
    rows, fieldnames = read_csv(csv_path)
    ensure_columns(
        fieldnames,
        [args.result_column, args.result_url_column, args.result_json_column, "result_error", "result_run_dir"],
    )

    jobs = []
    for index, row in enumerate(rows, start=1):
        video_url = (row.get(args.url_column) or "").strip()
        if not video_url:
            row[args.result_column] = "SKIP_EMPTY_URL"
            continue
        if not args.overwrite and (row.get(args.result_url_column) or "").strip():
            continue
        if args.limit is not None and len(jobs) >= args.limit:
            break
        jobs.append((index, video_url))

    if not jobs:
        write_csv(output_csv, rows, fieldnames)
        print(f"finished: processed=0, output={output_csv}", flush=True)
        return

    write_lock = Lock()
    workers = max(1, args.workers)
    processed = 0
    print(f"starting: jobs={len(jobs)}, workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_one, index, video_url, args): (index, video_url)
            for index, video_url in jobs
        }
        for future in as_completed(futures):
            index, video_url = futures[future]
            try:
                update = future.result()
            except Exception as exc:
                update = {
                    args.result_column: "ERROR",
                    args.result_url_column: "",
                    args.result_json_column: "",
                    "result_error": str(exc).replace("\n", " ")[:2000],
                    "result_run_dir": "",
                }

            row = rows[index - 1]
            row.update(update)
            processed += 1
            status = row.get(args.result_column, "")
            result_url = row.get(args.result_url_column, "")
            print(
                f"[{processed}/{len(jobs)}] row={index} {status} -> {result_url or row.get('result_error', '')}",
                flush=True,
            )
            with write_lock:
                write_csv(output_csv, rows, fieldnames)

    print(f"finished: processed={processed}, output={output_csv}", flush=True)


def process_one(index: int, video_url: str, args: argparse.Namespace) -> dict[str, str]:
    print(f"row={index} processing {video_url}", flush=True)
    agent = SFXAgent(
        work_root=Path(args.work_root).resolve(),
        gpt_model=args.gpt_model,
        max_events=args.max_events,
        upload=not args.no_upload,
        add_music=not args.skip_music,
        analysis_mode=args.analysis_mode,
        gemini_model=args.gemini_model,
        sfx_offset_ms=args.sfx_offset_ms,
    )
    try:
        result = agent.run(video_url)
        return {
            args.result_column: result.decision,
            args.result_url_column: result.uploaded_url or result.local_video or "",
            args.result_json_column: json.dumps(asdict(result), ensure_ascii=False, separators=(",", ":")),
            "result_error": "",
            "result_run_dir": result.run_dir,
        }
    except Exception as exc:
        return {
            args.result_column: "ERROR",
            args.result_url_column: "",
            args.result_json_column: "",
            "result_error": str(exc).replace("\n", " ")[:2000],
            "result_run_dir": "",
        }


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise RuntimeError(f"CSV has no header: {path}")
        rows = [dict(row) for row in reader]
        fieldnames = list(reader.fieldnames)
    return rows, fieldnames


def ensure_columns(fieldnames: list[str], columns: list[str]) -> None:
    for column in columns:
        if column not in fieldnames:
            fieldnames.append(column)


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


if __name__ == "__main__":
    main()
