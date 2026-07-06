from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sound_effect_agent.agent import SoundEffectAgent
from sound_effect_agent.llm_client import DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL
from sound_effect_agent.renderer import render_cache_dir, render_with_sfx
from sound_effect_agent.uploader import RemoteUploader


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample videos by industry, add SFX, and write a result CSV.")
    parser.add_argument("--input", required=True, help="Input CSV path.")
    parser.add_argument("--industry-column", default="Product Level3", help="Industry/grouping column.")
    parser.add_argument("--url-column", default="url", help="Video URL column.")
    parser.add_argument("--samples-per-industry", type=int, default=5, help="Random sample count per industry.")
    parser.add_argument("--output", default="runs/industry_sample_results.csv", help="Output CSV path.")
    parser.add_argument("--run-dir", default="", help="Directory for per-video JSON, rendered videos, and caches.")
    parser.add_argument("--rerun", action="store_true", help="Ignore existing output CSV and rerun selected rows/pipelines.")
    parser.add_argument("--seed", type=int, default=20260611, help="Random seed.")
    parser.add_argument("--no-upload", action="store_true", help="Do not upload rendered videos.")
    parser.add_argument("--sfx-volume", type=float, default=1.0, help="Global SFX volume multiplier.")
    parser.add_argument("--node-model", default=DEFAULT_GEMINI_MODEL, help="Model for video analysis/node detection.")
    parser.add_argument("--match-model", default=DEFAULT_GPT_MODEL, help="Model for SFX tag matching.")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent workers.")
    parser.add_argument("--llm-min-interval", type=float, default=6.0, help="Minimum seconds between model requests across all workers.")
    parser.add_argument("--llm-max-retries", type=int, default=3, help="Max retries for any model request exception.")
    parser.add_argument("--llm-retry-sleep", type=float, default=10.0, help="Base sleep seconds for 429 retry backoff.")
    parser.add_argument("--llm-timeout", type=int, default=900, help="Model request timeout seconds.")
    parser.add_argument(
        "--pipeline",
        choices=["two_stage"],
        default="two_stage",
        help="Prompt pipeline to run.",
    )
    args = parser.parse_args()

    agent_root = Path(__file__).resolve().parent
    os.environ.setdefault("LLM_BASE_URL", "https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl")
    os.environ["SFX_LLM_MAX_RETRIES"] = str(args.llm_max_retries)
    os.environ["SFX_LLM_MIN_INTERVAL"] = str(args.llm_min_interval)
    os.environ["SFX_LLM_RETRY_SLEEP"] = str(args.llm_retry_sleep)
    os.environ["SFX_LLM_TIMEOUT"] = str(args.llm_timeout)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = agent_root / input_path
    if not output_path.is_absolute():
        output_path = agent_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir) if args.run_dir else output_path.parent
    if not run_dir.is_absolute():
        run_dir = agent_root / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(input_path)
    sampled = sample_by_industry(rows, args.industry_column, args.url_column, args.samples_per_industry, args.seed)

    pipelines = ["two_stage"]
    result_fields = build_result_fields(pipelines)
    fieldnames = list(rows[0].keys()) + result_fields
    existing_rows = [] if args.rerun or not output_path.exists() else read_rows(output_path)
    existing_by_key = {row_key(row, args.url_column): row for row in existing_rows}
    results_by_key = {}
    pending = []
    for index, row in enumerate(sampled, start=1):
        key = row_key(row, args.url_column)
        existing = existing_by_key.get(key)
        if existing:
            result_row = merge_existing_result(row, existing, result_fields)
            results_by_key[key] = result_row
            if selected_pipelines_complete(result_row, pipelines):
                continue
            pending.append((index, row, result_row))
        else:
            pending.append((index, row, None))

    write_rows(output_path, fieldnames, ordered_results(sampled, results_by_key, args.url_column))
    if not pending:
        print(f"No pending rows. Wrote {output_path}")
        return

    print(f"Rows: {len(sampled)} selected, {len(sampled) - len(pending)} already complete, {len(pending)} pending.")
    lock = Lock()
    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(process_one, index, row, existing_result, args, agent_root, run_dir, pipelines)
            for index, row, existing_result in pending
        ]
        progress = progress_iter(as_completed(futures), total=len(futures), desc="processing")
        for done_count, future in enumerate(progress, start=1):
            result_row = future.result()
            with lock:
                results_by_key[row_key(result_row, args.url_column)] = result_row
                write_rows(output_path, fieldnames, ordered_results(sampled, results_by_key, args.url_column))
            industry = result_row.get(args.industry_column, "")
            vid = result_row.get("vid") or result_row.get("TTAM Video ID") or ""
            status = " ".join(f"{pipeline}={result_row.get(f'{pipeline}_status', '')}" for pipeline in pipelines)
            progress_write(progress, f"[{done_count}/{len(pending)}] {status} {industry} {vid}")

    print(f"Wrote {output_path}")


def process_one(
    index: int,
    row: dict,
    existing_result: dict | None,
    args: argparse.Namespace,
    agent_root: Path,
    run_dir: Path,
    pipelines: list[str],
) -> dict:
    result_row = dict(existing_result or row)
    industry = row.get(args.industry_column, "")
    vid = row.get("vid") or row.get("TTAM Video ID") or f"row_{index}"
    for pipeline in pipelines:
        if result_row.get(f"{pipeline}_status") == "success" and result_row.get(f"{pipeline}_timings_json"):
            continue
        prefix = f"{pipeline}_"
        run_stem = safe_name(f"{index:03d}_{industry}_{vid}_{pipeline}")
        pipeline_started = time.monotonic()
        timings = {}
        try:
            video_url = row[args.url_column]
            result_json = run_dir / "json" / f"{run_stem}.json"
            rendered_video = run_dir / "videos" / f"{run_stem}.mp4"
            source_video = render_cache_dir(video_url, run_dir / "frame_cache") / "source.mp4"

            agent = SoundEffectAgent(
                library_csv=default_library_csv(agent_root),
                work_dir=agent_root,
                node_model=args.node_model,
                match_model=args.match_model,
                pipeline_mode=pipeline,
            )
            started = time.monotonic()
            result = agent.run(video_url, output_path=result_json, frame_source=source_video)
            timings.update(result.get("timings") or {})
            timings["agent_run_s"] = elapsed(started)
            if result.get("result"):
                started = time.monotonic()
                render_with_sfx(
                    source_video=source_video,
                    result=result,
                    output_video=rendered_video,
                    cache_dir=render_cache_dir(video_url, run_dir / "render_cache"),
                    sfx_volume=args.sfx_volume,
                )
                timings["render_s"] = elapsed(started)
                result["rendered_video"] = str(rendered_video)
            else:
                timings["render_s"] = 0.0
                result["rendered_video"] = ""
            if args.no_upload or not result.get("rendered_video"):
                rendered_url = ""
                timings["upload_s"] = 0.0
            else:
                started = time.monotonic()
                rendered_url = RemoteUploader().upload_to_sg(rendered_video)
                timings["upload_s"] = elapsed(started)
            timings["pipeline_total_s"] = elapsed(pipeline_started)

            result["rendered_url"] = rendered_url
            result["timings"] = timings
            result_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

            result_row.update(
                {
                    f"{prefix}status": "success",
                    f"{prefix}error": "",
                    f"{prefix}result_json": str(result_json),
                    f"{prefix}rendered_video": result.get("rendered_video", ""),
                    f"{prefix}rendered_url": rendered_url,
                    f"{prefix}decision": pipeline_decision(result),
                    f"{prefix}decision_reason": pipeline_decision_reason(result),
                    f"{prefix}suitability_json": json.dumps(result.get("suitability") or {}, ensure_ascii=False),
                    f"{prefix}video_profile_json": json.dumps(result.get("video_profile") or {}, ensure_ascii=False),
                    f"{prefix}nodes_summary_json": json.dumps(nodes_summary(result), ensure_ascii=False),
                    f"{prefix}filtered_nodes_json": json.dumps(result.get("filtered_nodes", []), ensure_ascii=False),
                    f"{prefix}top_sfx_ids_json": json.dumps(top_sfx_ids(result), ensure_ascii=False),
                    f"{prefix}timings_json": json.dumps(timings, ensure_ascii=False),
                }
            )
        except Exception as exc:
            timings["pipeline_total_s"] = elapsed(pipeline_started)
            result_row.update(
                {
                    f"{prefix}status": "error",
                    f"{prefix}error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
                    f"{prefix}result_json": "",
                    f"{prefix}rendered_video": "",
                    f"{prefix}rendered_url": "",
                    f"{prefix}decision": "",
                    f"{prefix}decision_reason": "",
                    f"{prefix}suitability_json": "",
                    f"{prefix}video_profile_json": "",
                    f"{prefix}nodes_summary_json": "",
                    f"{prefix}filtered_nodes_json": "",
                    f"{prefix}top_sfx_ids_json": "",
                    f"{prefix}timings_json": json.dumps(timings, ensure_ascii=False),
                }
            )
    return result_row


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file_obj:
        return list(csv.DictReader(file_obj))


def sample_by_industry(rows: list[dict], industry_column: str, url_column: str, count: int, seed: int) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        industry = row.get(industry_column)
        url = row.get(url_column)
        if industry and url:
            groups.setdefault(industry, []).append(row)
    if count <= 0:
        sampled = []
        for industry in sorted(groups):
            sampled.extend(groups[industry])
        return sampled
    rng = random.Random(seed)
    sampled = []
    for industry in sorted(groups):
        items = groups[industry]
        sampled.extend(rng.sample(items, min(count, len(items))))
    return sampled


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def default_library_csv(agent_root: Path) -> Path:
    return agent_root / "library" / "sfx_library.csv"


def build_result_fields(pipelines: list[str]) -> list[str]:
    fields = []
    for pipeline in pipelines:
        prefix = f"{pipeline}_"
        fields.extend(
            [
                f"{prefix}status",
                f"{prefix}error",
                f"{prefix}result_json",
                f"{prefix}rendered_video",
                f"{prefix}rendered_url",
                f"{prefix}decision",
                f"{prefix}decision_reason",
                f"{prefix}suitability_json",
                f"{prefix}video_profile_json",
                f"{prefix}nodes_summary_json",
                f"{prefix}filtered_nodes_json",
                f"{prefix}top_sfx_ids_json",
                f"{prefix}timings_json",
            ]
        )
    return fields


def row_key(row: dict, url_column: str) -> str:
    return (
        row.get(url_column)
        or row.get("url")
        or row.get("vid")
        or row.get("TTAM Video ID")
        or row.get("source_row_num")
        or json.dumps(row, ensure_ascii=False, sort_keys=True)
    )


def merge_existing_result(row: dict, existing: dict, result_fields: list[str]) -> dict:
    merged = dict(row)
    for field in result_fields:
        if field in existing:
            merged[field] = existing[field]
    return merged


def selected_pipelines_complete(row: dict, pipelines: list[str]) -> bool:
    return all(row.get(f"{pipeline}_status") == "success" and row.get(f"{pipeline}_timings_json") for pipeline in pipelines)


def ordered_results(sampled: list[dict], results_by_key: dict[str, dict], url_column: str) -> list[dict]:
    ordered = []
    for row in sampled:
        result_row = results_by_key.get(row_key(row, url_column))
        if result_row:
            ordered.append(result_row)
    return ordered


def safe_name(value: str) -> str:
    chars = [char if char.isalnum() else "_" for char in value]
    name = "".join(chars).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return name[:120] or "sample"


def elapsed(started: float) -> float:
    return round(time.monotonic() - started, 3)


def top_sfx_ids(result: dict) -> list[str]:
    ids = []
    for item in result.get("result", []):
        effects = item.get("recalled_effects") or []
        if effects:
            ids.append(effects[0].get("sfx_id", ""))
    return ids


def progress_iter(iterable, total: int, desc: str):
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc)


def progress_write(progress, text: str) -> None:
    write = getattr(progress, "write", None)
    if callable(write):
        write(text)
    else:
        print(text)


def pipeline_decision(result: dict) -> str:
    context = result.get("adaptation") or result.get("integrated_analysis") or {}
    decision = str(context.get("decision") or "").strip()
    if decision:
        return decision
    return "add_sfx" if result.get("filtered_nodes") else "skip_sfx"


def pipeline_decision_reason(result: dict) -> str:
    context = result.get("adaptation") or result.get("integrated_analysis") or {}
    return str(context.get("reason") or context.get("summary") or "").replace("\n", " ").strip()


def nodes_summary(result: dict) -> list[dict]:
    matches = result.get("result", [])
    summaries = []
    for index, node in enumerate(result.get("filtered_nodes", [])):
        item = matches[index] if index < len(matches) and isinstance(matches[index], dict) else {}
        effects = item.get("recalled_effects") or []
        summaries.append(
            {
                "timestamp": node.get("timestamp"),
                "node_type": node.get("node_type"),
                "reason": node.get("reason", ""),
                "sfx_id": item.get("sfx_id") or (effects[0].get("sfx_id") if effects else ""),
            }
        )
    return summaries


if __name__ == "__main__":
    main()
