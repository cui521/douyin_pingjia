from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from export_jinritemai_bad_reviews import (
    AI_FIELD_FOLLOW_UP,
    AI_FIELD_ISSUE,
    AI_FIELD_REPLY,
    AI_FIELD_TONE,
    build_llm_session,
    call_llm_for_reply_v2,
)
from export_product_review_ai_split import build_llm_credentials, log, save_xlsx


AI_FIELDS = [
    AI_FIELD_ISSUE,
    AI_FIELD_REPLY,
    AI_FIELD_FOLLOW_UP,
    AI_FIELD_TONE,
]

RETRYABLE_ERROR_MARKERS = [
    "429",
    "503",
    "504",
    "ip_rate_limit_rpd",
    "上游负载已饱和",
    "Service Unavailable",
    "Read timed out",
    "ConnectTimeout",
    "Connection aborted",
    "Connection reset",
    "temporarily unavailable",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume AI reply generation from a staged XLSX review file.")
    parser.add_argument("--stage-file", required=True, help="Path to the staged XLSX file.")
    parser.add_argument("--export-dir", default=None, help="Directory for the final XLSX file.")
    parser.add_argument("--output-name", default=None, help="Final XLSX filename.")
    parser.add_argument("--save-every", type=int, default=10, help="Save progress every N finished rows.")
    parser.add_argument("--poll-wait-seconds", type=int, default=180, help="Sleep time before retrying when all endpoints are busy.")
    parser.add_argument("--llm-base-url", required=True, help="OpenAI-compatible API base URL.")
    parser.add_argument("--llm-api-key", required=True, help="API key for AI reply analysis.")
    parser.add_argument(
        "--llm-alt",
        action="append",
        default=[],
        help="Additional LLM credential in form BASE_URL|API_KEY.",
    )
    parser.add_argument("--llm-model", default="gpt-5.4", help="Model name.")
    parser.add_argument("--llm-wire-api", choices=["chat_completions", "responses"], default="chat_completions", help="Wire API type.")
    parser.add_argument("--llm-reasoning-effort", default="xhigh", help="Reasoning effort.")
    parser.add_argument("--llm-disable-response-storage", action="store_true", default=False, help="Set store=false for responses API.")
    parser.add_argument("--llm-trust-env", action="store_true", default=True, help="Allow system proxy environment.")
    parser.add_argument("--llm-no-trust-env", dest="llm_trust_env", action="store_false", help="Disable system proxy environment.")
    parser.add_argument("--llm-proxy", default=None, help="Optional proxy.")
    parser.add_argument("--llm-timeout", type=int, default=120, help="Timeout per AI request in seconds.")
    parser.add_argument("--llm-pause-ms", type=int, default=0, help="Pause between AI requests.")
    parser.add_argument("--llm-retries", type=int, default=2, help="Retry count for transient AI failures.")
    parser.add_argument("--llm-retry-wait-ms", type=int, default=1500, help="Retry wait in milliseconds inside one endpoint call.")
    return parser.parse_args()


def final_output_path(stage_path: Path, args: argparse.Namespace) -> Path:
    export_dir = Path(args.export_dir).resolve() if args.export_dir else stage_path.parent.resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    if args.output_name:
        return export_dir / args.output_name
    name = stage_path.stem.replace("_待AI", "")
    return export_dir / f"{name}.xlsx"


def load_records(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path).fillna("")
    return df.to_dict(orient="records")


def merge_existing_success(records: list[dict[str, Any]], output_path: Path) -> list[dict[str, Any]]:
    if not output_path.exists():
        return records

    existing = pd.read_excel(output_path).fillna("").to_dict(orient="records")
    existing_by_comment_id: dict[str, dict[str, Any]] = {}
    for row in existing:
        key = str(row.get("评论ID") or "").strip()
        if key:
            existing_by_comment_id[key] = row

    if not existing_by_comment_id:
        return records

    merged_records: list[dict[str, Any]] = []
    for record in records:
        merged = dict(record)
        key = str(record.get("评论ID") or "").strip()
        old = existing_by_comment_id.get(key)
        if old and str(old.get(AI_FIELD_REPLY) or "").strip():
            for field in AI_FIELDS:
                merged[field] = old.get(field, "")
        merged_records.append(merged)
    return merged_records


def should_skip(record: dict[str, Any]) -> bool:
    return bool(str(record.get(AI_FIELD_REPLY) or "").strip())


def is_retryable_error(exc: Exception) -> bool:
    text = str(exc)
    return any(marker in text for marker in RETRYABLE_ERROR_MARKERS)


def main() -> int:
    args = parse_args()
    stage_path = Path(args.stage_file).resolve()
    output_path = final_output_path(stage_path, args)

    records = load_records(stage_path)
    records = merge_existing_success(records, output_path)
    credentials = build_llm_credentials(args)
    session = build_llm_session(SimpleNamespace(llm_trust_env=args.llm_trust_env, llm_proxy=args.llm_proxy))

    total = len(records)
    completed = sum(1 for record in records if should_skip(record))
    credential_cursor = 0

    log(f"Loaded {total} rows from staged file: {stage_path}")
    log(f"Existing successful AI rows: {completed}")
    log(f"Credential pool size: {len(credentials)}")

    for index, record in enumerate(records, start=1):
        if should_skip(record):
            continue

        while True:
            retryable_failures: list[str] = []
            finished_current_row = False

            for offset in range(len(credentials)):
                credential_index = (credential_cursor + offset) % len(credentials)
                credential = credentials[credential_index]
                merged = dict(record)
                log(f"AI analyzing row {index}/{total} via {credential['base_url']}")
                try:
                    merged.update(
                        call_llm_for_reply_v2(
                            record,
                            session=session,
                            base_url=credential["base_url"],
                            api_key=credential["api_key"],
                            model=args.llm_model,
                            wire_api=args.llm_wire_api,
                            reasoning_effort=args.llm_reasoning_effort,
                            disable_response_storage=args.llm_disable_response_storage,
                            timeout_seconds=args.llm_timeout,
                            max_retries=args.llm_retries,
                            retry_wait_ms=args.llm_retry_wait_ms,
                        )
                    )
                    records[index - 1] = merged
                    credential_cursor = (credential_index + 1) % len(credentials)
                    completed += 1
                    finished_current_row = True
                    break
                except Exception as exc:
                    if is_retryable_error(exc):
                        retryable_failures.append(f"{credential['base_url']}: {exc}")
                        log(f"Endpoint busy/unavailable for row {index}/{total}: {credential['base_url']} -> {exc}")
                        continue

                    merged[AI_FIELD_ISSUE] = f"生成失败: {exc}"
                    merged[AI_FIELD_REPLY] = ""
                    merged[AI_FIELD_FOLLOW_UP] = ""
                    merged[AI_FIELD_TONE] = ""
                    records[index - 1] = merged
                    completed += 1
                    finished_current_row = True
                    break

            if finished_current_row:
                if args.save_every > 0 and (completed % args.save_every == 0 or index == total):
                    save_xlsx(records, output_path.parent, output_path.name)
                    log(f"Saved progress {completed}/{total}: {output_path}")
                if args.llm_pause_ms > 0:
                    time.sleep(args.llm_pause_ms / 1000)
                break

            save_xlsx(records, output_path.parent, output_path.name)
            log(f"All endpoints busy for row {index}/{total}; sleeping {args.poll_wait_seconds} seconds before retry.")
            for failure in retryable_failures:
                log(f"Busy detail: {failure}")
            time.sleep(args.poll_wait_seconds)

    save_xlsx(records, output_path.parent, output_path.name)
    log(f"Saved final file: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
