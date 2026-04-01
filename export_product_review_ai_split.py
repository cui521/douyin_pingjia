from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import local
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
from playwright.sync_api import Browser, Locator, Page, Response, TimeoutError, sync_playwright

from export_jinritemai_bad_reviews import (
    AI_FIELD_FOLLOW_UP,
    AI_FIELD_ISSUE,
    AI_FIELD_REPLY,
    AI_FIELD_TONE,
    TARGET_URL,
    build_llm_session,
    call_llm_for_reply_v2,
    find_chrome_executable,
    load_local_chrome_cookies,
    wait_for_login_and_page,
)


RANK_CONFIG = [
    {"label": "中评", "rank": 2, "index": 1},
    {"label": "差评", "rank": 1, "index": 2},
]

OUTPUT_COLUMNS = [
    "评价等级",
    "用户名",
    "评价时间",
    "评价内容",
    "商品ID",
    "商品名称",
    "规格",
    "订单ID",
    "评论ID",
    "商家回复",
    AI_FIELD_ISSUE,
    AI_FIELD_REPLY,
    AI_FIELD_FOLLOW_UP,
    AI_FIELD_TONE,
]


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export one-product middle/bad reviews with AI reply suggestions.")
    parser.add_argument("--product-id", required=True, help="Target product id.")
    parser.add_argument(
        "--review-types",
        nargs="+",
        choices=[config["label"] for config in RANK_CONFIG],
        default=[config["label"] for config in RANK_CONFIG],
        help="Review categories to export.",
    )
    parser.add_argument("--url", default=TARGET_URL, help="Jinritemai comment page URL.")
    parser.add_argument("--cdp-url", default="http://127.0.0.1:9222", help="Existing Chrome CDP endpoint.")
    parser.add_argument("--export-dir", default="exports", help="Directory for output xlsx files.")
    parser.add_argument("--exclude-empty-content", action="store_true", default=True, help="Exclude rows without review text.")
    parser.add_argument("--include-empty-content", dest="exclude_empty_content", action="store_false", help="Keep rows without review text.")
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
    parser.add_argument("--llm-pause-ms", type=int, default=300, help="Pause between AI requests.")
    parser.add_argument("--llm-retries", type=int, default=2, help="Retry count for transient AI failures.")
    parser.add_argument("--llm-retry-wait-ms", type=int, default=1500, help="Retry wait in milliseconds.")
    parser.add_argument("--llm-max-workers", type=int, default=2, help="Concurrent AI worker count.")
    return parser.parse_args()


def locate_target_page(browser: Browser, url_fragment: str) -> Page:
    for context in browser.contexts:
        for page in context.pages:
            if url_fragment in page.url:
                return page
    raise RuntimeError(f"Target page not found: {url_fragment}")


def is_comment_list_response(
    response: Response,
    *,
    product_id: str | None = None,
    rank: int | None = None,
    page_index: int | None = None,
) -> bool:
    if "product/tcomment/commentList" not in response.url:
        return False
    query = parse_qs(urlparse(response.url).query)
    if product_id is not None and query.get("id", [None])[0] != product_id:
        return False
    if rank is not None and query.get("rank", [None])[0] != str(rank):
        return False
    if page_index is not None and query.get("page", [None])[0] != str(page_index):
        return False
    return response.status == 200


def ensure_order_tab(page: Page) -> None:
    order_tab = page.locator("#rc-tabs-1-tab-order")
    if order_tab.get_attribute("aria-selected") == "true":
        return
    order_tab.click()
    page.wait_for_timeout(1200)


def product_input(page: Page):
    return page.locator("input.auxo-input.auxo-input-sm.auxo-input-borderless").nth(1)


def query_button(page: Page):
    return page.locator("button.auxo-btn.auxo-btn-dashed").filter(has_text="查询").first


def one_month_quick_filter(page: Page):
    return page.locator("label.auxo-radio-button-wrapper").filter(has_text="近1个月").first


def rating_items(page: Page):
    return (
        page.locator("div.style_filterWrapper__n3Vhz:visible")
        .filter(has_text="评价等级")
        .first
        .locator("div.style_filterItem__IKqMW")
    )


def content_has_text_button(page: Page):
    return (
        page.locator("div.style_filterWrapper__n3Vhz:visible")
        .filter(has_text="评价内容")
        .first
        .locator("div.style_filterItem__IKqMW")
        .filter(has_text="有内容")
        .first
    )


def page_one_button(page: Page):
    return page.locator(
        "li.auxo-pagination-item-1:visible button:visible, li.auxo-pagination-item-1:visible a:visible, li.auxo-pagination-item-1:visible"
    ).first


def page_next_button(page: Page):
    return page.locator(
        "li.auxo-pagination-next:visible button:visible, li.auxo-pagination-next:visible a:visible, li.auxo-pagination-next:visible .auxo-pagination-item-link:visible, li.auxo-pagination-next:visible"
    ).first


def ensure_pagination_visible(page: Page) -> None:
    candidates = [
        page.locator("ul.auxo-pagination:visible").first,
        page.locator("li.auxo-pagination-next:visible").first,
        page.locator("li.auxo-pagination-item-active:visible").first,
    ]
    for locator in candidates:
        try:
            if locator.count():
                locator.scroll_into_view_if_needed(timeout=2_000)
                page.wait_for_timeout(200)
                return
        except Exception:
            continue

    for delta in (1800, 1800, 2400):
        page.mouse.wheel(0, delta)
        page.wait_for_timeout(250)
        try:
            page.locator("li.auxo-pagination-next:visible").first.scroll_into_view_if_needed(timeout=1_000)
            page.wait_for_timeout(200)
            return
        except Exception:
            continue


def click_locator_robust(page: Page, locator: Locator) -> None:
    last_error: Exception | None = None
    for _ in range(3):
        ensure_pagination_visible(page)
        try:
            locator.scroll_into_view_if_needed(timeout=2_000)
        except Exception as exc:
            last_error = exc
        for kwargs in ({"timeout": 3_000}, {"timeout": 3_000, "force": True}):
            try:
                locator.click(**kwargs)
                return
            except Exception as exc:
                last_error = exc
        try:
            locator.evaluate("(element) => element.click()")
            return
        except Exception as exc:
            last_error = exc
        page.mouse.wheel(0, 1200)
        page.wait_for_timeout(250)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Failed to click pagination control.")


def apply_product_query(page: Page, product_id: str) -> dict[str, Any]:
    field = product_input(page)
    field.click()
    field.fill(product_id)
    field.press("Tab")
    one_month_quick_filter(page).click()
    with page.expect_response(
        lambda resp: is_comment_list_response(resp, product_id=product_id),
        timeout=30_000,
    ) as response_info:
        query_button(page).click()
    response_json = response_info.value.json()
    page.wait_for_timeout(1500)
    return response_json


def ensure_has_content_filter(page: Page, *, product_id: str) -> None:
    button = content_has_text_button(page)
    current_class = button.get_attribute("class") or ""
    if "style_active__" in current_class:
        return
    with page.expect_response(
        lambda resp: is_comment_list_response(resp, product_id=product_id),
        timeout=20_000,
    ):
        button.click()
    page.wait_for_timeout(1000)


def reset_to_first_page(page: Page, *, product_id: str, rank: int) -> None:
    button = page_one_button(page)
    if "auxo-pagination-item-active" in (button.get_attribute("class") or ""):
        return
    ensure_pagination_visible(page)
    with page.expect_response(
        lambda resp: is_comment_list_response(resp, product_id=product_id, rank=rank, page_index=0),
        timeout=20_000,
    ):
        click_locator_robust(page, button)
    page.wait_for_timeout(1000)


def capture_rank_pages(page: Page, *, product_id: str, label: str, rank: int, item_index: int) -> list[dict[str, Any]]:
    items = rating_items(page)
    current_class = items.nth(item_index).get_attribute("class") or ""
    if "style_active__" in current_class:
        alt_index = 0 if item_index != 0 else 1
        try:
            with page.expect_response(
                lambda resp: "product/tcomment/commentList" in resp.url,
                timeout=15_000,
            ):
                items.nth(alt_index).click()
            page.wait_for_timeout(1000)
        except TimeoutError:
            pass

    with page.expect_response(
        lambda resp: is_comment_list_response(resp, product_id=product_id, rank=rank, page_index=0),
        timeout=20_000,
    ) as response_info:
        items.nth(item_index).click()
    first_page = response_info.value.json()
    total = int(first_page.get("total") or 0)
    page_size = len(first_page.get("data") or []) or 50
    total_pages = max(1, math.ceil(total / page_size)) if total else 1
    log(f"{label} total from live API: {total}")

    rows: list[dict[str, Any]] = list(first_page.get("data") or [])
    for next_page_index in range(1, total_pages):
        next_button = page_next_button(page)
        ensure_pagination_visible(page)
        with page.expect_response(
            lambda resp, page_index=next_page_index: is_comment_list_response(
                resp,
                product_id=product_id,
                rank=rank,
                page_index=page_index,
            ),
            timeout=20_000,
        ) as next_response_info:
            click_locator_robust(page, next_button)
        next_page = next_response_info.value.json()
        rows.extend(next_page.get("data") or [])
        page.wait_for_timeout(800)

    reset_to_first_page(page, product_id=product_id, rank=rank)
    return rows


def item_to_record(item: dict[str, Any], *, exclude_empty_content: bool) -> dict[str, Any] | None:
    content = str(item.get("content") or "").strip()
    if exclude_empty_content and not content:
        return None

    rank_info = ((item.get("tags") or {}).get("rank_info") or {}).get("name") or ""
    product = item.get("product") or {}
    comment_time = item.get("comment_time") or item.get("create_time") or 0
    comment_time_text = ""
    if comment_time:
        comment_time_text = datetime.fromtimestamp(int(comment_time)).strftime("%Y-%m-%d %H:%M:%S")

    return {
        "评价等级": str(rank_info),
        "用户名": str(item.get("user_name") or ""),
        "评价时间": comment_time_text,
        "评价内容": content,
        "商品ID": str(item.get("product_id") or ""),
        "商品名称": str(product.get("name") or ""),
        "规格": str(item.get("sku") or ""),
        "订单ID": str(item.get("order_id") or ""),
        "评论ID": str(item.get("id") or ""),
        "商家回复": str(item.get("shop_reply") or "").strip(),
    }


def dedupe_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def build_llm_credentials(args: argparse.Namespace) -> list[dict[str, str]]:
    credentials = [{"base_url": args.llm_base_url, "api_key": args.llm_api_key}]
    for raw_spec in getattr(args, "llm_alt", []) or []:
        spec = str(raw_spec).strip()
        if not spec:
            continue
        if "|" not in spec:
            raise ValueError(f"Invalid --llm-alt value: {spec}")
        base_url, api_key = spec.split("|", 1)
        base_url = base_url.strip()
        api_key = api_key.strip()
        if not base_url or not api_key:
            raise ValueError(f"Invalid --llm-alt value: {spec}")
        credentials.append({"base_url": base_url, "api_key": api_key})
    return credentials


def enrich_with_ai_parallel(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    credentials: list[dict[str, str]],
    worker_count: int,
) -> list[dict[str, Any]]:
    session_local = local()

    def get_session():
        session = getattr(session_local, "session", None)
        if session is None:
            session = build_llm_session(
                SimpleNamespace(
                    llm_trust_env=args.llm_trust_env,
                    llm_proxy=args.llm_proxy,
                )
            )
            session_local.session = session
        return session

    def enrich_one(index: int, record: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        merged = dict(record)
        credential = credentials[index % len(credentials)]
        log(f"AI analyzing row {index + 1}/{len(records)}: {record.get('璇勪环绛夌骇')} {record.get('璁㈠崟ID')}")
        try:
            merged.update(
                call_llm_for_reply_v2(
                    record,
                    session=get_session(),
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
        except Exception as exc:
            merged[AI_FIELD_ISSUE] = f"鐢熸垚澶辫触: {exc}"
            merged[AI_FIELD_REPLY] = ""
            merged[AI_FIELD_FOLLOW_UP] = ""
            merged[AI_FIELD_TONE] = ""
        if args.llm_pause_ms > 0:
            time.sleep(args.llm_pause_ms / 1000)
        return index, merged

    enriched: list[dict[str, Any] | None] = [None] * len(records)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(enrich_one, index, record)
            for index, record in enumerate(records)
        ]
        for future in as_completed(futures):
            index, merged = future.result()
            enriched[index] = merged
    return [record for record in enriched if record is not None]


def enrich_with_ai(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not records:
        return records

    credentials = build_llm_credentials(args)
    worker_count = max(1, int(getattr(args, "llm_max_workers", 1) or 1))
    worker_count = min(worker_count, len(credentials))
    if worker_count > 1:
        return enrich_with_ai_parallel(records, args, credentials, worker_count)

    session = build_llm_session(
        SimpleNamespace(
            llm_trust_env=args.llm_trust_env,
            llm_proxy=args.llm_proxy,
        )
    )

    enriched: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        merged = dict(record)
        credential = credentials[(index - 1) % len(credentials)]
        log(f"AI analyzing row {index}/{len(records)}: {record.get('评价等级')} {record.get('订单ID')}")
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
        except Exception as exc:
            merged[AI_FIELD_ISSUE] = f"生成失败: {exc}"
            merged[AI_FIELD_REPLY] = ""
            merged[AI_FIELD_FOLLOW_UP] = ""
            merged[AI_FIELD_TONE] = ""
        enriched.append(merged)
        if args.llm_pause_ms > 0:
            time.sleep(args.llm_pause_ms / 1000)
    return enriched


def save_xlsx(records: list[dict[str, Any]], export_dir: Path, filename: str) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / filename
    if records:
        df = pd.DataFrame(records)
    else:
        df = pd.DataFrame(columns=OUTPUT_COLUMNS)
    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    df = df[OUTPUT_COLUMNS]
    df.to_excel(path, index=False, sheet_name=Path(filename).stem[:31] or "Sheet1")
    return path


def connect_or_launch_target_page(playwright, args: argparse.Namespace) -> tuple[Page, Any | None]:
    try:
        browser = playwright.chromium.connect_over_cdp(args.cdp_url)
        page = locate_target_page(browser, "/ffa/maftersale/comment")
        page.bring_to_front()
        log(f"Connected to existing Chrome via CDP: {args.cdp_url}")
        return page, None
    except Exception as exc:
        log(f"CDP connection failed, launching fallback Chrome: {exc}")

    profile_dir = (Path.cwd() / ".chrome-profile-jinritemai").resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)
    context = playwright.chromium.launch_persistent_context(
        user_data_dir=str(profile_dir),
        executable_path=find_chrome_executable(),
        headless=False,
        args=[
            "--disable-blink-features=AutomationControlled",
            "--start-maximized",
        ],
        viewport={"width": 1440, "height": 960},
    )
    cookies = load_local_chrome_cookies()
    if cookies:
        context.add_cookies(cookies)
        log(f"Imported {len(cookies)} cookies from local Chrome.")
    page = context.pages[0] if context.pages else context.new_page()
    page.goto(args.url, wait_until="domcontentloaded", timeout=120_000)
    wait_for_login_and_page(page, timeout_seconds=60)
    return page, context


def main() -> int:
    args = parse_args()
    export_dir = Path(args.export_dir).resolve()
    summary: dict[str, Any] = {"product_id": args.product_id, "files": {}}
    selected_review_types = set(args.review_types)

    with sync_playwright() as playwright:
        page, owned_context = connect_or_launch_target_page(playwright, args)
        try:
            ensure_order_tab(page)
            apply_product_query(page, args.product_id)
            ensure_has_content_filter(page, product_id=args.product_id)

            for config in RANK_CONFIG:
                if config["label"] not in selected_review_types:
                    continue
                raw_items = capture_rank_pages(
                    page,
                    product_id=args.product_id,
                    label=config["label"],
                    rank=config["rank"],
                    item_index=config["index"],
                )
                structured = [
                    record
                    for record in (
                        item_to_record(item, exclude_empty_content=args.exclude_empty_content)
                        for item in raw_items
                    )
                    if record is not None
                ]
                structured = dedupe_records(structured)
                staged_path = save_xlsx(structured, export_dir, f"{config['label']}_待AI.xlsx")
                log(f"Saved staged {config['label']} xlsx before AI: {staged_path}")
                enriched = enrich_with_ai(structured, args)
                output_path = save_xlsx(enriched, export_dir, f"{config['label']}.xlsx")
                summary["files"][config["label"]] = {
                    "staged_path": str(staged_path),
                    "path": str(output_path),
                    "raw_total": len(raw_items),
                    "exported_rows": len(enriched),
                }
                log(f"Saved {config['label']} xlsx: {output_path}")

            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        finally:
            if owned_context is not None:
                owned_context.close()


if __name__ == "__main__":
    raise SystemExit(main())
