from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlparse

import browser_cookie3
import pandas as pd
import requests
from playwright.sync_api import Browser, BrowserContext, Page, Response, TimeoutError, sync_playwright


TARGET_URL = (
    "https://fxg.jinritemai.com/ffa/maftersale/comment"
    "?btm_ppre=a2427.b76571.c902327.d871297"
    "&btm_pre=a2427.b76571.c902327.d871297"
    "&btm_show_id=814b3c8b-205d-4e8b-9b0f-45aefa2c73eb"
    "&tabtype=1"
    "&evaluation_detail_tab=order"
)

KEYWORDS = [
    "comment",
    "evaluate",
    "evaluation",
    "review",
    "reply",
    "rate",
    "score",
    "aftersale",
    "after_sale",
    "appraise",
    "feedback",
]

FILTER_TEXTS = {
    "last_30_days": ["近30天", "最近30天", "近一个月", "30天", "最近一个月"],
    "negative": ["差评", "不满意", "低分", "1星", "2星"],
}

COOKIE_DOMAINS = [
    ".jinritemai.com",
    "fxg.jinritemai.com",
    ".douyin.com",
    ".bytedance.com",
    ".toutiao.com",
]

AI_FIELD_ISSUE = "AI问题归因"
AI_FIELD_REPLY = "AI建议回复"
AI_FIELD_FOLLOW_UP = "AI是否需人工跟进"
AI_FIELD_TONE = "AI回复语气提示"

LLM_SYSTEM_PROMPT = (
    "你是资深电商售后评价分析助手。"
    "请基于评价行信息输出 JSON 对象，不要使用 Markdown。"
    '字段必须包含：issue_summary（简要归因，20字内），'
    'reply_suggestion（适合商家公开回复的中文文案，40到100字），'
    'follow_up_needed（是/否），tone_note（回复时应注意的语气，20字内）。'
    "不要承诺未确认的赔付，不要编造事实。信息不足时，建议礼貌邀请私信或客服联系。"
)

LLM_REPLY_EXTRA_GUIDANCE = (
    "若评价涉及烤馍碎、破损、掉渣、裂开等运输相关情况，优先向用户说明："
    "烤馍本身是酥脆口感，路途遥远时出现些许碎裂通常属于正常情况，"
    "请保持礼貌安抚并表达理解，也可简洁补一句“望理解”。"
)


LLM_STYLE_EXAMPLES = [
    "亲，咱家烤馍是老面纯碱发酵的哦，更安全健康呢！",
    "咱家是非油炸老面发酵烤馍。",
    "亲，真的非常抱歉给您带来了不好的体验，我们已经跟快递沟通协商，确保烤馍在运输途中不影响您的口感，您放心哦！",
    "亲，非常抱歉让您有这样不好的体验，咱家烤馍口味多，您下次可以换别的口味尝尝呢！",
    "烤馍本身是干性零食，会偏干些，建议搭配牛奶或粥一起口感会不错哦。",
    "香辣味的是稍微加了一点点盐微咸，主要以香辣为主。",
    "葱香的是偏咸口。",
    "亲，每个人的口味不一样，很难做到统一，实在不好意思。",
    "个人口感不同。",
    "亲，原味就是咱们纯碱老面的、小麦本身的味道哦，没有任何添加哦。",
    "烤馍口感本就酥脆，碎是正常的哦。",
    "烤馍干香偏酥脆，葱香味会偏咸些。",
    "香辣味本是微咸偏香辣。",
    "亲，非常抱歉没让您满意呢，个人口感不同的哦，葱香这款偏咸口一些，您下次也可以换个别的口味试试哦。",
    "亲，抱歉让您收到碎了。烤馍本身酥脆，快递运输颠簸有些碎属正常范围呢，望理解，若碎得较多可联系客服。",
]

LOCAL_PRODUCT_GUIDANCE_PATH = Path(os.environ.get("JRTM_PRODUCT_GUIDANCE_FILE", "product_guidance.local.json"))


@lru_cache(maxsize=1)
def load_product_specific_guidance() -> dict[str, str]:
    if not LOCAL_PRODUCT_GUIDANCE_PATH.exists():
        return {}

    try:
        data = json.loads(LOCAL_PRODUCT_GUIDANCE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}

    if not isinstance(data, dict):
        return {}

    result: dict[str, str] = {}
    for key, value in data.items():
        product_id = str(key).strip()
        note = str(value).strip()
        if product_id and note:
            result[product_id] = note
    return result


def build_prompt_record(record: dict[str, Any]) -> dict[str, Any]:
    prompt_record = {k: v for k, v in record.items() if not k.startswith("_")}
    product_id = str(prompt_record.get("商品ID") or prompt_record.get("product_id") or "").strip()
    extra_notes: list[str] = []
    product_guidance = load_product_specific_guidance()
    if product_id and product_id in product_guidance:
        extra_notes.append(product_guidance[product_id])
    if extra_notes:
        prompt_record["AI补充说明"] = " ".join(extra_notes)
    return prompt_record


def effective_llm_system_prompt() -> str:
    style_text = "\n".join(f"- {example}" for example in LLM_STYLE_EXAMPLES)
    return (
        f"{LLM_SYSTEM_PROMPT}\n"
        f"{LLM_REPLY_EXTRA_GUIDANCE}\n"
        "在不改变商家既有口径和事实的前提下，可以适度润色语句，让回复更自然、顺口、柔和，更像人工客服表达。\n"
        "不要要求客户私信发送订单信息，如需引导处理，只建议联系客服。\n"
        "描述口味差异时，请优先使用“个人口感不同”，不要使用“众口难调”。\n"
        "若评价只是口味不合、偏咸、偏淡、难吃、不合口感等，不要引导联系客服，也不要写“若口味不合，可联系客服反馈哦”这类表述。\n"
        "最终生成的商家公开回复请严格控制在20到50字，以简短、自然、好沟通为准。\n"
        "回复风格请尽量贴近以下商家常用话术，保持亲切、安抚、口语化：\n"
        f"{style_text}"
    )


@dataclass
class CaptureState:
    capture_dir: Path
    response_index: int = 0
    saved_json_files: list[Path] = field(default_factory=list)
    candidate_urls: list[str] = field(default_factory=list)

    def next_json_path(self, url: str) -> Path:
        parsed = urlparse(url)
        safe_path = re.sub(r"[^A-Za-z0-9._-]+", "_", parsed.path.strip("/"))[:80] or "root"
        self.response_index += 1
        return self.capture_dir / f"{self.response_index:03d}_{safe_path}.json"


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def find_chrome_executable() -> str:
    for candidate in [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]:
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("No Chrome/Edge executable found.")


def ensure_dirs(base_dir: Path) -> tuple[Path, Path, Path]:
    profile_dir = base_dir / ".chrome-profile-jinritemai"
    capture_dir = base_dir / "captures" / datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = base_dir / "exports"
    profile_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    return profile_dir, capture_dir, export_dir


def short_url(url: str) -> str:
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query))
    keep = {k: v for k, v in query.items() if k in {"page", "page_num", "pageNo", "pageSize", "size"}}
    if keep:
        return f"{parsed.path}?{keep}"
    return parsed.path


def contains_keyword(value: str) -> bool:
    lowered = value.lower()
    return any(keyword in lowered for keyword in KEYWORDS)


def attach_response_logger(page: Page, state: CaptureState) -> None:
    def handle_response(response: Response) -> None:
        resource_type = response.request.resource_type
        if resource_type not in {"xhr", "fetch"}:
            return

        url = response.url
        headers = response.headers
        content_type = headers.get("content-type", "")
        should_try_save = "json" in content_type.lower() or contains_keyword(url)
        if not should_try_save:
            return

        try:
            body = response.text()
        except Exception:
            return

        if not body.strip():
            return

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return

        if contains_keyword(url):
            state.candidate_urls.append(url)
            log(f"Captured candidate API: {short_url(url)}")

        output_path = state.next_json_path(url)
        output_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "status": response.status,
                    "headers": headers,
                    "data": data,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        state.saved_json_files.append(output_path)

    page.on("response", handle_response)


def wait_for_login_and_page(page: Page, timeout_seconds: int) -> None:
    end_time = time.time() + timeout_seconds
    log("Opening target page and waiting for login/page content.")
    while time.time() < end_time:
        current_url = page.url
        if "fxg.jinritemai.com/ffa/maftersale/comment" in current_url:
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except TimeoutError:
                pass
            log("Target page appears to be loaded.")
            return
        time.sleep(2)
    raise TimeoutError("Timed out waiting for the target page. If login is required, complete it in the browser window and rerun.")


def save_page_diagnostics(page: Page, capture_dir: Path, prefix: str) -> None:
    try:
        page.screenshot(path=str(capture_dir / f"{prefix}.png"), full_page=True)
    except Exception as exc:
        log(f"Screenshot failed: {exc}")

    try:
        html = page.content()
        (capture_dir / f"{prefix}.html").write_text(html, encoding="utf-8")
    except Exception as exc:
        log(f"HTML dump failed: {exc}")

    try:
        visible_texts = page.evaluate(
            """
            () => {
              const nodes = Array.from(document.querySelectorAll('button, [role="button"], a, span, div, label'));
              const texts = nodes
                .map(node => (node.innerText || '').trim())
                .filter(Boolean)
                .filter(text => text.length <= 40)
                .slice(0, 400);
              return Array.from(new Set(texts));
            }
            """
        )
        (capture_dir / f"{prefix}_texts.json").write_text(
            json.dumps(visible_texts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        log(f"Visible text dump failed: {exc}")


def try_click_text(page: Page, texts: list[str], label: str) -> bool:
    selectors = [
        lambda text: page.get_by_role("button", name=re.compile(re.escape(text))),
        lambda text: page.get_by_text(text, exact=True),
        lambda text: page.locator(f"text={text}"),
    ]
    for text in texts:
        for builder in selectors:
            locator = builder(text)
            try:
                count = locator.count()
            except Exception:
                continue
            if count == 0:
                continue
            for index in range(min(count, 5)):
                candidate = locator.nth(index)
                try:
                    candidate.scroll_into_view_if_needed(timeout=1000)
                    candidate.click(timeout=2000)
                    log(f"Applied filter {label}: {text}")
                    page.wait_for_timeout(1500)
                    return True
                except Exception:
                    continue
    log(f"Did not find a clickable control for {label}.")
    return False


def try_apply_filters(page: Page) -> None:
    for label, texts in FILTER_TEXTS.items():
        try_click_text(page, texts, label)
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except TimeoutError:
            pass


def extract_table_snapshot(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """
        () => {
          const normalize = text => (text || '').replace(/\\s+/g, ' ').trim();
          const visible = el => {
            const style = window.getComputedStyle(el);
            const rect = el.getBoundingClientRect();
            return style && style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
          };

          const tables = Array.from(document.querySelectorAll('table')).filter(visible);
          if (tables.length > 0) {
            const table = tables[0];
            const headers = Array.from(table.querySelectorAll('thead th'))
              .map(node => normalize(node.innerText))
              .filter(Boolean);
            const rows = Array.from(table.querySelectorAll('tbody tr'))
              .map(row => Array.from(row.querySelectorAll('td')).map(cell => normalize(cell.innerText)).filter(Boolean))
              .filter(row => row.length > 0);
            return { mode: 'table', headers, rows };
          }

          const rowLikes = Array.from(document.querySelectorAll('[role="row"], [class*="table-row"], [class*="row"]'))
            .filter(visible)
            .map(node => normalize(node.innerText))
            .filter(Boolean)
            .filter(text => text.length > 10)
            .slice(0, 200);

          return { mode: 'rowlike', headers: [], rows: rowLikes.map(text => [text]) };
        }
        """
    )


def normalize_headers(headers: list[str], width: int) -> list[str]:
    cleaned = [header if header else f"col_{index + 1}" for index, header in enumerate(headers)]
    while len(cleaned) < width:
        cleaned.append(f"col_{len(cleaned) + 1}")
    return cleaned[:width]


def snapshot_to_records(snapshot: dict[str, Any], page_number: int) -> list[dict[str, Any]]:
    rows = snapshot.get("rows", [])
    if not rows:
        return []

    width = max(len(row) for row in rows)
    headers = normalize_headers(snapshot.get("headers", []), width)
    records: list[dict[str, Any]] = []
    for row in rows:
        padded = row + [""] * (width - len(row))
        record = {headers[index]: padded[index] for index in range(width)}
        record["_page"] = page_number
        records.append(record)
    return records


def click_next_page(page: Page) -> bool:
    candidates = [
        page.get_by_role("button", name=re.compile("下一页")),
        page.get_by_text("下一页", exact=True),
        page.locator("text=下一页"),
    ]

    for locator in candidates:
        try:
            count = locator.count()
        except Exception:
            continue
        for index in range(min(count, 3)):
            button = locator.nth(index)
            try:
                disabled = button.is_disabled()
            except Exception:
                disabled = False
            if disabled:
                continue

            try:
                aria_disabled = button.get_attribute("aria-disabled")
                if aria_disabled and aria_disabled.lower() == "true":
                    continue
            except Exception:
                pass

            try:
                button.scroll_into_view_if_needed(timeout=1000)
                button.click(timeout=2000)
                page.wait_for_timeout(1500)
                try:
                    page.wait_for_load_state("networkidle", timeout=5000)
                except TimeoutError:
                    pass
                return True
            except Exception:
                continue
    return False


def collect_records(page: Page, capture_dir: Path, max_pages: int) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()
    stagnant_rounds = 0

    for page_number in range(1, max_pages + 1):
        page.wait_for_timeout(1200)
        if page_number == 1:
            save_page_diagnostics(page, capture_dir, "page_01")

        snapshot = extract_table_snapshot(page)
        records = snapshot_to_records(snapshot, page_number)
        signature = json.dumps(records, ensure_ascii=False, sort_keys=True)
        if records:
            log(f"Extracted {len(records)} visible rows from page {page_number}.")
            all_records.extend(records)
        else:
            log(f"No visible rows detected on page {page_number}.")

        if signature in seen_signatures:
            stagnant_rounds += 1
        else:
            stagnant_rounds = 0
        seen_signatures.add(signature)

        if stagnant_rounds >= 1:
            log("Page content repeated; stopping pagination.")
            break

        if not click_next_page(page):
            log("No usable next-page control found; stopping pagination.")
            break

    deduped = dedupe_records(all_records)
    log(f"Collected {len(deduped)} unique visible rows across pages.")
    return deduped


def dedupe_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def save_records(records: list[dict[str, Any]], export_dir: Path, prefix: str) -> tuple[Path, Path]:
    if not records:
        raise ValueError("No records to save.")
    df = pd.DataFrame(records)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = export_dir / f"{prefix}_{timestamp}.csv"
    xlsx_path = export_dir / f"{prefix}_{timestamp}.xlsx"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False)
    return csv_path, xlsx_path


def build_llm_endpoint(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    if normalized.endswith("/v1"):
        return normalized + "/chat/completions"
    return normalized + "/v1/chat/completions"


def stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def call_llm_for_reply(
    record: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
) -> dict[str, str]:
    endpoint = build_llm_endpoint(base_url)
    prompt_record = build_prompt_record(record)
    payload = {
        "model": model,
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是资深电商售后评价分析助手。"
                    "请基于评价行信息输出 JSON 对象，不要使用 Markdown。"
                    '字段必须包含：issue_summary（简要归因，20字内），'
                    'reply_suggestion（适合商家公开回复的中文文案，40到100字），'
                    'follow_up_needed（是/否），tone_note（回复时应注意的语气，20字内）。'
                    "不要承诺未确认的赔付，不要编造事实。信息不足时，建议礼貌邀请私信或客服联系。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(prompt_record, ensure_ascii=False),
            },
        ],
    }
    response = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    response_json = load_json_response_utf8(response)
    content = stringify_content(response_json["choices"][0]["message"]["content"])

    parsed: dict[str, Any]
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise ValueError(f"Unable to parse JSON from model response: {content}")
        parsed = json.loads(match.group(0))

    return {
        "AI问题归因": str(parsed.get("issue_summary", "")).strip(),
        "AI建议回复": str(parsed.get("reply_suggestion", "")).strip(),
        "AI是否需人工跟进": str(parsed.get("follow_up_needed", "")).strip(),
        "AI回复语气提示": str(parsed.get("tone_note", "")).strip(),
    }


def build_llm_endpoint_for_wire_api(base_url: str, wire_api: str) -> str:
    normalized = base_url.rstrip("/")
    if wire_api == "responses":
        if normalized.endswith("/responses"):
            return normalized
        if normalized.endswith("/v1"):
            return normalized + "/responses"
        return normalized + "/v1/responses"

    if normalized.endswith("/chat/completions"):
        return normalized
    if normalized.endswith("/v1"):
        return normalized + "/chat/completions"
    return normalized + "/v1/chat/completions"


def load_json_response_utf8(response: requests.Response) -> dict[str, Any]:
    raw = response.content
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(raw.decode("utf-8", errors="replace"))


def extract_llm_text(response_json: dict[str, Any]) -> str:
    if "choices" in response_json:
        return stringify_content(response_json["choices"][0]["message"]["content"])

    output_text = response_json.get("output_text")
    if output_text:
        return stringify_content(output_text)

    parts: list[str] = []
    for item in response_json.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            text = content.get("text")
            if text:
                parts.append(str(text))

    if parts:
        return "\n".join(parts)

    raise ValueError(f"Unable to extract model text from response: {json.dumps(response_json, ensure_ascii=False)[:1000]}")


def build_llm_session(args: argparse.Namespace) -> requests.Session:
    session = requests.Session()
    session.trust_env = getattr(args, "llm_trust_env", True)
    proxy = getattr(args, "llm_proxy", None)
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
    return session


def build_llm_payload_for_wire_api(
    record: dict[str, Any],
    *,
    model: str,
    wire_api: str,
    reasoning_effort: str | None,
    disable_response_storage: bool,
) -> dict[str, Any]:
    prompt_record = build_prompt_record(record)
    user_text = json.dumps(prompt_record, ensure_ascii=False)

    if wire_api == "responses":
        payload: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": effective_llm_system_prompt()}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_text}],
                },
            ],
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        if disable_response_storage:
            payload["store"] = False
        return payload

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": effective_llm_system_prompt()},
            {"role": "user", "content": user_text},
        ],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def call_llm_for_reply_v2(
    record: dict[str, Any],
    *,
    session: requests.Session,
    base_url: str,
    api_key: str,
    model: str,
    wire_api: str,
    reasoning_effort: str | None,
    disable_response_storage: bool,
    timeout_seconds: int,
    max_retries: int,
    retry_wait_ms: int,
) -> dict[str, str]:
    endpoint = build_llm_endpoint_for_wire_api(base_url, wire_api)
    payload = build_llm_payload_for_wire_api(
        record,
        model=model,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_response_storage=disable_response_storage,
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 2):
        try:
            response = session.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=timeout_seconds,
            )
            if response.status_code in {408, 409, 429, 500, 502, 503, 504} and attempt <= max_retries:
                log(f"LLM call returned {response.status_code}; retrying {attempt}/{max_retries}.")
                time.sleep(retry_wait_ms / 1000)
                continue

            response.raise_for_status()
            response_json = load_json_response_utf8(response)
            content = extract_llm_text(response_json)
            break
        except Exception as exc:
            last_error = exc
            if attempt > max_retries:
                raise
            log(f"LLM call failed on attempt {attempt}/{max_retries + 1}: {exc}")
            time.sleep(retry_wait_ms / 1000)
    else:
        raise RuntimeError(f"LLM call failed without response: {last_error}")

    parsed: dict[str, Any]
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise ValueError(f"Unable to parse JSON from model response: {content}")
        parsed = json.loads(match.group(0))

    return {
        AI_FIELD_ISSUE: str(parsed.get("issue_summary", "")).strip(),
        AI_FIELD_REPLY: str(parsed.get("reply_suggestion", "")).strip(),
        AI_FIELD_FOLLOW_UP: str(parsed.get("follow_up_needed", "")).strip(),
        AI_FIELD_TONE: str(parsed.get("tone_note", "")).strip(),
    }


def enrich_records_with_ai(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.llm_base_url or not args.llm_api_key:
        return records

    session = build_llm_session(args)
    enriched: list[dict[str, Any]] = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        log(f"Generating AI reply suggestion for row {index}/{total}.")
        merged = dict(record)
        try:
            merged.update(
                call_llm_for_reply_v2(
                    record,
                    session=session,
                    base_url=args.llm_base_url,
                    api_key=args.llm_api_key,
                    model=args.llm_model,
                    wire_api=getattr(args, "llm_wire_api", "chat_completions"),
                    reasoning_effort=getattr(args, "llm_reasoning_effort", None),
                    disable_response_storage=getattr(args, "llm_disable_response_storage", False),
                    timeout_seconds=args.llm_timeout,
                    max_retries=getattr(args, "llm_retries", 2),
                    retry_wait_ms=getattr(args, "llm_retry_wait_ms", 1500),
                )
            )
        except Exception as exc:
            merged["AI问题归因"] = f"生成失败: {exc}"
            merged["AI建议回复"] = ""
            merged["AI是否需人工跟进"] = ""
            merged["AI回复语气提示"] = ""
        enriched.append(merged)
        if args.llm_pause_ms > 0:
            time.sleep(args.llm_pause_ms / 1000)
    return enriched


def save_capture_summary(state: CaptureState, capture_dir: Path) -> None:
    summary = {
        "captured_files": [str(path) for path in state.saved_json_files],
        "candidate_urls": state.candidate_urls,
    }
    (capture_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_local_chrome_cookies() -> list[dict[str, Any]]:
    cookies: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    now = time.time()

    for domain in COOKIE_DOMAINS:
        try:
            jar = browser_cookie3.chrome(domain_name=domain)
        except Exception as exc:
            log(f"Reading local Chrome cookies failed for {domain}: {exc}")
            continue

        for cookie in jar:
            if not cookie.name:
                continue
            if cookie.expires and cookie.expires < now:
                continue
            key = (cookie.domain, cookie.path, cookie.name)
            if key in seen:
                continue
            seen.add(key)

            payload: dict[str, Any] = {
                "name": cookie.name,
                "value": cookie.value,
                "path": cookie.path or "/",
                "secure": bool(cookie.secure),
            }
            if cookie.domain:
                payload["domain"] = cookie.domain
            if cookie.expires and cookie.expires > 0:
                payload["expires"] = cookie.expires
            cookies.append(payload)

    return cookies


def run(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir).resolve()
    chrome_executable = args.chrome_path or find_chrome_executable()
    profile_dir, capture_dir, export_dir = ensure_dirs(base_dir)
    state = CaptureState(capture_dir=capture_dir)
    owns_browser_context = False

    log(f"Using browser: {chrome_executable}")
    log(f"Browser profile dir: {profile_dir}")
    log(f"Capture dir: {capture_dir}")

    with sync_playwright() as playwright:
        browser: Browser | None = None
        context: BrowserContext
        if args.cdp_url:
            browser = playwright.chromium.connect_over_cdp(args.cdp_url)
            if browser.contexts:
                context = browser.contexts[0]
            else:
                context = browser.new_context(viewport={"width": 1440, "height": 960})
                owns_browser_context = True
            log(f"Connected to existing Chrome via CDP: {args.cdp_url}")
        else:
            browser_type = playwright.chromium
            context = browser_type.launch_persistent_context(
                user_data_dir=str(profile_dir),
                executable_path=chrome_executable,
                headless=False,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--start-maximized",
                ],
                viewport={"width": 1440, "height": 960},
            )
            owns_browser_context = True

        try:
            page = context.pages[0] if context.pages else context.new_page()
            attach_response_logger(page, state)
            if args.import_local_chrome_cookies and not args.cdp_url:
                local_cookies = load_local_chrome_cookies()
                if local_cookies:
                    context.add_cookies(local_cookies)
                    log(f"Imported {len(local_cookies)} cookies from local Chrome.")
                else:
                    log("No reusable cookies were imported from local Chrome.")
            page.goto(args.url, wait_until="domcontentloaded", timeout=120_000)
            wait_for_login_and_page(page, timeout_seconds=args.login_timeout)
            save_page_diagnostics(page, capture_dir, "loaded")
            try_apply_filters(page)
            records = collect_records(page, capture_dir, max_pages=args.max_pages)
            save_capture_summary(state, capture_dir)

            if records:
                records = enrich_records_with_ai(records, args)
                csv_path, xlsx_path = save_records(records, export_dir, "jinritemai_bad_reviews")
                log(f"Saved CSV: {csv_path}")
                log(f"Saved XLSX: {xlsx_path}")
            else:
                log("No visible records were extracted. Check the capture files for API responses and HTML snapshots.")
                return 2

            if args.keep_open_seconds > 0:
                log(f"Keeping browser open for {args.keep_open_seconds} seconds for manual inspection.")
                time.sleep(args.keep_open_seconds)
            return 0
        finally:
            if owns_browser_context:
                context.close()
            if browser is not None and not args.cdp_url:
                browser.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export Jinritemai bad reviews to table files.")
    parser.add_argument("--url", default=TARGET_URL, help="Target Jinritemai comment page.")
    parser.add_argument("--base-dir", default=".", help="Workspace directory for profile/captures/exports.")
    parser.add_argument("--chrome-path", default=os.environ.get("CHROME_PATH"), help="Optional Chrome/Edge executable path.")
    parser.add_argument("--login-timeout", type=int, default=180, help="Seconds to wait for login/page readiness.")
    parser.add_argument("--max-pages", type=int, default=30, help="Maximum number of pages to paginate through.")
    parser.add_argument("--keep-open-seconds", type=int, default=0, help="Keep the browser window open after export.")
    parser.add_argument("--cdp-url", default=os.environ.get("JRTM_CDP_URL"), help="Connect to an already running Chrome debugging endpoint.")
    parser.add_argument("--import-local-chrome-cookies", action="store_true", default=True, help="Import cookies from the local Chrome profile before navigation.")
    parser.add_argument("--no-import-local-chrome-cookies", dest="import_local_chrome_cookies", action="store_false", help="Disable importing cookies from local Chrome.")
    parser.add_argument("--llm-base-url", default=os.environ.get("JRTM_LLM_BASE_URL"), help="OpenAI-compatible API base URL.")
    parser.add_argument("--llm-api-key", default=os.environ.get("JRTM_LLM_API_KEY"), help="API key for the reply analysis model.")
    parser.add_argument("--llm-model", default=os.environ.get("JRTM_LLM_MODEL", "gpt-5.4"), help="Model name used for reply analysis.")
    parser.add_argument("--llm-wire-api", choices=["chat_completions", "responses"], default=os.environ.get("JRTM_LLM_WIRE_API", "chat_completions"), help="OpenAI-compatible wire API to use for LLM calls.")
    parser.add_argument("--llm-reasoning-effort", default=os.environ.get("JRTM_LLM_REASONING_EFFORT"), help="Optional reasoning effort, for example high or xhigh.")
    parser.add_argument("--llm-disable-response-storage", action="store_true", default=False, help="Set store=false when using the Responses API.")
    parser.add_argument("--llm-enable-response-storage", dest="llm_disable_response_storage", action="store_false", help="Do not send store=false when using the Responses API.")
    parser.add_argument("--llm-trust-env", action="store_true", default=True, help="Allow requests to use environment or system proxy settings.")
    parser.add_argument("--llm-no-trust-env", dest="llm_trust_env", action="store_false", help="Disable environment or system proxy usage for LLM requests.")
    parser.add_argument("--llm-proxy", default=os.environ.get("JRTM_LLM_PROXY"), help="Optional explicit proxy URL for both HTTP and HTTPS LLM requests.")
    parser.add_argument("--llm-timeout", type=int, default=120, help="Timeout for each LLM request in seconds.")
    parser.add_argument("--llm-pause-ms", type=int, default=300, help="Pause between LLM requests in milliseconds.")
    parser.add_argument("--llm-retries", type=int, default=2, help="Retry count for transient LLM request failures.")
    parser.add_argument("--llm-retry-wait-ms", type=int, default=1500, help="Wait time between LLM retries in milliseconds.")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    sys.exit(run(parser.parse_args()))
