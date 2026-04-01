from __future__ import annotations

import argparse
from pathlib import Path
import re

import pandas as pd


FULL_ROW_RE = re.compile(
    r"订单ID:(?P<order_id>\d+)\s+"
    r"(?P<user_name>.*?)\s+"
    r"(?P<rating>好评|差评|中评)\s+"
    r"(?P<review_time>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})"
    r"(?P<tail>.*)$"
)

DETAIL_RE = re.compile(
    r"^\s*"
    r"(?P<review_text>.*?)"
    r"(?:(?P<status>展示中|已下架|审核中|已删除)\s+"
    r"(?P<product_title>.*?)\s+"
    r"商品ID:(?P<product_id>\d+)\s+"
    r"(?P<sku_name>.*?)\s+"
    r"规格ID:(?P<sku_id>\d+))?"
    r"(?:\s+回复\s+订单详情\s+举报)?\s*$"
)

SHORT_ROW_RE = re.compile(r"订单ID:(?P<order_id>\d+)\s+(?P<user_name>.+)$")

AI_COLUMNS = [
    "AI问题归因",
    "AI建议回复",
    "AI是否需人工跟进",
    "AI回复语气提示",
]


def parse_row(raw_text: str) -> dict[str, str]:
    text = (raw_text or "").strip()
    parsed = {
        "行类型": "",
        "订单ID": "",
        "用户名": "",
        "评价结果": "",
        "评价时间": "",
        "评价内容": "",
        "状态": "",
        "商品标题": "",
        "商品ID": "",
        "规格名称": "",
        "规格ID": "",
        "原始行文本": text,
    }

    if not text:
        parsed["行类型"] = "空行"
        return parsed

    if text.startswith("订单编号 商品信息 举报状态"):
        parsed["行类型"] = "表头行"
        return parsed

    full_match = FULL_ROW_RE.search(text)
    if full_match:
        parsed["行类型"] = "完整评价行"
        parsed["订单ID"] = full_match.group("order_id")
        parsed["用户名"] = full_match.group("user_name").strip()
        parsed["评价结果"] = full_match.group("rating").strip()
        parsed["评价时间"] = full_match.group("review_time").strip()

        detail_match = DETAIL_RE.search(full_match.group("tail"))
        if detail_match:
            parsed["评价内容"] = (detail_match.group("review_text") or "").strip()
            parsed["状态"] = (detail_match.group("status") or "").strip()
            parsed["商品标题"] = (detail_match.group("product_title") or "").strip()
            parsed["商品ID"] = (detail_match.group("product_id") or "").strip()
            parsed["规格名称"] = (detail_match.group("sku_name") or "").strip()
            parsed["规格ID"] = (detail_match.group("sku_id") or "").strip()
        else:
            parsed["评价内容"] = full_match.group("tail").strip()
        return parsed

    short_match = SHORT_ROW_RE.search(text)
    if short_match:
        parsed["行类型"] = "残缺行"
        parsed["订单ID"] = short_match.group("order_id")
        parsed["用户名"] = short_match.group("user_name").strip()
        return parsed

    parsed["行类型"] = "未识别"
    return parsed


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str).fillna("")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str).fillna("")
    raise ValueError(f"Unsupported file type: {path}")


def build_structured_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    for _, row in df.iterrows():
        raw_text = str(row.get("col_1", "")).strip()
        parsed = parse_row(raw_text)
        output = {
            "行类型": parsed["行类型"],
            "订单ID": parsed["订单ID"],
            "用户名": parsed["用户名"],
            "评价结果": parsed["评价结果"],
            "评价时间": parsed["评价时间"],
            "评价内容": parsed["评价内容"],
            "状态": parsed["状态"],
            "商品标题": parsed["商品标题"],
            "商品ID": parsed["商品ID"],
            "规格名称": parsed["规格名称"],
            "规格ID": parsed["规格ID"],
            "_page": str(row.get("_page", "")).strip(),
        }
        for col in AI_COLUMNS:
            output[col] = str(row.get(col, "")).strip()
        output["原始行文本"] = parsed["原始行文本"]
        rows.append(output)

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize exported review tables into separate columns.")
    parser.add_argument("input_file", help="Input CSV/XLSX exported review table.")
    parser.add_argument("--prefix", default="jinritemai_bad_reviews_structured", help="Output filename prefix.")
    parser.add_argument("--keep-empty-review", action="store_true", help="Keep rows whose review text is empty.")
    args = parser.parse_args()

    input_path = Path(args.input_file).resolve()
    output_dir = input_path.parent
    df = load_table(input_path)
    structured = build_structured_table(df)
    if not args.keep_empty_review:
        structured = structured[structured["评价内容"].astype(str).str.strip() != ""].copy()

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"{args.prefix}_{timestamp}.csv"
    xlsx_path = output_dir / f"{args.prefix}_{timestamp}.xlsx"
    structured.to_csv(csv_path, index=False, encoding="utf-8-sig")
    structured.to_excel(xlsx_path, index=False)

    print(csv_path)
    print(xlsx_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
