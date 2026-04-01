from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


COL_PRODUCT_ID = "商品ID"
COL_REVIEW_TIME = "评价时间"
COL_RATING = "评价结果"


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str).fillna("")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str).fillna("")
    raise ValueError(f"Unsupported file type: {path}")


def normalize_end_date(value: str) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors="raise")
    if len(value.strip()) <= 10:
        return parsed + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return parsed


def apply_filters(
    df: pd.DataFrame,
    *,
    product_id: str | None,
    date_from: str | None,
    date_to: str | None,
    ratings: list[str] | None,
) -> pd.DataFrame:
    filtered = df.copy()

    if product_id:
        filtered = filtered[filtered[COL_PRODUCT_ID].astype(str).str.strip() == product_id.strip()].copy()

    if ratings:
        normalized_ratings = [item.strip() for item in ratings if item.strip()]
        filtered = filtered[filtered[COL_RATING].astype(str).isin(normalized_ratings)].copy()

    if date_from or date_to:
        review_times = pd.to_datetime(filtered[COL_REVIEW_TIME], errors="coerce")
        if date_from:
            start = pd.to_datetime(date_from, errors="raise")
            filtered = filtered[review_times >= start].copy()
            review_times = pd.to_datetime(filtered[COL_REVIEW_TIME], errors="coerce")
        if date_to:
            end = normalize_end_date(date_to)
            filtered = filtered[review_times <= end].copy()

    return filtered.sort_values(COL_REVIEW_TIME, ascending=False)


def save_table(df: pd.DataFrame, output_dir: Path, prefix: str) -> tuple[Path, Path]:
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"{prefix}_{timestamp}.csv"
    xlsx_path = output_dir / f"{prefix}_{timestamp}.xlsx"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False)
    return csv_path, xlsx_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Filter structured review tables by product ID, date range, and ratings.")
    parser.add_argument("input_file", help="Structured CSV/XLSX review table.")
    parser.add_argument("--product-id", help="Only keep rows for this product ID.")
    parser.add_argument("--date-from", help="Inclusive start date/time, for example 2026-03-01 or 2026-03-01 00:00:00.")
    parser.add_argument("--date-to", help="Inclusive end date/time, for example 2026-03-31 or 2026-03-31 23:59:59.")
    parser.add_argument("--ratings", nargs="+", help="Keep only these ratings, for example 中评 差评.")
    parser.add_argument("--prefix", default="jinritemai_bad_reviews_filtered", help="Output filename prefix.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input_file).resolve()
    df = load_table(input_path)
    filtered = apply_filters(
        df,
        product_id=args.product_id,
        date_from=args.date_from,
        date_to=args.date_to,
        ratings=args.ratings,
    )
    csv_path, xlsx_path = save_table(filtered, input_path.parent, args.prefix)

    print(f"rows={len(filtered)}")
    print(csv_path)
    print(xlsx_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
