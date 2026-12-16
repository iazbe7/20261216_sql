from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st


DATA_DIR = Path(__file__).resolve().parent
CSV_COLUMNS = {
    "訂單.csv": ["order_id", "customer_id", "order_date", "payment_status", "order_status"],
    "明細.csv": ["order_item_id", "order_id", "product_id", "subtotal"],
    "客戶.csv": ["customer_id", "gender"],
    "商品.csv": ["product_id", "category"],
}


@st.cache_data(show_spinner=False, max_entries=16)
def read_csv(content: bytes) -> pd.DataFrame:
    encodings = (
        ("utf-16",)
        if content.startswith((b"\xff\xfe", b"\xfe\xff"))
        else ("utf-8-sig", "cp950")
    )
    for encoding in encodings:
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            continue
        return pd.read_csv(
            StringIO(text), dtype="string", keep_default_na=False, na_values=[""]
        )
    raise ValueError("請將檔案另存為 UTF-8、Big5 或帶有 BOM 的 UTF-16 CSV。")


def numeric_values(values: pd.Series) -> pd.Series:
    trimmed = values.str.strip()
    grouped = trimmed.str.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", na=False)
    normalized = trimmed.where(~grouped, trimmed.str.replace(",", "", regex=False))
    return pd.to_numeric(normalized, errors="coerce").replace(
        [float("inf"), float("-inf")], pd.NA
    )


def paid_orders(orders: pd.DataFrame) -> pd.DataFrame:
    return orders.loc[
        orders["payment_status"].eq("已付款").fillna(False)
        & orders["order_status"].ne("已取消").fillna(False)
    ]


def load_sales_data(uploads, required_columns=CSV_COLUMNS) -> dict[str, pd.DataFrame]:
    uploaded = {file.name: file for file in uploads}
    if uploads and (len(uploads) != len(CSV_COLUMNS) or uploaded.keys() != CSV_COLUMNS.keys()):
        raise ValueError("請一起上傳訂單.csv、明細.csv、客戶.csv、商品.csv。")

    tables = {}
    for name, columns in required_columns.items():
        try:
            content = uploaded[name].getvalue() if uploaded else (DATA_DIR / name).read_bytes()
            table = read_csv(content)
        except (OSError, ValueError) as error:
            raise ValueError(f"無法讀取 {name}。{error}") from error

        missing = set(columns).difference(table.columns)
        if missing:
            raise ValueError(f"{name} 缺少欄位 {'、'.join(sorted(missing))}。")
        table = table.loc[:, columns]
        key = columns[0]
        if table[key].isna().any() or table[key].duplicated().any():
            raise ValueError(f"{name} 的 {key} 必須有值且不可重複。")
        tables[name] = table
    return tables
