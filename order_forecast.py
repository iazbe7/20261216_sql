import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from sales_data import load_sales_data, numeric_values, paid_orders


FORECAST_COLUMNS = {
    "訂單.csv": ["order_id", "order_date", "payment_status", "order_status"],
    "明細.csv": ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount", "subtotal"],
    "商品.csv": ["product_id", "product_name", "category"],
}
PRICE_FEATURES = ["product_id", "category"]


def prepare_history(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    products = tables["商品.csv"].copy()
    products["category"] = products["category"].str.strip().replace("", pd.NA).fillna("未分類")
    products["商品"] = products["product_id"] + " · " + products["product_name"].fillna("未命名商品")
    orders = paid_orders(tables["訂單.csv"])[["order_id", "order_date"]]
    history = (
        orders.merge(tables["明細.csv"], on="order_id", how="left", validate="one_to_many")
        .merge(products[PRICE_FEATURES], on="product_id", how="left", validate="many_to_one")
    )
    history["order_date"] = pd.to_datetime(history["order_date"], format="mixed", errors="coerce", utc=True)
    for column in ("quantity", "unit_price", "discount", "subtotal"):
        history[column] = numeric_values(history[column])

    quantity = history["quantity"]
    valid_lines = (
        history["order_date"].notna()
        & history["category"].notna()
        & quantity.ge(1)
        & quantity.mod(1).eq(0)
        & history["unit_price"].ge(0)
        & history["discount"].between(0, 1)
        & history["subtotal"].ge(0)
    )
    invalid_orders = history.loc[~valid_lines.fillna(False), "order_id"]
    history = history.loc[~history["order_id"].isin(invalid_orders)].copy()
    products = products.loc[products["category"].isin(history["category"])].sort_values(
        ["category", "product_name", "product_id"]
    )
    return history, products


def predict_subtotals(model: Pipeline, items: pd.DataFrame) -> pd.Series:
    unit_prices = model.predict(items[PRICE_FEATURES]).clip(min=0)
    return (unit_prices * items["quantity"] * (1 - items["discount"])).round(2)


@st.cache_data(show_spinner=False, max_entries=8)
def fit_order_model(history: pd.DataFrame) -> tuple[Pipeline, float, int]:
    orders = history[["order_id", "order_date"]].drop_duplicates().sort_values(["order_date", "order_id"])
    if len(orders) < 2:
        raise ValueError("至少需要兩筆明細完整的訂單才能訓練並驗證預測。")

    # Hold out the most recent complete orders and measure error per order.
    test_orders = orders["order_id"].iloc[len(orders) * 4 // 5 :]
    is_test = history["order_id"].isin(test_orders)
    train, test = history.loc[~is_test], history.loc[is_test]
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), Ridge(alpha=0.1))
    model.fit(train[PRICE_FEATURES], train["unit_price"])
    predicted = predict_subtotals(model, test).groupby(test["order_id"]).sum()
    actual = test.groupby("order_id")["subtotal"].sum()
    error = mean_absolute_error(actual, predicted.reindex(actual.index))
    return model.fit(history[PRICE_FEATURES], history["unit_price"]), error, len(test_orders)


def order_forecast_dashboard(uploads) -> None:
    st.title("訂單金額預測")
    st.caption("依歷史成交單價估算折扣後的商品總額，未計運費。")
    try:
        history, products = prepare_history(load_sales_data(uploads, FORECAST_COLUMNS))
    except ValueError as error:
        st.error(str(error))
        return
    if history.empty:
        st.info("目前沒有可用的歷史訂單。")
        return

    with st.form("order_forecast"):
        items = st.data_editor(
            pd.DataFrame({"商品": pd.Series([pd.NA], dtype="string"), "數量": [1], "折扣率": [0.0]}),
            key="forecast_items",
            hide_index=True,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "商品": st.column_config.SelectboxColumn(
                    options=products["商品"].tolist(), required=True, width="large"
                ),
                "數量": st.column_config.NumberColumn(min_value=1, step=1, default=1, required=True),
                "折扣率": st.column_config.NumberColumn(
                    "折扣率（%）",
                    help="減價百分比，例如輸入 10 表示九折。",
                    min_value=0,
                    max_value=100,
                    default=0.0,
                    required=True,
                ),
            },
        )
        submitted = st.form_submit_button("預測訂單金額", type="primary")

    if not submitted:
        return
    basket = items.merge(products[["商品", *PRICE_FEATURES]], on="商品", how="left", validate="many_to_one")
    basket["quantity"] = pd.to_numeric(basket["數量"], errors="coerce")
    basket["discount"] = pd.to_numeric(basket["折扣率"], errors="coerce") / 100
    valid = (
        basket["product_id"].notna()
        & basket["quantity"].ge(1)
        & basket["quantity"].mod(1).eq(0)
        & basket["discount"].between(0, 1)
    )
    if basket.empty or not valid.fillna(False).all():
        st.error("請至少填寫一項商品，數量須為正整數，折扣率須介於 0% 和 100%。")
        return

    with st.spinner("正在估算訂單金額…"):
        try:
            model, validation_error, test_count = fit_order_model(history)
        except ValueError as error:
            st.error(str(error))
            return
        basket["預測小計"] = predict_subtotals(model, basket)

    st.metric("預測訂單金額", f"{basket['預測小計'].sum():,.2f}")
    st.dataframe(
        basket[["商品", "數量", "折扣率", "預測小計"]],
        hide_index=True,
        width="stretch",
        column_config={
            "折扣率": st.column_config.NumberColumn("折扣率（%）", format="%.2f"),
            "預測小計": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    if not basket["product_id"].isin(history["product_id"]).all():
        st.caption("缺少成交紀錄的商品以同分類的歷史單價估算。")
    st.caption(f"以最近 {test_count:,} 筆訂單驗證時，每筆訂單的平均絕對誤差為 {validation_error:,.2f}。")
