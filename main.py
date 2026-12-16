import pandas as pd
import streamlit as st

from charts import show_chart
from membership import membership_dashboard
from order_forecast import order_forecast_dashboard
from sales_data import load_sales_data, numeric_values, paid_orders


PAID_ORDERS = "已付款且未取消"
ALL_ORDERS = "全部訂單"


def prepare_sales(
    tables: dict[str, pd.DataFrame], order_scope: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = tables["訂單.csv"].copy()
    details = tables["明細.csv"].copy()
    dates = pd.to_datetime(orders["order_date"], format="mixed", errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"訂單.csv 有 {dates.isna().sum():,} 筆無法辨識的訂單日期。")
    order_time = dates.dt.tz_convert("Asia/Taipei")
    orders["year"] = order_time.dt.year
    orders["month"] = order_time.dt.month

    if not details["order_id"].isin(orders["order_id"]).all():
        raise ValueError("明細.csv 有訂單編號在訂單.csv 找不到。")

    if order_scope == PAID_ORDERS:
        orders = paid_orders(orders)

    sales = details.merge(
        orders[["order_id", "customer_id", "year", "month"]],
        on="order_id",
        validate="many_to_one",
    )
    if not orders["order_id"].isin(sales["order_id"]).all():
        raise ValueError("所選範圍有訂單缺少商品明細，無法計算完整營收。")

    sales["revenue"] = numeric_values(sales["subtotal"])
    if sales["revenue"].isna().any():
        raise ValueError(f"明細.csv 有 {sales['revenue'].isna().sum():,} 筆無效的小計。")

    sales = sales.merge(tables["客戶.csv"], on="customer_id", how="left", validate="many_to_one")
    sales = sales.merge(tables["商品.csv"], on="product_id", how="left", validate="many_to_one")
    for dimension in ("gender", "category"):
        sales[dimension] = sales[dimension].str.strip().replace("", pd.NA).fillna("未填或未對應")
    return orders, sales


def show_revenue_charts(sales: pd.DataFrame) -> None:
    monthly = (
        sales.groupby("month")["revenue"]
        .sum()
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("月份")
        .reset_index(name="營收")
    )
    revenue_tooltip = {"field": "營收", "type": "quantitative", "format": ",.2f"}
    st.subheader("每月營收趨勢")
    show_chart(
        monthly,
        {
            "height": 240,
            "mark": {"type": "line", "point": True, "color": "#1857a6"},
            "encoding": {
                "x": {"field": "月份", "type": "ordinal"},
                "y": {"field": "營收", "type": "quantitative"},
                "tooltip": [{"field": "月份", "type": "ordinal"}, revenue_tooltip],
            },
        },
    )

    gender_panel, category_panel = st.columns(2)
    for panel, source, label in (
        (gender_panel, "gender", "性別"),
        (category_panel, "category", "商品分類"),
    ):
        breakdown = sales.groupby(source)["revenue"].sum().rename_axis(label).reset_index(name="營收")
        panel.subheader(f"依{label}區分營收")
        show_chart(
            breakdown,
            {
                "height": {"step": 30},
                "mark": {"type": "bar", "color": "#087b75"},
                "encoding": {
                    "x": {"field": "營收", "type": "quantitative"},
                    "y": {"field": label, "type": "nominal", "sort": "-x", "title": None},
                    "tooltip": [{"field": label, "type": "nominal"}, revenue_tooltip],
                },
            },
            container=panel,
        )


def revenue_dashboard(uploads) -> None:
    st.title("營收與訂單總覽")
    order_scope = st.sidebar.radio("訂單範圍", [PAID_ORDERS, ALL_ORDERS])
    try:
        orders, sales = prepare_sales(load_sales_data(uploads), order_scope)
    except ValueError as error:
        st.error(str(error))
        return
    if orders.empty:
        st.info("所選範圍沒有訂單。")
        return

    annual = (
        orders.groupby("year")["order_id"]
        .nunique()
        .rename("訂單數")
        .to_frame()
        .join(sales.groupby("year")["revenue"].sum().rename("總營收"))
        .sort_index(ascending=False)
    )
    annual["平均訂單營收"] = annual["總營收"] / annual["訂單數"]
    year = st.selectbox("年份", annual.index.tolist())
    st.caption("營收採商品明細折扣後小計，未計運費。平均訂單營收為總營收除以訂單數。日期依台北時間。")

    stats = annual.loc[year]
    revenue_card, count_card, average_card = st.columns(3)
    revenue_card.metric("年度總營收", f"{stats['總營收']:,.2f}")
    count_card.metric("年度訂單數", f"{int(stats['訂單數']):,}")
    average_card.metric("平均訂單營收", f"{stats['平均訂單營收']:,.2f}")

    show_revenue_charts(sales.loc[sales["year"].eq(year)])

    st.subheader("歷年比較")
    st.dataframe(
        annual[["總營收", "訂單數", "平均訂單營收"]].rename_axis("年份").reset_index(),
        hide_index=True,
        column_config={
            "總營收": st.column_config.NumberColumn(format="localized", step=0.01),
            "平均訂單營收": st.column_config.NumberColumn(format="localized", step=0.01),
        },
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="電商資料儀表板", page_icon="🛒", layout="wide")
    uploads = st.sidebar.file_uploader(
        "替換資料 CSV",
        type="csv",
        accept_multiple_files=True,
        help="預設讀取專案內的四個 CSV。替換時請一次上傳四個同名檔案。",
    )

    def revenue_page() -> None:
        revenue_dashboard(uploads)

    def membership_page() -> None:
        membership_dashboard(uploads)

    def order_forecast_page() -> None:
        order_forecast_dashboard(uploads)

    st.navigation(
        [
            st.Page(revenue_page, title="營收與訂單總覽", default=True),
            st.Page(membership_page, title="銀卡會員預測", url_path="membership"),
            st.Page(order_forecast_page, title="訂單金額預測", url_path="order-forecast"),
        ]
    ).run()


if __name__ == "__main__":
    main()
