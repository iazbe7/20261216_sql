from datetime import date, timedelta

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sales_data import load_sales_data, numeric_values, paid_orders


MEMBERSHIP_COLUMNS = {
    "訂單.csv": ["order_id", "customer_id", "payment_status", "order_status"],
    "明細.csv": ["order_item_id", "order_id", "quantity", "subtotal"],
    "客戶.csv": ["customer_id", "gender", "registration_date", "age", "membership_level"],
}
DATE_ORIGIN = date(1970, 1, 1)
NUMERIC_FEATURES = ["registration_days", "age", "purchase_amount", "purchase_quantity"]
FEATURES = ["gender", *NUMERIC_FEATURES]
SILVER = "銀卡會員"


def prepare_customers(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = paid_orders(tables["訂單.csv"])[["order_id", "customer_id"]]
    details = tables["明細.csv"][["order_id", "subtotal", "quantity"]]
    purchases = orders.merge(details, on="order_id", how="left", validate="one_to_many")
    purchases["purchase_amount"] = numeric_values(purchases["subtotal"])
    purchases["purchase_quantity"] = numeric_values(purchases["quantity"])
    amount = purchases["purchase_amount"]
    quantity = purchases["purchase_quantity"]
    incomplete = purchases.loc[
        amount.isna() | amount.lt(0) | quantity.isna() | quantity.lt(1) | quantity.mod(1).ne(0),
        "customer_id",
    ]
    # Keep zero-purchase customers, but exclude those with incomplete paid orders.
    totals = purchases.groupby("customer_id")[["purchase_amount", "purchase_quantity"]].sum()
    customers = tables["客戶.csv"]
    customers = customers.loc[~customers["customer_id"].isin(incomplete)].copy()
    customers = customers.join(totals, on="customer_id", validate="one_to_one")
    customers[["purchase_amount", "purchase_quantity"]] = customers[
        ["purchase_amount", "purchase_quantity"]
    ].fillna(0)

    registration = pd.to_datetime(customers["registration_date"], format="mixed", errors="coerce", utc=True)
    customers["registration_days"] = (registration.dt.normalize() - pd.Timestamp(DATE_ORIGIN, tz="UTC")).dt.days
    customers["age"] = numeric_values(customers["age"])
    for column in ("gender", "membership_level"):
        customers[column] = customers[column].str.strip().replace("", pd.NA)
    customers = customers.dropna(subset=[*FEATURES, "membership_level"])
    customers = customers.loc[customers["age"].ge(1) & customers["age"].mod(1).eq(0)].copy()
    customers["is_silver"] = customers["membership_level"].eq(SILVER)
    return customers[[*FEATURES, "is_silver"]].reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=8)
def fit_classifier(customers: pd.DataFrame) -> tuple[Pipeline, float]:
    features = customers[FEATURES]
    labels = customers["is_silver"]
    preprocess = ColumnTransformer(
        [
            ("numbers", StandardScaler(), NUMERIC_FEATURES),
            ("gender", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
        ],
    )
    model = make_pipeline(preprocess, LogisticRegression(class_weight="balanced"))

    class_counts = labels.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError("至少需要兩位銀卡會員和兩位其他等級會員的有效資料才能評估模型。")

    folds = StratifiedKFold(n_splits=min(5, int(class_counts.min())), shuffle=True, random_state=42)
    predictions = cross_val_predict(model, features, labels, cv=folds)
    validation_score = balanced_accuracy_score(labels, predictions)
    return model.fit(features, labels), validation_score


def membership_dashboard(uploads) -> None:
    st.title("銀卡會員預測")
    st.caption("資料沒有升等時間。模型分數反映客戶資料與既有銀卡會員的相似程度。")
    try:
        customers = prepare_customers(load_sales_data(uploads, MEMBERSHIP_COLUMNS))
    except ValueError as error:
        st.error(str(error))
        return
    if customers.empty:
        st.info("目前沒有可用來訓練分類模型的客戶資料。")
        return

    default_registration = DATE_ORIGIN + timedelta(days=int(customers["registration_days"].median()))
    with st.form("silver_membership"):
        profile, purchases = st.columns(2)
        gender = profile.selectbox(
            "性別", sorted(customers["gender"].unique()), index=None, placeholder="選擇性別"
        )
        registration_date = profile.date_input(
            "註冊日期",
            value=min(default_registration, date.today()),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
            format="YYYY-MM-DD",
        )
        age = profile.number_input("年齡", min_value=1, value=int(customers["age"].median()), step=1)
        purchase_amount = purchases.number_input(
            "曾購買的金額總數",
            min_value=0.0,
            value=0.0,
            step=100.0,
            format="%.2f",
            help="已付款且未取消訂單的折扣後商品小計合計，未計運費。",
        )
        purchase_quantity = purchases.number_input(
            "曾購買的數量",
            min_value=0,
            value=0,
            step=1,
            help="已付款且未取消訂單的商品件數合計。",
        )
        submitted = st.form_submit_button("預測是否為銀卡會員", type="primary")

    if not submitted:
        return
    if gender is None or registration_date is None:
        st.error("請選擇性別及註冊日期。")
        return

    with st.spinner("正在分析客戶資料…"):
        try:
            model, validation_score = fit_classifier(customers)
        except ValueError as error:
            st.error(str(error))
            return
        customer = pd.DataFrame(
            [{
                "gender": gender,
                "registration_days": (registration_date - DATE_ORIGIN).days,
                "age": age,
                "purchase_amount": purchase_amount,
                "purchase_quantity": purchase_quantity,
            }]
        )
        prediction = model.predict(customer)[0]
        score = model.predict_proba(customer)[0, 1]

    if prediction:
        st.success("預測結果：偏向銀卡會員")
    else:
        st.info("預測結果：偏向其他會員等級")
    st.metric("銀卡分類分數", f"{score:.1%}", help="模型以 50% 為分類門檻。")
    st.caption(
        f"以 {len(customers):,} 位客戶訓練。"
        f"按客戶交叉驗證的平衡準確率為 {validation_score:.1%}。"
    )
    if validation_score <= 0.5:
        st.caption("目前這些欄位對辨識銀卡會員的幫助有限。")
