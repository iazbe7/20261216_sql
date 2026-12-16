import pandas as pd
import streamlit as st


def show_chart(data: pd.DataFrame, spec: dict, *, container=st) -> None:
    """Render a dashboard chart with horizontal axis text."""
    config = dict(spec.get("config", {}))
    config["axisX"] = {**config.get("axisX", {}), "labelAngle": 0, "titleAngle": 0}
    config["axisY"] = {
        **config.get("axisY", {}),
        "labelAngle": 0,
        "titleAngle": 0,
        "titleAlign": "right",
        "titleBaseline": "middle",
    }
    container.vega_lite_chart(data, {**spec, "config": config}, width="stretch")
