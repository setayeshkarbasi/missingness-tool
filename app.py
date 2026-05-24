import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from diagnostics import generate_synthetic_data, scan_missing, diagnose_column, apply_imputation, compare_stats

st.set_page_config(page_title="Missingness Diagnostician", layout="wide")

st.title("Missingness Diagnostician")
st.markdown("Upload a dataset and discover why your data is missing — and what to do about it.")

st.sidebar.header("Data Source")
use_demo = st.sidebar.checkbox("Use demo dataset", value=True)

if use_demo:
    df = generate_synthetic_data()
    st.sidebar.success("Demo dataset loaded: 500 rows, 6 columns")
else:
    uploaded = st.sidebar.file_uploader("Upload your CSV", type="csv")
    if uploaded:
        try:
            df = pd.read_csv(uploaded, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(uploaded, encoding="latin-1")
        st.sidebar.success(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    else:
        st.info("Upload a CSV file or use the demo dataset.")
        st.stop()

st.subheader("Dataset overview")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Missing cells", df.isnull().sum().sum())

st.subheader("Missing value scan")
scan = scan_missing(df)

def color_status(val):
    colors = {
        "ok": "background-color: #e6f4ea; color: #1e7e34",
        "low": "background-color: #fff3cd; color: #856404",
        "moderate": "background-color: #ffe5d0; color: #c25c00",
        "high": "background-color: #fde8e8; color: #a31212"
    }
    return colors.get(val, "")

styled = scan.style.map(color_status, subset=["status"])
st.dataframe(styled, use_container_width=True)

columns_with_missing = scan[scan["missing_count"] > 0]["column"].tolist()

if not columns_with_missing:
    st.success("No missing values found in this dataset.")
    st.stop()

st.subheader("Diagnose a column")
target = st.selectbox("Select a column to diagnose", columns_with_missing)

if target:
    result = diagnose_column(df, target)

    verdict = result["verdict"]
    risk = result["risk"]

    if "MNAR" in verdict:
        color = "#fde8e8"
        border = "#a31212"
        emoji = "🔴"
    elif verdict == "MAR":
        color = "#e8f0fe"
        border = "#185FA5"
        emoji = "🟡"
    else:
        color = "#e6f4ea"
        border = "#1e7e34"
        emoji = "🟢"

    st.markdown(f"""
    <div style="background:{color};border-left:4px solid {border};padding:16px;border-radius:6px;margin:12px 0">
        <div style="font-size:18px;font-weight:600;margin-bottom:6px">{emoji} {verdict}</div>
        <div style="font-size:14px;margin-bottom:8px">{result['explanation']}</div>
        <div style="font-size:13px;color:#555"><strong>Recommendation:</strong> {result['recommendation']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Distribution: observed vs missing group")
    indicator = df[target].isnull()

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    other_numeric = [c for c in numeric_cols if c != target]

    if other_numeric:
        compare_col = st.selectbox("Compare distribution of", other_numeric)

        observed_vals = df.loc[~indicator, compare_col].dropna()
        missing_vals = df.loc[indicator, compare_col].dropna()

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=observed_vals,
            name="Observed group",
            opacity=0.6,
            marker_color="#1D9E75",
            nbinsx=30
        ))
        fig.add_trace(go.Histogram(
            x=missing_vals,
            name="Missing group",
            opacity=0.6,
            marker_color="#D85A30",
            nbinsx=30
        ))
        fig.update_layout(
            barmode="overlay",
            xaxis_title=compare_col,
            yaxis_title="Count",
            legend=dict(orientation="h"),
            height=350,
            margin=dict(t=20, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("If the two distributions overlap heavily → MCAR. If they diverge → MAR or MNAR.")

    st.subheader("Correlation with other variables")
    cors = result["correlations"]
    if cors:
        cor_df = pd.DataFrame([
            {"variable": k, "r": v["r"], "p_value": v["p"], "significant": "yes" if abs(v["r"]) > 0.1 and v["p"] < 0.05 else "no"}
            for k, v in cors.items()
        ]).sort_values("r", key=abs, ascending=False)
        st.dataframe(cor_df, use_container_width=True)


    st.subheader("Before / after imputation")
    method = st.selectbox(
        "Select imputation method",
        ["mean", "median", "mode", "listwise"],
        format_func=lambda x: {
            "mean": "Mean imputation",
            "median": "Median imputation",
            "mode": "Mode (most frequent)",
            "listwise": "Listwise deletion"
        }[x]
    )

    if df[target].dtype == "object" and method in ["mean", "median"]:
        st.warning("Mean and median don't apply to categorical columns. Use mode instead.")
    else:
        stats = compare_stats(df, target, method)
        imputed_df = apply_imputation(df, target, method)

        original_vals = df[target].dropna()
        imputed_vals = imputed_df[target].dropna()

        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=original_vals,
            name="Original (no missing)",
            opacity=0.6,
            marker_color="#5B8CFF",
            nbinsx=30
        ))
        fig2.add_trace(go.Histogram(
            x=imputed_vals,
            name=f"After {method} imputation",
            opacity=0.6,
            marker_color="#FF7C43",
            nbinsx=30
        ))
        fig2.update_layout(
            barmode="overlay",
            xaxis_title=target,
            yaxis_title="Count",
            legend=dict(orientation="h"),
            height=350,
            margin=dict(t=20, b=40)
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("**Summary statistics: before vs after**")
        stats_display = pd.DataFrame({
            "metric": ["mean", "std", "min", "max", "n"],
            "original": [
                stats["original_mean"], stats["original_std"],
                stats["original_min"], stats["original_max"], stats["original_n"]
            ],
            "after imputation": [
                stats["imputed_mean"], stats["imputed_std"],
                stats["imputed_min"], stats["imputed_max"], stats["imputed_n"]
            ]
        })
        st.dataframe(stats_display, use_container_width=True)

        if method == "mean":
            st.caption("⚠️ Mean imputation shrinks variance and distorts the distribution. Visible in the chart above.")
        elif method == "listwise":
            st.caption(f"⚠️ Listwise deletion removed {stats['original_n'] - stats['imputed_n']} rows.")
