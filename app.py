"""Optional Streamlit dashboard for the generated validation evidence."""
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st

ARTIFACTS = Path("artifacts")
st.set_page_config(page_title="Liquidity Model Validation", layout="wide")
st.title("Behavioural Liquidity Model Validation")
st.caption("Synthetic teaching portfolio · results are illustrative, not bank data")
if not (ARTIFACTS / "metrics.json").exists():
    st.warning("Run `python -m liquidity_validation.pipeline` from the repository root first.")
    st.stop()
metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
scenarios = pd.read_csv(ARTIFACTS / "scenario_summary.csv")
monthly = pd.read_csv(ARTIFACTS / "monthly_backtest.csv")
segments = pd.read_csv(ARTIFACTS / "segment_backtest.csv")
a, b, c, d = st.columns(4)
a.metric("Account-month records", f"{metrics['observations']:,}")
b.metric("Test-period outflow", f"€{metrics['actual_test_outflow_eur']/1e6:,.1f}m")
c.metric("Historical model bias", f"{metrics['historical_average_underestimate_pct']:.1f}% under")
d.metric("Challenger ROC-AUC", f"{metrics['challenger_auc']:.3f}")
st.subheader("Out of time backtest")
st.plotly_chart(px.line(monthly, x="month", y=["actual_outflow", "predicted_outflow"], labels={"value":"EUR", "variable":"Series"}), use_container_width=True)
left, right = st.columns(2)
with left:
    st.subheader("Segment forecast bias")
    st.plotly_chart(px.bar(segments, x="segment", y="outflow_bias_pct", color="outflow_bias_pct", color_continuous_scale="RdYlGn_r"), use_container_width=True)
with right:
    st.subheader("Stress scenarios")
    st.plotly_chart(px.bar(scenarios, x="scenario", y="p95_outflow", color="shortfall_probability", labels={"p95_outflow":"95th percentile outflow (EUR)"}), use_container_width=True)
st.dataframe(scenarios, use_container_width=True, hide_index=True)
if (ARTIFACTS / "econometric_marginal_effects.csv").exists():
    st.subheader("Econometric marginal effects")
    effects = pd.read_csv(ARTIFACTS / "econometric_marginal_effects.csv")
    effects["label"] = effects.segment.str.replace("_", " ")
    st.plotly_chart(px.bar(effects, x="label", y="average_probability_change_pp", error_y=effects.ci95_high_pp-effects.average_probability_change_pp, error_y_minus=effects.average_probability_change_pp-effects.ci95_low_pp, labels={"label":"Customer segment", "average_probability_change_pp":"Change in withdrawal probability (percentage points)"}), use_container_width=True)
    st.caption("Change associated with a one percentage point increase in the rate gap; 95% confidence intervals use account-clustered covariance. Synthetic associations are not causal estimates.")
if Path("independent_liquidity_validation_report.pdf").exists():
    st.success("Structured validation report generated: independent_liquidity_validation_report.pdf")
st.info("The reverse stress threshold is an illustrative one factor boundary. It is not a forecast or regulatory liquidity measure.")
