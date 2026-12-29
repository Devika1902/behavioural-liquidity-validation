"""Reproducible synthetic deposit modelling, validation, and stress analysis."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEGMENTS = ["salary_retail", "savings", "high_net_worth", "sme", "corporate", "rate_sensitive"]
BASE_HAZARD = {"salary_retail": .010, "savings": .008, "high_net_worth": .014, "sme": .018, "corporate": .022, "rate_sensitive": .020}
SCENARIOS = {
    "S01_normal": (0.0, 0.0, 1.0), "S02_rate_shock": (1.5, 0.0, 1.2),
    "S03_competitor_offer": (2.0, 0.0, 1.35), "S04_recession": (-0.5, 1.0, 1.4),
    "S05_corporate_outflow": (0.0, 0.0, 3.5), "S06_confidence_event": (-1.0, 1.5, 4.5),
    "S07_digital_run": (1.0, 0.5, 8.0), "S08_combined_stress": (2.5, 1.5, 12.0),
}


def generate_panel(accounts: int, months: int, seed: int) -> pd.DataFrame:
    """Create account-month observations with a held-out behavioural shift."""
    rng = np.random.default_rng(seed)
    seg = rng.choice(SEGMENTS, accounts, p=[.38, .20, .08, .15, .09, .10])
    balance = np.exp(rng.normal(9.4, 1.0, accounts))
    # Scale the seeded portfolio to the €5bn illustrative case from the brief.
    balance *= 5_000_000_000 / balance.sum()
    tenure = rng.integers(1, 121, accounts)
    sensitivity = np.clip(rng.beta(2, 4, accounts) + np.isin(seg, ["rate_sensitive", "corporate"]) * .25, 0, 1)
    rows = []
    for month in range(months):
        # Training history is calm; the last fifth contains an unannounced confidence shock.
        regime = 1.0 if month < int(months * .8) else 1.8
        rate_gap = .35 + .045 * month + .18 * math.sin(month / 5)
        macro = .15 * math.sin(month / 7) + (0.35 if month >= int(months * .8) else 0)
        base = np.array([BASE_HAZARD[s] for s in seg])
        logit = np.log(base / (1 - base)) + 0.25 * rate_gap * sensitivity + .35 * macro + .12 * (tenure < 6) + math.log(regime)
        p = 1 / (1 + np.exp(-logit))
        withdrawn = rng.binomial(1, np.clip(p, 0, .8))
        # A partial withdrawal fraction, with heavier tails in the shifted period.
        frac = np.where(withdrawn == 1, rng.beta(2.0, 5.0 / regime, accounts), 0.0)
        amount = balance * frac
        rows.append(pd.DataFrame({"account_id": np.arange(accounts), "month": month,
            "segment": seg, "balance": balance, "tenure_months": tenure, "rate_sensitivity": sensitivity,
            "rate_gap_pct": rate_gap, "macro_stress": macro,
            "withdrawal_event": withdrawn, "withdrawal_amount": amount,
            "withdrawal_fraction": frac}))
        balance = np.maximum(100, balance - amount)
        tenure = tenure + 1
    return pd.concat(rows, ignore_index=True)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.8f")


def run(output: Path, accounts: int = 10000, months: int = 36, simulations: int = 10000, seed: int = 20261229) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    panel = generate_panel(accounts, months, seed)
    write_csv(panel, output / "account_month.csv")

    cut = int(months * .67)
    train, test = panel[panel.month < cut].copy(), panel[panel.month >= cut].copy()
    features = ["segment", "rate_gap_pct", "macro_stress", "tenure_months"]
    prep = ColumnTransformer([("segment", OneHotEncoder(handle_unknown="ignore"), ["segment"]), ("numeric", StandardScaler(), features[1:])])
    model = make_pipeline(prep, LogisticRegression(max_iter=300, random_state=seed))
    model.fit(train[features], train.withdrawal_event)
    test["predicted_probability"] = model.predict_proba(test[features])[:, 1]
    conditional_severity = float(train.loc[train.withdrawal_event == 1, "withdrawal_fraction"].mean())
    test["predicted_amount"] = test.predicted_probability * test.balance * conditional_severity
    test["actual_amount"] = test.withdrawal_amount
    actual_rate = float(test.withdrawal_event.mean())
    pred_rate = float(test.predicted_probability.mean())
    baseline_rate = float(train.withdrawal_event.mean())
    actual_outflow = float(test.actual_amount.sum())
    model_outflow = float(test.predicted_amount.sum())
    baseline_outflow = float(test.balance.sum() * baseline_rate * .30)
    results = pd.DataFrame([
        {"model": "historical_average", "auc": None, "brier": None, "mae_amount": mean_absolute_error(test.actual_amount, np.full(len(test), baseline_rate * conditional_severity) * test.balance), "outflow_bias_pct": (baseline_outflow / max(actual_outflow, 1) - 1) * 100},
        {"model": "logistic_challenger", "auc": roc_auc_score(test.withdrawal_event, test.predicted_probability), "brier": brier_score_loss(test.withdrawal_event, test.predicted_probability), "mae_amount": mean_absolute_error(test.actual_amount, test.predicted_amount), "outflow_bias_pct": (model_outflow / max(actual_outflow, 1) - 1) * 100},
    ])
    write_csv(results, output / "backtest_metrics.csv")
    monthly = test.groupby("month", as_index=False).agg(actual_outflow=("actual_amount", "sum"), predicted_outflow=("predicted_amount", "sum"), balance=("balance", "sum"))
    write_csv(monthly, output / "monthly_backtest.csv")
    segment = test.groupby("segment", as_index=False).agg(accounts=("account_id", "nunique"), observations=("account_id", "size"), observed_event_rate=("withdrawal_event", "mean"), predicted_event_rate=("predicted_probability", "mean"), actual_outflow=("actual_amount", "sum"), predicted_outflow=("predicted_amount", "sum"))
    segment["outflow_bias_pct"] = (segment.predicted_outflow / segment.actual_outflow.clip(lower=1) - 1) * 100
    write_csv(segment, output / "segment_backtest.csv")

    # Scenario loss distribution: segment-level event and severity draws under fixed scenario shocks.
    portfolio = panel[panel.month == months - 1].groupby("segment").balance.sum().to_dict()
    rng = np.random.default_rng(seed + 1)
    scenario_rows, mc_rows = [], []
    buffer = 700_000_000.0
    for name, (rate_shock, macro_shock, multiplier) in SCENARIOS.items():
        rates = np.array([min(.90, BASE_HAZARD[s] * multiplier * (1 + .18 * rate_shock + .22 * macro_shock)) for s in SEGMENTS])
        exposures = np.array([portfolio.get(s, 0) for s in SEGMENTS], dtype=float)
        # Account count in last month by segment, then sample account event counts and severity.
        counts = panel[panel.month == months - 1].groupby("segment").size().reindex(SEGMENTS).to_numpy()
        draws = np.empty(simulations)
        for i in range(simulations):
            events = rng.binomial(counts, rates)
            severity = rng.beta(2, 5, len(SEGMENTS))
            draws[i] = np.sum(exposures * rates * .30 + exposures * severity * events / np.maximum(counts, 1))
        q95, q99 = np.quantile(draws, [.95, .99])
        scenario_rows.append({"scenario": name, "rate_shock_pp": rate_shock, "macro_stress": macro_shock, "withdrawal_multiplier": multiplier,
            "mean_outflow": draws.mean(), "p95_outflow": q95, "p99_outflow": q99, "shortfall_probability": float(np.mean(draws > buffer)),
            "buffer_eur": buffer, "mean_remaining_eur": buffer - draws.mean()})
        mc_rows.extend({"scenario": name, "simulation": j + 1, "outflow": float(draws[j])} for j in range(simulations))
    scenarios = pd.DataFrame(scenario_rows)
    write_csv(scenarios, output / "scenario_summary.csv")
    # Detailed draws are retained as a compact Parquet/CSV evidence file through DuckDB.
    con = duckdb.connect()
    con.register("mc", pd.DataFrame(mc_rows))
    con.execute("COPY mc TO ? (HEADER, DELIMITER ',')", [str(output / "monte_carlo_draws.csv")])
    con.close()

    # Reverse stress: smallest common severity multiplier at which expected outflow breaches buffer.
    base_exposure = sum(portfolio.values())
    combined = SCENARIOS["S08_combined_stress"]
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = min(.95, .02 * mid * (1 + .18 * combined[0] + .22 * combined[1]))
        if base_exposure * rate > buffer:
            hi = mid
        else:
            lo = mid
    reverse = {"liquidity_buffer_eur": buffer, "test_portfolio_eur": base_exposure,
        "combined_scenario_rate_shock_pp": combined[0], "combined_scenario_macro_stress": combined[1],
        "withdrawal_multiplier_to_breach_expected_buffer": hi,
        "implied_withdrawal_rate_at_breach": buffer / max(base_exposure, 1),
        "definition": "minimum common multiplier on a 2% baseline withdrawal rate that makes expected outflow exceed the illustrative buffer"}
    (output / "reverse_stress.json").write_text(json.dumps(reverse, indent=2), encoding="utf-8")

    # A binomial interval-free check is recorded as a transparent diagnostic.
    observed_events = int(test.withdrawal_event.sum())
    bt = binomtest(observed_events, len(test), baseline_rate)
    metrics = {"seed": seed, "accounts": accounts, "months": months, "observations": len(panel), "segments": len(SEGMENTS),
        "training_months": cut, "test_months": months-cut, "monte_carlo_draws": simulations * len(SCENARIOS),
        "actual_test_event_rate": actual_rate, "historical_training_event_rate": baseline_rate,
        "challenger_mean_predicted_event_rate": pred_rate, "conditional_withdrawal_severity": conditional_severity, "actual_test_outflow_eur": actual_outflow,
        "historical_average_outflow_eur": baseline_outflow, "challenger_outflow_eur": model_outflow,
        "historical_average_underestimate_pct": (1 - baseline_outflow / max(actual_outflow, 1)) * 100,
        "challenger_underestimate_pct": (1 - model_outflow / max(actual_outflow, 1)) * 100,
        "challenger_auc": float(results.iloc[1].auc), "challenger_brier": float(results.iloc[1].brier),
        "event_rate_backtest_binomial_pvalue": float(bt.pvalue), "liquidity_buffer_eur": buffer,
        "scenario_with_highest_shortfall_probability": str(scenarios.loc[scenarios.shortfall_probability.idxmax(), "scenario"]),
        "highest_shortfall_probability": float(scenarios.shortfall_probability.max()),
        "scope_note": "Synthetic educational experiment; euro values scale with seeded simulated balances and are not bank observations or forecasts."}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--accounts", type=int, default=10000)
    parser.add_argument("--months", type=int, default=36)
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.accounts, args.months, args.simulations, args.seed), indent=2))


if __name__ == "__main__":
    main()
