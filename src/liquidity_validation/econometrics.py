"""Account-clustered econometric analysis of the synthetic panel."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.stats import norm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def run_econometrics(panel: pd.DataFrame, output: Path, months: int) -> dict:
    frame = panel.copy()
    break_month = int(months * .8)
    frame["post_regime"] = (frame.month >= break_month).astype(int)
    formula = ("withdrawal_event ~ rate_gap_pct * C(segment) + macro_stress * C(segment) "
               "+ post_regime * C(segment) + tenure_months + rate_sensitivity")
    result = smf.logit(formula, data=frame).fit(
        disp=False, method="newton", maxiter=100,
        cov_type="cluster", cov_kwds={"groups": frame.account_id, "use_correction": True})
    if not result.mle_retvals.get("converged", False):
        raise RuntimeError(f"Account-clustered logit did not converge: {result.mle_retvals}")
    ci = result.conf_int()
    coefficient_rows = []
    for term, beta in result.params.items():
        low, high = ci.loc[term]
        coefficient_rows.append({"term": term, "coefficient_log_odds": beta,
            "odds_ratio": np.exp(beta), "or_ci95_low": np.exp(low), "or_ci95_high": np.exp(high),
            "cluster_robust_se": result.bse[term], "p_value": result.pvalues[term],
            "significant_5pct": bool(result.pvalues[term] < .05)})
    coeff = pd.DataFrame(coefficient_rows)
    coeff.to_csv(output / "econometric_coefficients.csv", index=False, float_format="%.10g")

    design_info = result.model.data.design_info
    cov = np.asarray(result.cov_params())
    marginal_rows = []
    for segment in sorted(frame.segment.unique()):
        subset = frame.loc[frame.segment == segment].copy()
        cf = subset.copy()
        cf["rate_gap_pct"] += 1.0
        x0 = np.asarray(build_design_matrices([design_info], subset, return_type="dataframe")[0])
        x1 = np.asarray(build_design_matrices([design_info], cf, return_type="dataframe")[0])
        beta = np.asarray(result.params)
        p0 = 1 / (1 + np.exp(-np.clip(x0 @ beta, -35, 35)))
        p1 = 1 / (1 + np.exp(-np.clip(x1 @ beta, -35, 35)))
        effect = float(np.mean(p1 - p0))
        grad = np.mean((p1 * (1 - p1))[:, None] * x1 - (p0 * (1 - p0))[:, None] * x0, axis=0)
        se = float(np.sqrt(max(0, grad @ cov @ grad)))
        marginal_rows.append({"segment": segment, "rate_gap_increase_pp": 1.0,
            "average_probability_change_pp": effect * 100,
            "ci95_low_pp": (effect - 1.96 * se) * 100, "ci95_high_pp": (effect + 1.96 * se) * 100,
            "p_value": float(2 * norm.sf(abs(effect / se))) if se else 0.0})
    marginal = pd.DataFrame(marginal_rows)
    marginal.to_csv(output / "econometric_marginal_effects.csv", index=False, float_format="%.10g")

    post_terms = [term for term in result.params.index if term == "post_regime" or term.startswith("post_regime:C(segment)")]
    restriction = np.zeros((len(post_terms), len(result.params)))
    for i, term in enumerate(post_terms):
        restriction[i, result.params.index.get_loc(term)] = 1
    break_test = result.wald_test(restriction, scalar=True)

    numeric = sm.add_constant(frame[["rate_gap_pct", "macro_stress", "tenure_months", "rate_sensitivity"]].drop_duplicates())
    vif_rows = [{"variable": numeric.columns[i], "vif": float(variance_inflation_factor(numeric.to_numpy(), i))}
                for i in range(1, numeric.shape[1])]
    vif = pd.DataFrame(vif_rows)
    vif.to_csv(output / "econometric_vif.csv", index=False, float_format="%.8f")

    target_term = "rate_gap_pct"
    summary = {"observations": len(frame), "accounts": int(frame.account_id.nunique()),
        "clusters": int(frame.account_id.nunique()), "formula": formula,
        "standard_errors": "sandwich cluster-robust by account; finite-sample correction enabled",
        "rate_gap_baseline_odds_ratio_per_pp": float(np.exp(result.params[target_term])),
        "rate_gap_baseline_or_ci95": [float(np.exp(ci.loc[target_term, 0])), float(np.exp(ci.loc[target_term, 1]))],
        "rate_gap_baseline_pvalue": float(result.pvalues[target_term]),
        "joint_regime_break_wald_statistic": float(break_test.statistic),
        "joint_regime_break_df": int(len(post_terms)),
        "joint_regime_break_pvalue": float(break_test.pvalue),
        "break_month_index_zero_based": break_month,
        "break_month_number_one_based": break_month + 1,
        "max_vif": float(vif.vif.max()),
        "interpretation_scope": "Associations in a seeded synthetic panel; the regime date is set by the generator and these estimates are not causal evidence."}
    (output / "econometric_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/account_month.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--months", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run_econometrics(pd.read_csv(args.data), args.output, args.months), indent=2))


if __name__ == "__main__":
    main()
