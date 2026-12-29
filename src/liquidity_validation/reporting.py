"""Build the structured independent validation PDF from generated evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

BLUE = colors.HexColor("#102A43")
TEAL = colors.HexColor("#087E8B")
PALE = colors.HexColor("#E8F3F4")
AMBER = colors.HexColor("#FFF1D6")


def build_report(artifacts: Path, destination: Path) -> None:
    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    econ = json.loads((artifacts / "econometric_summary.json").read_text(encoding="utf-8"))
    reverse = json.loads((artifacts / "reverse_stress.json").read_text(encoding="utf-8"))
    findings = pd.read_csv(artifacts / "model_findings_register.csv")
    coefficients = pd.read_csv(artifacts / "econometric_coefficients.csv")
    marginal = pd.read_csv(artifacts / "econometric_marginal_effects.csv")
    regulatory = pd.read_csv(artifacts / "regulatory_traceability.csv")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=23, leading=27, textColor=BLUE, alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle(name="Deck", parent=styles["Normal"], fontSize=10.5, leading=15, textColor=colors.HexColor("#486581"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontSize=15, leading=19, textColor=BLUE, spaceBefore=8, spaceAfter=7))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=10.5, leading=13, textColor=TEAL, spaceBefore=7, spaceAfter=4))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=8.7, leading=12.2, spaceAfter=5))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=7.1, leading=9.2, spaceAfter=2))
    styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontSize=7, leading=8.6))
    styles.add(ParagraphStyle(name="CellHead", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.2, leading=8.5, textColor=colors.white))
    P = lambda text, style="Bodyx": Paragraph(str(text), styles[style])
    def table(rows, widths, header=True, font=7.0):
        data = [[P(v, "CellHead" if header and i == 0 else "Cell") for v in row] for i, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        commands = [("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#CBD5E1")), ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5), ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]
        if header: commands += [("BACKGROUND", (0,0), (-1,0), BLUE), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F4F7FA")])]
        t.setStyle(TableStyle(commands))
        return t
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D9E2EC")); canvas.line(18*mm, 15*mm, 192*mm, 15*mm)
        canvas.setFont("Helvetica", 7); canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(18*mm, 10.5*mm, "SYNTHETIC EDUCATIONAL VALIDATION - NOT FOR REGULATORY OR TREASURY USE")
        canvas.drawRightString(192*mm, 10.5*mm, f"{doc.page}")
        canvas.restoreState()

    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=21*mm, title="Independent Behavioural Liquidity Model Validation Report", author="Synthetic project validation")
    story = [Spacer(1, 5*mm), P("INDEPENDENT MODEL VALIDATION", "Deck"), Spacer(1, 3*mm), P("Behavioural Liquidity Model<br/>Validation &amp; Reverse Stress Testing", "CoverTitle"), P("Structured validation report | Seeded synthetic portfolio | 29 December 2026", "Deck"), Spacer(1, 6*mm)]
    rec = Table([[P("FINAL MODEL-USE RECOMMENDATION", "CellHead")], [P("<b>Not approved for production liquidity decisions, regulatory reporting, LCR calculation, ILAAP sign-off, or treasury limit setting.</b> Use is restricted to educational demonstration and method development. The results are generated from synthetic assumptions and are not evidence about a real institution.", "Bodyx")]], colWidths=[174*mm])
    rec.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),BLUE),("BACKGROUND",(0,1),(-1,1),AMBER),("BOX",(0,0),(-1,-1),.6,colors.HexColor("#D99A22")),("PADDING",(0,0),(-1,-1),8)]))
    story += [rec, Spacer(1, 4*mm), P("1. Executive summary", "H1x"), P(f"The validation deliberately tests whether a model trained on calm simulated history remains reliable after an injected behavioural change. In the 12-month holdout, simulated withdrawals totalled <b>€{metrics['actual_test_outflow_eur']/1e6:,.1f}m</b>. The historical-average estimate was €{metrics['historical_average_outflow_eur']/1e6:,.1f}m, an underestimate of <b>{metrics['historical_average_underestimate_pct']:.1f}%</b>. The logistic challenger estimated €{metrics['challenger_outflow_eur']/1e6:,.1f}m and still underestimated by <b>{metrics['challenger_underestimate_pct']:.1f}%</b>."), P(f"The combined synthetic stress exceeded the illustrative €700m buffer in <b>{metrics['highest_shortfall_probability']:.1%}</b> of 10,000 draws. Account-clustered inference found a joint post-regime shift across segment terms (Wald statistic {econ['joint_regime_break_wald_statistic']:.2f}, {econ['joint_regime_break_df']} df, p={econ['joint_regime_break_pvalue']:.2g}). These are controlled demonstration results; the change date and mechanism were put into the data generator."), P("The evidence supports a clear research conclusion: a moderate discrimination score does not establish cash-flow calibration, and the challenger did not correct the injected regime shift. Model limitations and missing regulatory inputs are material.")]

    story += [PageBreak(), P("2. Validation scope and methodology", "H1x"), P("Objective", "H2x"), P("Assess whether synthetic deposit withdrawal probability and amount estimates remain reliable across time and customer segments; examine the association of rate gaps and macro stress with withdrawal behaviour; and identify where a simplified stress engine can breach its assumed buffer."), P("Scope and data", "H2x"), table([["Item", "Scope"], ["Population", f"{metrics['accounts']:,} generated accounts, six segments, {metrics['observations']:,} account-month records"], ["Period", f"{metrics['months']} months; model backtest uses {metrics['training_months']} training months and {metrics['test_months']} later months"], ["Validation components", "Out-of-time event and amount backtest; segment results; eight scenario distributions; reverse stress boundary; clustered logistic inference"], ["Excluded", "Real customer evidence, regulatory LCR, full HQLA, inflows, intraday funding, entity/currency perimeter, independent reviewer sign-off"]], [42*mm,132*mm]), P("Methodology assessment", "H2x"), P("The reference is the training-period event rate multiplied by a fixed 30% severity assumption. The challenger uses logistic regression for event probability, segment, rate gap, macro stress and tenure; expected outflow is event probability times estimated training-period conditional withdrawal severity times balance. The holdout begins before the generator's regime change at month 29, so it includes calm months and the later shift. Monte Carlo scenarios are stylized segment-level event and severity draws, not a fully calibrated dependency model."), P("Econometric specification", "H2x"), P("Statsmodels logistic regression includes segment interactions with rate gap, macro stress and the generated post-regime indicator. Sandwich standard errors are clustered by account (10,000 account clusters) to reflect repeated monthly observations. Odds ratios and 95% confidence intervals are exported. Marginal effects are average changes in predicted withdrawal probability when rate gap increases by one percentage point. VIF checks cover the four continuous base predictors only; they do not certify every interaction term.")]

    story += [PageBreak(), P("3. Quantitative validation and interpretation", "H1x"), table([["Measure", "Result", "Interpretation"], ["Historical outflow bias", f"{metrics['historical_average_underestimate_pct']:.1f}% under", f"€{(metrics['actual_test_outflow_eur']-metrics['historical_average_outflow_eur'])/1e6:,.1f}m less than simulated holdout outflow"], ["Challenger outflow bias", f"{metrics['challenger_underestimate_pct']:.1f}% under", "Challenger did not fix the shifted-period amount calibration"], ["ROC-AUC / Brier", f"{metrics['challenger_auc']:.3f} / {metrics['challenger_brier']:.4f}", "Moderate ranking; Brier is affected by the low event rate and does not establish amount accuracy"], ["Rate gap baseline OR", f"{econ['rate_gap_baseline_odds_ratio_per_pp']:.3f}; 95% CI {econ['rate_gap_baseline_or_ci95'][0]:.3f}-{econ['rate_gap_baseline_or_ci95'][1]:.3f}; p={econ['rate_gap_baseline_pvalue']:.3f}", "Reference-segment association is not statistically distinguishable from no effect at 5%"], ["Joint regime test", f"Wald {econ['joint_regime_break_wald_statistic']:.2f}; p={econ['joint_regime_break_pvalue']:.2g}", "At least one post-regime coefficient differs jointly; this is expected because the generator injected the shift"], ["Maximum base VIF", f"{econ['max_vif']:.2f}", "No high linear collinearity in the four checked continuous predictors; interactions are outside this VIF summary"]], [37*mm,54*mm,83*mm]), Spacer(1,3*mm), P("Segment marginal effects: a one percentage point increase in the rate gap", "H2x")]
    mrows = [["Segment", "Mean probability change", "95% CI", "p-value"]]
    for row in marginal.itertuples(): mrows.append([row.segment.replace("_", " "), f"{row.average_probability_change_pp:+.2f} pp", f"{row.ci95_low_pp:+.2f} to {row.ci95_high_pp:+.2f} pp", f"{row.p_value:.3f}"])
    story += [table(mrows, [43*mm,43*mm,53*mm,35*mm]), Spacer(1,2*mm), P("None of the six segment-specific rate-gap marginal effects is statistically significant at the 5% level in this account-clustered run. The point estimates vary by group, but the intervals include zero. Six subgroup comparisons are exploratory and no multiplicity adjustment is applied. These associations do not establish causal effects. A detailed coefficient table is retained in the evidence files.")]

    story += [PageBreak(), P("4. Findings, business impact and remediation", "H1x")]
    frows = [["ID / severity", "Finding and impact", "Recommended action"]]
    for row in findings.itertuples():
        frows.append([f"{row.finding_id}<br/><b>{row.severity}</b>", f"{row.observation}<br/><font color='#486581'>Impact: {row.business_impact}</font>", row.recommendation])
    story += [table(frows, [25*mm,81*mm,68*mm]), Spacer(1,3*mm), P("Reverse stress result", "H2x"), P(f"The simplified reverse-stress calculation returns a {reverse['withdrawal_multiplier_to_breach_expected_buffer']:.2f}x multiplier on a 2% baseline withdrawal rate under the combined scenario before expected outflow crosses the assumed buffer. The threshold is a one-factor boundary and is not a forecast, survival horizon, LCR or measure of regulatory compliance."), P("Qualitative assessment", "H2x"), P("Conceptual design is understandable and reproducible, but assumptions are stylized. Generated data cannot establish representativeness. The model omits full funding flows, HQLA eligibility, concentration dependencies, intraday needs and management actions. The project has no independent peer reviewer, production controls, or institutional model owner. These gaps are reflected in the findings register rather than treated as satisfied controls.")]

    story += [PageBreak(), P("5. Regulatory traceability and final recommendation", "H1x"), P("The matrix is a learning aid that links selected supervisory expectations to what this prototype evidences. It is not a legal opinion, a complete regulatory mapping, or an assessment of an institution. The €700m value is only an illustrative scenario buffer. No LCR is calculated.")]
    rrows = [["Reference", "Project evidence", "Coverage / gap"]]
    for row in regulatory.itertuples():
        rrows.append([f"{row.framework}<br/>{row.reference}", row.project_test_or_control, f"{row.coverage}<br/>{row.limit_and_gap}"])
    story += [table(rrows, [48*mm,52*mm,74*mm]), Spacer(1,4*mm), P("Final recommendation", "H2x"), P("<b>Restrict this implementation to research and educational demonstration.</b> Do not use it to set liquidity limits, make treasury actions, calculate LCR, support ILAAP sign-off, or evidence regulatory compliance. Before any real use, replace the generated data with governed representative observations, implement complete cash-flow and HQLA methodology where applicable, validate dependencies and management actions, predefine acceptance thresholds, and obtain independent validation and approval."), P("Selected primary references", "H2x"), P("• <link href='https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/lqy/10' color='#087E8B'>Basel Framework - Liquidity risk management, Principle 10 (stress testing)</link><br/>• <link href='https://eur-lex.europa.eu/eli/reg/2013/575/oj/eng' color='#087E8B'>Regulation (EU) No 575/2013, Article 412</link> and <link href='https://eur-lex.europa.eu/eli/reg_del/2015/61/oj/eng' color='#087E8B'>Commission Delegated Regulation (EU) 2015/61</link><br/>• <link href='https://www.eba.europa.eu/activities/single-rulebook/regulatory-activities/supervisory-review-and-evaluation-process-srep-and-pillar-2/guidelines-stress-testing' color='#087E8B'>EBA Guidelines on institutions' stress testing, EBA/GL/2018/04</link><br/>• <link href='https://www.bankingsupervision.europa.eu/ecb/pub/pdf/ssm.ilaap_guide_201811.en.pdf' color='#087E8B'>ECB Guide to the ILAAP (2018), principles-based supervisory guide</link><br/><br/>Regulatory references were checked on 29 December 2026. Applicable requirements depend on current consolidated law, jurisdiction and supervisory context.", "Smallx")]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("independent_liquidity_validation_report.pdf"))
    args = parser.parse_args()
    build_report(args.artifacts, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
