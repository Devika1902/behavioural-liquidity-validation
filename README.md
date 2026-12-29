# Behavioural Liquidity Model Validation & Reverse Stress Testing

## Business problem statement

Banks use customer deposits to fund lending and need enough cash or readily available liquidity to meet withdrawals. A behavioural liquidity model estimates how likely customers are to withdraw, how much they may take, and how those amounts change when rates, the economy, or confidence change.

The risk is that a model trained on calm historical behaviour can look reasonable on average and still miss a sudden shift. If the bank plans its liquidity buffer using that understated estimate, it can be short of cash when many customers act at once.

This project creates a reproducible **synthetic** bank portfolio to demonstrate how an independent validation team can challenge a withdrawal model. It injects a behavioural shift into the later period, tests the model on that period, and asks how severe a combined stress must become before an illustrative liquidity buffer is exhausted. No bank or customer data is used.

## Translating the business problem into a technical implementation

In plain terms, the code does the following:

1. It invents 10,000 customer accounts and gives each a segment, balance, tenure, and rate sensitivity.
2. It simulates 36 monthly observations for every account. The last part of the history has higher withdrawal activity, representing a change in customer behaviour that the model has not seen during training.
3. It trains a logistic regression on the first 24 months and tests it on later months. It predicts withdrawal probability and translates that probability into estimated cash outflow using the training period's average withdrawal severity.
4. It compares those predictions with simulated withdrawals in the final 12 months. A historical-average model provides a simple reference.
5. It runs eight scenario analyses with 10,000 Monte Carlo draws each, producing possible outflows and the share that exceeds the illustrative buffer.
6. It fits an account-clustered econometric logit with segment interactions, confidence intervals, tests of a generated regime shift, marginal effects, and VIF diagnostics.
7. It records findings and recommended fixes, maps selected supervisory expectations to project evidence, and creates a structured validation report with a clear model-use recommendation.

### System architecture

```mermaid
flowchart TD
    A[Seed and simulation settings] --> B[Account and monthly behaviour generator]
    B --> C[Account-month synthetic panel]
    C --> D[Reproducible CSV evidence files]
    C --> E[Train and test withdrawal models]
    E --> F[Out-of-time backtest and segment findings]
    C --> G[Account-clustered econometric logit]
    G --> H[Odds ratios, confidence intervals, marginal effects and VIF]
    C --> I[Eight stress scenarios]
    I --> J[Monte Carlo outflow distributions]
    J --> K[Buffer shortfall probabilities]
    I --> L[Reverse stress threshold]
    F --> M[Findings and remediation register]
    H --> M
    K --> N[Regulatory traceability matrix]
    L --> N
    M --> O[Structured PDF validation report]
    N --> O
    O --> P[Optional Streamlit dashboard]
```

### Architecture explanation

- **Simulation layer:** `generate_panel` makes the data, with a fixed seed so the same settings reproduce the same results. Balances are scaled to an illustrative €5 billion starting portfolio.
- **Model layer:** a scikit-learn pipeline encodes six customer segments and scales numeric inputs. Logistic regression predicts withdrawal events. The conditional average withdrawal fraction turns event probabilities into estimated cash outflow.
- **Econometrics layer:** Statsmodels estimates associations in the repeated account-month panel. Covariance is clustered by account. The module exports odds ratios, 95% confidence intervals, nominal p-values, segment-specific probability changes for a one percentage point rate-gap increase, a joint Wald test for post-regime terms, and VIF checks for base numeric predictors.
- **Validation layer:** performance is measured out of time and by customer segment. AUC measures ranking, Brier score measures probability error, and outflow bias and MAE compare predicted euros with simulated euros.
- **Stress layer:** eight named scenarios each produce 10,000 draws, with mean, 95th and 99th percentile outflow, and the share of draws over the buffer. A separate one-factor search estimates a simple reverse-stress boundary.
- **Reporting layer:** the findings register records severity, evidence, business impact, recommendation and closure evidence. The regulatory matrix records selected expectations, evidence, coverage and gaps. The PDF combines these into an executive-facing validation decision.

## Quantified results

These are **measured outputs from this repository's seeded synthetic run**, not observed bank results. Settings: 10,000 accounts, 36 months, six segments, seed `20261229`, and 10,000 draws for each of eight scenarios.

| Result | Observed value | What it means in everyday terms |
|---|---:|---|
| Simulated account-month records | 360,000 | 10,000 made-up accounts observed monthly for three years |
| Held-out test period | 12 months | The final year was held out to imitate checking on later behaviour |
| Actual simulated test outflow | €498.9m | Total withdrawals generated in that held-out year |
| Historical-average estimate | €229.8m | What the simple model based on the earlier period expected |
| Historical-average underestimate | **53.9%** | It estimated about €269.1m less than the simulated amount that occurred |
| Logistic challenger estimate | €227.3m | The more detailed model also missed the changed behaviour |
| Challenger underestimate | **54.4%** | More modelling machinery alone did not remove the regime-shift problem |
| Challenger ROC-AUC | 0.627 | It ranked withdrawal events above non-events better than chance, but only moderately |
| Combined-stress shortfall probability | **26.0%** | About 2,602 of 10,000 combined-stress draws exceeded the illustrative €700m buffer |
| Econometric account clusters | 10,000 | Standard errors allow monthly records from one account to be related |
| Joint post-regime test | p = 1.08e-19 | The fitted post-shift terms jointly differ in this seeded synthetic run |
| Rate-sensitive marginal effect | +0.20 percentage points | A 1 percentage point larger rate gap is associated with a 0.20 point change in predicted withdrawal probability; 95% CI -0.60 to +0.99 pp, p = 0.625 |
| Reverse stress threshold | **4.80x** | The simplified formula needs roughly a 4.8x multiplier on the 2% baseline for expected outflow to pass the illustrative buffer |

The main finding is that the behavioural shift matters more than the choice between these two models: both estimates are around 54% below the held-out outflow. A model can rank risk somewhat (AUC 0.627) while still being badly calibrated to the cash the shifted portfolio needs. The clustered marginal-effect estimates do not show a statistically significant rate-gap effect for the rate-sensitive segment in this seeded run. The subgroup p-values are nominal, exploratory comparisons without a multiple-testing adjustment. These associations do not establish causal effects.

## Deliverables

- `independent_liquidity_validation_report.pdf` - executive summary, scope, methodology, quantitative and qualitative validation, findings by severity, business impact, remediation, regulatory traceability and final use recommendation.
- `artifacts/econometric_coefficients.csv` - coefficients, odds ratios, account-clustered standard errors, 95% intervals and p-values.
- `artifacts/econometric_marginal_effects.csv` - segment-specific average marginal effects and intervals.
- `artifacts/econometric_summary.json` and `artifacts/econometric_vif.csv` - joint break test, fit scope, and VIF diagnostics.
- `artifacts/regulatory_traceability.csv` - selected Basel, CRR, EBA, ILAAP and project-policy mappings, with evidence and gaps.
- `artifacts/model_findings_register.csv` - severity, status, observation, evidence, business impact, recommendation and closure evidence.
- Core reproducible evidence: account panel, backtest, scenarios, Monte Carlo draws, metrics and reverse stress JSON.
- `app.py` - optional Streamlit dashboard, including marginal effects when econometric artifacts are present.

The regulatory matrix is a learning aid, not a legal opinion or a complete compliance mapping. The €700m value is only an illustrative buffer. No LCR is calculated. Selected primary references: [Basel Framework liquidity risk management](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/lqy/10), [CRR Article 412](https://eur-lex.europa.eu/eli/reg/2013/575/oj/eng), [Commission Delegated Regulation (EU) 2015/61](https://eur-lex.europa.eu/eli/reg_del/2015/61/oj/eng), [EBA Guidelines on institutions' stress testing EBA/GL/2018/04](https://www.eba.europa.eu/activities/single-rulebook/regulatory-activities/supervisory-review-and-evaluation-process-srep-and-pillar-2/guidelines-stress-testing), and the [ECB ILAAP Guide](https://www.bankingsupervision.europa.eu/ecb/pub/pdf/ssm.ilaap_guide_201811.en.pdf). References were checked on 29 December 2026.

## Run it

Python 3.11 or later is recommended for the optional econometrics and report steps. From the project folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[econometrics,report]"
$env:PYTHONPATH = "src"
python -m liquidity_validation.pipeline --output artifacts --accounts 10000 --months 36 --simulations 10000
python -m liquidity_validation.econometrics --data artifacts/account_month.csv --output artifacts --months 36
python -m liquidity_validation.reporting --artifacts artifacts --output independent_liquidity_validation_report.pdf
```

To open the optional dashboard, add its dependencies and start Streamlit:

```powershell
python -m pip install -e ".[econometrics,report,dashboard]"
streamlit run app.py
```

The pipeline accepts `--accounts`, `--months`, `--simulations`, `--seed`, and `--output`. The econometric command accepts `--data`, `--output`, and `--months`. The report command accepts `--artifacts` and `--output`.

## Important limitations

- All customers, balances, behaviour, scenarios, and the €700m buffer are synthetic assumptions. Euro amounts are for an educational example only.
- The generator introduces one known shift. It does not represent every way customer behaviour or a bank's funding structure can change.
- The rate-gap and macro variables are generated. The regime indicator uses the generator's known month 29 break. Statistical significance in this data is evidence that the experiment behaves as designed, not an empirical discovery about a bank.
- Marginal effects are associations from this synthetic model; subgroup p-values are nominal and no multiple-comparison adjustment is applied.
- VIF is reported for four base numeric predictors, not all categorical interaction terms. The earlier binomial test is retained as a simple diagnostic and assumes independent rows; the account-clustered model is the appropriate repeated-record inference here.
- The Monte Carlo engine is a transparent scenario demonstration, not a fully calibrated dependency model. It does not capture all correlated customer action, complete inflows, asset usability, or management responses.
- The reverse stress result varies a common withdrawal multiplier using a simplified expected-outflow formula. It is not an LCR, a survival-period estimate or a forecast.
- No peer has independently reviewed or signed off this individual project. The findings register is not a record of actual collaborative review.
- These results are not a forecast, investment view, regulatory conclusion, or evidence about UniCredit or any other institution.
