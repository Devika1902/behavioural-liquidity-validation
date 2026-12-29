# Behavioural Liquidity Model Validation & Reverse Stress Testing

## Business problem statement

Banks use customer deposits to fund lending and need enough cash or readily available liquidity to meet withdrawals. A behavioural liquidity model estimates how likely customers are to withdraw, how much they may take, and how those amounts change when rates, the economy, or confidence change.

The risk is that a model trained on calm historical behaviour can look reasonable on average and still miss a sudden shift. If the bank plans its liquidity buffer using that understated estimate, it can be short of cash when many customers act at once.

This project creates a reproducible **synthetic** bank portfolio to demonstrate how an independent validation team can challenge a withdrawal model. It injects a behavioural shift into the later period, tests the model on that period, and asks how severe a combined stress must become before an illustrative liquidity buffer is exhausted. No bank or customer data is used.

## Translating the business problem into a technical implementation

In plain terms, the code does the following:

1. It invents 10,000 customer accounts and gives each a segment, balance, tenure, and rate sensitivity.
2. It simulates 36 monthly observations for every account. The last part of the history has higher withdrawal activity, representing a change in customer behaviour that the model has not seen during training.
3. It trains a simple logistic regression on the first 24 months. For each later account-month, it estimates the chance of a withdrawal. The estimated chance is multiplied by the average withdrawal size among training-period withdrawal events to estimate cash outflow.
4. It compares those predictions with the simulated withdrawals in the final 12 months. A historical-average model provides a simple reference point.
5. It groups the backtest by customer segment and tests eight scenarios. For each scenario, it runs 10,000 Monte Carlo draws, varying withdrawal events and severity to produce a range of possible outflows.
6. It searches for the withdrawal multiplier at which expected outflow crosses the illustrative €700 million liquidity buffer. This is a one-factor reverse stress boundary, not a forecast of when a real bank would fail.

### System architecture

```mermaid
flowchart TD
    A[Seed and simulation settings] --> B[Account and monthly behaviour generator]
    B --> C[Account-month synthetic panel]
    C --> D[Reproducible CSV evidence files]
    C --> E[Train on first 24 months]
    E --> F[Logistic withdrawal probability]
    F --> G[Out-of-time backtest: final 12 months]
    C --> H[Historical average reference]
    G --> I[Metrics and segment findings]
    H --> I
    C --> J[Eight stress scenarios]
    J --> K[Monte Carlo outflow distributions]
    K --> L[Buffer shortfall probabilities]
    J --> M[Reverse stress threshold]
    I --> N[CSV and JSON evidence]
    L --> N
    M --> N
    N --> O[Optional Streamlit and Plotly dashboard]
```

### Architecture explanation

- **Simulation layer:** `generate_panel` makes the data, with a fixed seed so the same settings reproduce the same results. Balances are scaled to an illustrative €5 billion starting portfolio.
- **Model layer:** a scikit-learn pipeline encodes the six customer segments and scales numeric inputs. Logistic regression predicts withdrawal events. The conditional average withdrawal fraction turns event probabilities into estimated cash outflow.
- **Validation layer:** the model is fit on months 0–23 and evaluated on months 24–35. AUC measures ranking, Brier score measures probability error, and outflow bias and MAE compare predicted euros with simulated euros. Segment results show whether an overall number hides differences between groups.
- **Stress layer:** eight named scenarios change the withdrawal intensity. Each scenario runs 10,000 draws. The output includes mean, 95th and 99th percentile outflow, and the share of draws over the buffer.
- **Evidence and dashboard layer:** CSV and JSON files make the calculations inspectable. DuckDB writes the Monte Carlo draw export; the optional dashboard reads the output files and presents the backtest and stress results.

## Quantified results, explained for a non-specialist

The following are **measured outputs from this repository's seeded synthetic run**, not observed bank results. Run settings: 10,000 accounts, 36 months, six segments, seed `20261229`, and 10,000 draws for each of eight scenarios.

| Result | Observed value | What it means in everyday terms |
|---|---:|---|
| Simulated account-month records | 360,000 | 10,000 made-up accounts observed monthly for three years |
| Held-out test period | 12 months | The final year was kept out of training to imitate checking on later behaviour |
| Actual simulated test outflow | €498.9m | Total withdrawals generated in that held-out year |
| Historical-average estimate | €229.8m | What the simple model based on the earlier period would have expected |
| Historical-average underestimate | **53.9%** | It estimated about €269.1m less than the simulated amount that occurred |
| Logistic challenger estimate | €227.3m | The more detailed model also missed the changed behaviour |
| Challenger underestimate | **54.4%** | Better modelling machinery alone did not remove the regime-shift problem |
| Challenger ROC-AUC | 0.627 | It ranked withdrawal events above non-events better than chance, but only moderately |
| Challenger Brier score | 0.0243 | Average squared probability error; lower is better, and the low value partly reflects that withdrawals are uncommon |
| Monte Carlo runs | 80,000 total | 10,000 possible outcomes for each of eight stress scenarios |
| Combined-stress shortfall probability | **26.0%** | In this simulation, about 2,602 of 10,000 combined-stress draws exceeded the €700m buffer |
| Reverse stress threshold | **4.80×** | Under the project's simplified formula, the assumed 2% baseline withdrawal rate needs roughly a 4.8× multiplier under combined conditions for expected outflow to pass the buffer |

The main validation finding is that the behavioural shift matters more than the choice between these two models: both estimates are around 54% below the held-out outflow. A model can have some ability to rank risk (AUC 0.627) while still being badly calibrated to the amount of cash the shifted portfolio needs. The appropriate conclusion is to challenge the model's stability and assumptions, not to present the challenger as a fix.

The reverse stress number is deliberately understandable: it finds the approximate common increase in withdrawal intensity that makes expected outflow cross the chosen buffer. It is not a regulatory liquidity metric, a survival-period estimate, or a claim about a real bank.

## Project structure

```text
.
├── app.py                              # Optional Streamlit dashboard
├── pyproject.toml                      # Core and optional dependencies
├── src/liquidity_validation/
│   └── pipeline.py                     # Data, model, backtest, scenarios, evidence
└── artifacts/                          # Generated when the pipeline runs; git-ignored
```

Generated evidence includes `metrics.json`, `reverse_stress.json`, `backtest_metrics.csv`, `monthly_backtest.csv`, `segment_backtest.csv`, `scenario_summary.csv`, `monte_carlo_draws.csv`, and `account_month.csv`.

## Run it

Python 3.10 or later is required. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
$env:PYTHONPATH = "src"
python -m liquidity_validation.pipeline --output artifacts --accounts 10000 --months 36 --simulations 10000
```

To open the optional dashboard, install its dependencies and start Streamlit:

```powershell
python -m pip install -e ".[dashboard]"
streamlit run app.py
```

The pipeline accepts `--accounts`, `--months`, `--simulations`, `--seed`, and `--output`. The generated account panel is written as CSV so it can be opened in standard tools; DuckDB is used to write the Monte Carlo draw evidence.

## Important limitations

- All customers, balances, behaviour, scenarios, and the €700 million buffer are synthetic assumptions. Euro amounts are for an educational example only.
- The generator introduces one known shift. It does not represent every way customer behaviour or a bank's funding structure can change.
- The challenger is intentionally small: it uses logistic regression and a training-period average withdrawal severity. It does not implement Kaplan–Meier or Cox survival models, a full time-series model, R replication, or a formal regulatory liquidity framework.
- The Monte Carlo engine is a transparent scenario demonstration, not a fully calibrated dependency model. Its random draws do not capture all forms of correlated customer action.
- The reverse stress result varies a common withdrawal multiplier using a simplified expected-outflow formula. It does not optimize across all combinations of rates, customer segments, funding inflows, and management actions.
- The p-value in `metrics.json` is a diagnostic under a simple binomial assumption. Monthly account events may be dependent, so it should not be read as a complete statistical inference.
- These results are not a forecast, investment view, regulatory conclusion, or evidence about UniCredit or any other institution.

## Suitable next extensions

Add retention curves and survival models, richer correlated run dynamics, sensitivity confidence intervals, explicit concentration and survival-horizon analysis, independently replicated R calculations, and a labelled set of expected validation findings. Any resume claim should continue to use actual rerun results and describe this as synthetic work.
