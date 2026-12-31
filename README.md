# BD-08 · Choosing Spark settings for a new SQL query

**D V Sudeep** · CH.SC.U4AIE24017  |  **M Gopi Venkata Sai** · CH.SC.U4AIE24043

Can we choose useful settings before a query has ever run? We read Spark’s physical plan, predict runtime and CPU energy for feasible configurations, then improve the choice using at most ten measured attempts. We calculate cost from the requested resources and elapsed time.

**Main finding.** Across four unseen queries, the selected configurations reduced modeled cost by **43.7%** and CPU package energy by **4.7%** on average. Runtime was **0.5% higher**. These are averages of the four percentage changes against Spark defaults. They describe one selected run per query. The search itself used additional resources.

### Review in two minutes

1. Open [the results and worked example](results/README.md). Compare the default, the first prediction and the selected trial for TPC-DS Q62.
2. Open [the model](experiment/tuner/model.py#L76-L90) and [the next-trial rule](experiment/tuner/optimizer.py#L108). The first uses other queries to make a prediction. The second uses feedback from this search.
3. From the repository root, run the following with Python 3.11 or newer. It reads saved data and needs no Spark installation, network access or special permissions.

```bash
python3 results/check.py
```

The check recomputes 204 trial records and 24 session summaries, checks the model file and verifies the Q62 energy reading. [Reproduction instructions](experiment/README.md) cover the full experiment.

### Where each objective is implemented

| Objective | Code | Evidence |
|---|---|---|
| Reproduce the published baseline | [Historical replay](experiment/baselines/fgcs/run.sh) and [local adaptation](experiment/baselines/fgcs/bridge.py) | [All 20 historical groups matched](results/data/baseline.json) |
| Collect plans, settings and measurements | [Plan extraction](experiment/tuner/plan.py#L44) and [Spark submission](experiment/tuner/runner.py#L54) | [22 plans](results/data/plans.csv) and [trial dataset](results/data/trials.csv), joined by `graph_id` |
| Learn from previous queries | [GraphSAGE network](experiment/tuner/model.py#L76-L90) and [ranking](experiment/tuner/model.py#L229) | [Validation errors](results/model/metrics.json) and [weights](results/model/model.pt) |
| Search under resource and budget limits | [Optimizer](experiment/tuner/optimizer.py#L56) and [reservation checks](experiment/tuner/ledger.py#L112) | [Regret, hypervolume and violations by trial](results/data/curves.csv) |
| Evaluate on unseen queries | [Evaluation loop](experiment/tuner/online.py#L176) and [scoring](experiment/tuner/metrics.py#L110) | [First choices](results/data/first-choices.csv) and [all six methods](results/data/comparisons.csv) |

**Scope.** One laptop, one seed, four held-out queries. The results describe these workloads. We cannot establish a global optimum or guarantee the same gains on other hardware.

**Reference.** Garralda-Barrio, Eiras-Franco and Bolón-Canedo, [A Hybrid Metaheuristics–Bayesian Optimization Framework with Safe Transfer Learning for Continuous Spark Tuning](https://doi.org/10.1016/j.future.2025.108325), FGCS 178 (2026), 108325. The [upstream software](https://github.com/mgarralda/spark-self-tuning-framework) is pinned in the setup script.
