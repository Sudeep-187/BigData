# BD-08 · Choosing Spark settings for a new SQL query

**D V Sudeep** · CH.SC.U4AIE24017  |  **M Gopi Venkata Sai** · CH.SC.U4AIE24043

Can we choose useful settings before a query has ever run? We read Spark’s physical plan, predict runtime and CPU energy for feasible configurations, then improve the choice using at most ten measured attempts. We calculate cost from the requested resources and elapsed time.

**Most of the modeled savings came from requesting fewer executor cores.** The graph-guided search chose one core for three queries and four for TPC-H Q18. Relative to four-core Spark defaults, the four selected runs averaged **43.7% lower modeled cost**, **4.7% lower CPU package energy** and **0.5% longer elapsed time**. These are results from the original Ubuntu study. They exclude the resources spent searching.

### Would one core be enough?

For a cost-only objective, one core was a strong baseline. For Q18 it took **44.0% longer** than the default on average. The graph-guided search kept all four cores on that query and its selected run finished **7.4% sooner** than the default.

| Original Ubuntu comparison | Elapsed time | Modeled cost | CPU energy | Mean query action (s) |
|---|---:|---:|---:|---:|
| Spark defaults | 0.00% | 0.00% | 0.00% | 5.301 |
| Fixed one core, post hoc | +15.69% | −50.42% | −0.43% | 7.268 |
| Random search | +1.40% | −41.37% | −6.63% | 5.380 |
| Runtime-only Bayesian optimization (BO) | +2.79% | −45.20% | −4.17% | 5.721 |
| FGCS adaptation | +0.49% | −32.43% | −4.35% | 5.329 |
| Three-objective BO without graph initialization | +0.67% | −43.07% | −5.27% | 5.502 |
| GraphSAGE + three-objective BO | +0.50% | −43.70% | −4.74% | 5.487 |

Each query contributes equally. Percentages compare each query with its own default. The last column measures `collect()` only. The five searches each selected one of ten trials per query with the same scoring rule. The fixed baseline averages **all 15** matching observations across methods within each query, then averages the four queries. It uses one executor, one core, 1 GiB, 64 shuffle partitions and adaptive query execution (AQE) on. Some observations also appear in the search rows. This retrospective comparison shares data and gives each default only one run.

![Changes in runtime, cost and package energy for each held-out query](results/figures/query-outcomes.png)

### When is the prediction made?

Only the first recommendation uses **zero runs of the new query**. The model learned from other templates. The first execution counts towards the ten-trial budget. Subsequent choices can use measured outcomes. The first choices alone averaged 10.47% longer elapsed time, 40.25% lower cost and 2.22% lower energy.

![Offline model fitting, pre-execution ranking and the feedback loop for selecting a measured configuration](results/figures/workflow.png)

The graph-guided search had a small mean regret advantage over BO without graph initialization (0.000802 versus 0.001041). BO without graph initialization covered slightly more of the objective space. Four test templates and one search seed give limited evidence of a general advantage.

### How accurate was the model?

Mean absolute error on the original study, using identical observations for both models. The GraphSAGE checkpoint and Ridge regression both used 299 training runs. Ridge uses operator counts and the same configuration and input metadata.

| Evaluation set | Runs | GraphSAGE time (s) | Ridge time (s) | GraphSAGE energy (J) | Ridge energy (J) |
|---|---:|---:|---:|---:|---:|
| Validation, three templates | 15 | 0.606 | 1.726 | 19.17 | 54.25 |
| Held-out test, four templates | 204 | 2.432 | 3.346 | 75.73 | 89.15 |
| First graph choices only | 4 | 3.007 | 4.489 | 82.57 | 98.98 |

The test errors are much larger than the validation errors. GraphSAGE's lower pooled error is driven by Q18, where Ridge missed elapsed time by 10.26 seconds on average. Ridge was more accurate on each of the other three templates. [Per-query errors and model refits](results/README.md) show how sensitive the comparison is to the choice of test query.

In a separate [five-fold check](results/data/refit-errors.csv), we held out three of the 15 training templates at a time. Across three training seeds, GraphSAGE's template-averaged errors ranged from **1.39 to 1.46 s** and **42.57 to 43.32 J**. Ridge averaged **3.08 s** and **91.89 J**. We repeated model fitting only. The original online search used one seed.

### What happened when we ran the selected settings again?

On a separate WSL 2 worker, we ran each setting five times per query, with randomized order. We kept the original choices fixed. Across four query means, the selected settings used **44.52% less modeled cost** and **0.60% less elapsed time** than defaults. One core throughout reduced cost by **53.10%** and increased elapsed time by **9.44%**. WSL exposed no CPU package counter, so the original energy finding has no independent replication here.

All 90 applications passed allocation and output checks against DuckDB. Three additional TPC-H training queries completed at scale factor 16 on 4.89 GB of Parquet data. See the [timing, matched-AQE and larger-input comparisons](results/README.md) and [repeat measurements](results/data/replication.csv).

### Review in two minutes

1. Open [the results and worked example](results/README.md). Compare the default, the first prediction and the selected trial for TPC-DS Q62.
2. Open [the model](experiment/tuner/model.py) and [the next-trial rule](experiment/tuner/optimizer.py#L108). The first uses other queries to make a prediction. The second uses feedback from this search.
3. From the repository root, run the following with Python 3.11 or newer. It reads saved data and needs no Spark installation, network access or special permissions.

```bash
python3 results/check.py
python3 results/review.py
python3 results/replication.py
```

The first check recomputes 204 test trials and 24 session summaries. The second reproduces the fixed baseline, break-even counts and score sensitivity. The third checks the separate WSL repeats. See [reproduction instructions](experiment/README.md) and [questions for discussion](results/discussion.md).

### Explore saved trials or recommend settings for new SQL

The included dashboard reads the published CSVs without Spark, a local database or energy counters. From the repository root, use a Python 3.11 environment.

```bash
python -m pip install streamlit==1.46.1 pandas==2.2.3 plotly==6.1.2
python -m streamlit run experiment/dashboard/sample.py --server.address 127.0.0.1
```

![Saved results for TPC-DS Q62 in the Streamlit dashboard](results/figures/dashboard.png)

With the [Ubuntu environment and benchmark data](experiment/README.md) prepared, run `./bd08 recommend examples/revenue.sql` inside `experiment/`. The command builds the physical plan and prints copyable `spark-submit` options. It does not collect the query output.

Sample output from [the revenue query](experiment/examples/revenue.sql) on our WSL worker, with the local file path and common launcher flags omitted for brevity.

```text
Prediction only. The query was not executed.
  runtime_s = 11.79618
  cost_usd = 0.0005570418
  energy_j = 406.8376
```

The model recommended one executor with three cores, 1 GiB of heap, 32 shuffle partitions and AQE on. The energy value is a forecast from the model trained on Ubuntu.

### Where each objective is implemented

| Objective | Code | Evidence |
|---|---|---|
| Reproduce the published baseline | [Historical replay](experiment/baselines/fgcs/run.sh) and [local adaptation](experiment/baselines/fgcs/bridge.py) | [All 20 historical groups matched](results/data/baseline.json) |
| Collect plans, settings and measurements | [Plan extraction](experiment/tuner/plan.py#L47) and [Spark submission](experiment/tuner/runner.py#L54) | [22 plans](results/data/plans.csv) and [trial dataset](results/data/trials.csv), joined by `graph_id` |
| Learn from previous queries | [GraphSAGE network](experiment/tuner/model.py#L76-L90) and [ranking](experiment/tuner/model.py#L229) | [Validation errors](results/model/metrics.json) and [weights](results/model/model.pt) |
| Search under resource and budget limits | [Optimizer](experiment/tuner/optimizer.py#L56) and [reservation checks](experiment/tuner/ledger.py#L112) | [Regret, hypervolume and violations by trial](results/data/curves.csv) |
| Evaluate on unseen queries | [Evaluation loop](experiment/tuner/online.py#L176) and [scoring](experiment/tuner/metrics.py#L110) | [First choices](results/data/first-choices.csv) and [all six methods](results/data/comparisons.csv) |

**Scope.** The original search used one laptop, one seed and four held-out queries. The [follow-up analyses](results/README.md) cover model refits and repeated deployments of the original choices. The tariff is illustrative and energy covers only the CPU package.

**Reference.** Garralda-Barrio, Eiras-Franco and Bolón-Canedo, [A Hybrid Metaheuristics–Bayesian Optimization Framework with Safe Transfer Learning for Continuous Spark Tuning](https://doi.org/10.1016/j.future.2025.108325), FGCS 178 (2026), 108325. The [upstream software](https://github.com/mgarralda/spark-self-tuning-framework) is pinned in the setup script.

**License.** The [MIT License](LICENSE) covers our original code. Third-party materials retain their own terms, including the [FGCS framework](experiment/baselines/fgcs/LICENSE) and [HiBench](experiment/benchmarks/HiBench-LICENSE.txt).
