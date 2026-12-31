# Results · What changed when we tuned Spark?

[Project overview](../README.md) · [All 24 comparisons](data/comparisons.csv) · [Check the numbers](check.py)

### One query from start to finish

[TPC-DS Q62](example/query.sql) counts web orders in shipping-delay bands by warehouse, shipping mode and website. The same query ran with different resource settings. Each of the following rows is a measured execution.

| Q62 run | Seconds | Modeled USD | CPU package joules |
|---|---:|---:|---:|
| Spark defaults | 8.587 | 0.000501 | 294.47 |
| First graph-guided choice | 8.136 | 0.000226 | 284.90 |
| Balanced selection, trial 2 | 8.033 | 0.000201 | 281.44 |

The model **predicted** 7.128 s and 249.02 J for the first choice. The actual run took 8.136 s and 284.90 J. The second trial used one executor, one core, 1 GiB of heap, 16 shuffle partitions and adaptive execution. It offered the best balance among this method’s ten measured trials.

Find `eae50b07` in [trials.csv](data/trials.csv) to see the selected run. Its [34 raw readings](example/energy.json) give 281.440747 J. Including the driver, two cores and two GiB cost $0.09 per hour under the illustrative tariff. Multiplying by 8.033 seconds and dividing by 3,600 gives about $0.000201. The entire ten-trial search used **2,931.64 J** and **$0.002892**. Savings on one execution do not pay back that search immediately.

### Did it work on every query?

Changes below compare each balanced selection with that query’s default. Negative values mean less time, cost or energy. Each query has equal weight.

| Unseen query | Selected trial | Time | Cost | Energy |
|---|---:|---:|---:|---:|
| TPC-H Q9 | 8 | +16.47% | −50.08% | −10.41% |
| TPC-H Q18 | 4 | −7.36% | −7.36% | −5.18% |
| TPC-DS Q62 | 2 | −6.45% | −59.91% | −4.43% |
| HiBench Join | 7 | −0.67% | −57.43% | +1.06% |
| **Mean** | | **+0.50%** | **−43.70%** | **−4.74%** |

All four cost estimates fell. Q9 ran slower, and Join used slightly more energy. The first graph choices alone averaged **10.47% longer runtime, 40.25% lower cost and 2.22% lower energy**. Feedback mattered. Temperature, background work and caching may also affect differences.

### How do all six methods compare?

| Method | Mean final regret ↓ | Mean hypervolume ↑ |
|---|---:|---:|
| Spark defaults | 0.014690 | 5.91555 |
| Random search | 0.001477 | 6.13915 |
| Runtime-only Bayesian optimization | 0.001328 | 6.15114 |
| FGCS adaptation | 0.003570 | 6.07787 |
| Three-objective search without graph initialization | 0.001041 | **6.16545** |
| GraphSAGE + three-objective search | **0.000802** | 6.16171 |

- **Balanced selection** minimizes the mean of time/90, cost/0.006 and energy/9000 on the measured Pareto front. A point is on the front when no other valid trial improves one measure without worsening another.
- **Regret** is the gap to the lowest balanced score observed by any method for that query. The graph-guided method had the smallest mean gap.
- **Hypervolume** measures how much space the front covers relative to a common scaled reference of (1.5, 1.5, 3.1). The search without graph initialization led by a small margin. [Trial curves](data/curves.csv) give both metrics at every step.
- **Safety** was 0 violations in 204 test submissions. Each query had one default and ten attempts for each of five search methods. One seed gives no evidence about variation between seeds.

### What trained the model?

The [split](../experiment/config/splits.json) reserves 15 templates for training, 3 for validation and 4 for testing. A training interruption left 299 valid labels from 300 reservations. The aborted row retains its estimated charge and no energy label. All 15 validation observations were usable. On those observations GraphSAGE’s mean absolute errors were **0.606 s and 19.17 J**, compared with **1.726 s and 54.25 J** for Ridge regression on operator counts. [Validation predictions](model/validation.json) show individual errors.

The compact dataset contains 315 training and validation reservations, 31 development runs and 204 test runs. The [original audit](data/audit.json) also counts 5 pilots and 188 timing diagnostics, giving 743 total reservations. The [forecast index](data/frozen.json) records recommendations before testing. This repository includes one raw trace for inspection. The full application logs, other raw traces and private working database remain outside the submission.

## Checks performed after the original study

### Repeating the selected settings on WSL 2

We took the graph-guided selections directly from the original [comparison table](data/comparisons.csv) and froze all settings before collecting new timing measurements. The WSL 2 installation had 7.62 GiB of RAM available to Linux on the same i5-12450H. We used Spark 3.5.10, Java 17, one four-core worker, the original data hashes and the same illustrative tariff. The operating environment differed from the original native Ubuntu run. All percentage comparisons below use a WSL baseline.

We ran five blocks, with execution order shuffled using seeds 3101 through 3105. Each application started a fresh driver. Within a block the same query and configuration ran only once. The selected setting and fixed one-core setting coincide on Join. For Q18, the selected setting already had AQE disabled. These two overlaps reduce 100 requested observations to **90 applications**. We verified the executor allocation at both ends, checked the event logs and compared 44,355 output rows with DuckDB. The [raw timing table](data/replication.csv) retains the roles of each application and the [environment record](data/replication-host.json) identifies the worker and tariff.

Times below are means ± sample standard deviations in seconds for five runs. Percentages use the ratio of means within each query.

| Query | Spark defaults | Fixed one core | Selected setting | Selected time change | Selected cost change |
|---|---:|---:|---:|---:|---:|
| TPC-H Q9 | 19.904 ± 0.744 | 23.295 ± 1.532 | 22.062 ± 0.320 | +10.84% | −52.50% |
| TPC-H Q18 | 23.103 ± 1.004 | 28.585 ± 1.127 | 20.823 ± 0.279 | −9.87% | −9.87% |
| TPC-DS Q62 | 13.791 ± 0.668 | 13.398 ± 0.676 | 13.349 ± 0.855 | −3.20% | −58.52% |
| HiBench Join | 12.778 ± 0.405 | 12.757 ± 0.432 | 12.757 ± 0.432 | −0.17% | −57.22% |

Across the four queries, elapsed time fell 0.60%, action time fell 0.56% and modeled cost fell 44.52%. The corresponding changes for the fixed baseline were +9.44%, +16.18% and −53.10%. The overall timing change hides opposite effects on Q9 and Q18. The measurements support a cost saving under this tariff. Five repeats on one worker provide little evidence of a general speedup. WSL did not expose the Intel package counter, so every new energy field is empty.

### FGCS comparison with AQE held off

The original FGCS adaptation always disabled adaptive query execution. The graph-guided search could choose either state. To check this difference, we forced AQE off for the original graph-guided selections and kept all other settings fixed. We compared them with the original FGCS selections on the same worker in all five blocks. This comparison tests deployment settings. The searches themselves were not rerun under a common restricted grid.

| Query | FGCS mean (s) | Graph-guided mean (s) | Time vs FGCS | Modeled cost vs FGCS |
|---|---:|---:|---:|---:|
| TPC-H Q9 | 20.813 | 22.511 | +8.16% | −27.89% |
| TPC-H Q18 | 21.634 | 20.823 | −3.75% | +18.90% |
| TPC-DS Q62 | 14.106 | 13.408 | −4.95% | −34.19% |
| HiBench Join | 12.979 | 15.739 | +21.27% | −16.05% |

With AQE off, the graph-guided settings averaged **5.18% longer elapsed time and 14.81% lower modeled cost** than FGCS. Join had the largest timing penalty. The [replication checker](replication.py) validates the schedule, price and timing fields and reports all five comparisons per query.

### Larger TPC-H inputs

We ran the existing scale-factor 16 capacity pilot on the same WSL worker after the repeats. The eight Parquet tables occupied 4,893,962,121 bytes and `lineitem` contained 95,988,640 rows. We ran each of the three predeclared training queries once with 32 shuffle partitions and 1 GiB per executor. The [capacity record and audit](data/capacity-sf16.json) show that all three outputs matched DuckDB and all three applications met the 90 s deadline.

| Query | Executors × cores | AQE | Elapsed (s) | Query action (s) | Output rows |
|---|---:|---|---:|---:|---:|
| TPC-H Q6 | 1 × 2 | Off | 18.144 | 10.541 | 1 |
| TPC-H Q3 | 2 × 2 | On | 34.261 | 25.834 | 10 |
| TPC-H Q1 | 1 × 2 | Off | 73.662 | 64.777 | 4 |

This check establishes that the worker could complete these three fixed configurations. It provides no test of multi-node performance or the quality of recommendations on larger unseen queries.

### Prediction error and sensitivity to the training split

We reloaded the frozen GraphSAGE model, fit the operator-count Ridge baseline on the same 299 training rows and predicted both targets on identical configurations. The [test predictions](data/test-predictions.csv) join to the trial table by run ID. We checked the four original forecast files against the hashes in [the pre-test index](data/frozen.json). Both GraphSAGE predictions matched the archived values exactly for every one of the 204 measurements. Ridge predictions for the test configurations were computed after testing.

The test set contains 51 measurements per template across the six methods, including repeated allocations. This estimates prediction error on settings the methods actually tried. The four first choices are a subset selected by GraphSAGE, so they answer a narrower question.

| Mean absolute error | GraphSAGE (s) | Ridge (s) | GraphSAGE (J) | Ridge (J) |
|---|---:|---:|---:|---:|
| Validation, 15 rows | 0.606 | 1.726 | 19.17 | 54.25 |
| TPC-H Q9 | 2.061 | 1.681 | 81.97 | 43.27 |
| TPC-H Q18 | 4.819 | 10.255 | 113.14 | 271.75 |
| TPC-DS Q62 | 0.834 | 0.399 | 24.64 | 14.21 |
| HiBench Join | 2.012 | 1.050 | 83.18 | 27.37 |
| All 204 test runs | 2.432 | 3.346 | 75.73 | 89.15 |
| Four first choices | 3.007 | 4.489 | 82.57 | 98.98 |

Ridge achieved lower mean absolute error for both targets on three templates. Its large errors on Q18 reversed the aggregate comparison. Validation was used for checkpoint selection and understated the errors on these test queries.

We then [retrained the model](predict.py) using three seeds. For each seed we also rotated the 15 original training templates through five folds of three templates each. We sorted the template IDs and assigned them round-robin. Each fold fit 12 templates, retained the original three validation templates for early stopping and scored only the three excluded templates. The four original test templates were excluded from all rotating folds. Every eligible training row was scored out of fold once per seed, using preprocessing learned within that fold.

| Training seed | Original test MAE (s) | Original test MAE (J) | Rotated MAE (s) | Rotated MAE (J) |
|---|---:|---:|---:|---:|
| 24017 | 2.432 | 75.73 | 1.393 | 42.57 |
| 24043 | 2.879 | 83.53 | 1.461 | 43.32 |
| 24101 | 2.612 | 78.60 | 1.452 | 42.79 |
| Ridge, deterministic | 3.346 | 89.15 | 3.078 | 91.89 |

The [per-template refit results](data/refit-errors.csv) use fold 0 for the original split. We weighted templates equally within each evaluation. These are prediction checks on existing data. The five order seeds and three model seeds do not measure the variation of a new ten-trial search, which would require fresh energy readings.

### Cost and energy recovery

For each resource, we divided the total spent across the ten graph-guided trials by the saving on one subsequent execution and rounded up. The calculation treats the entire search as additional work. It assumes that the selected and default measurements repeat exactly and excludes model training, idle gaps and planning outside the submitted applications.

| Query | Search cost (USD) | Search energy (J) | Further runs to recover cost | Further runs to recover energy |
|---|---:|---:|---:|---:|
| TPC-H Q9 | 0.005767 | 4,875.64 | 17 | 99 |
| TPC-H Q18 | 0.006965 | 4,908.83 | 119 | 196 |
| TPC-DS Q62 | 0.002892 | 2,931.64 | 10 | 225 |
| HiBench Join | 0.002532 | 2,795.15 | 10 | No recovery |

The Join selection used 2.79 J more than the default in the original comparison. Repeating that difference would increase the energy deficit. Q18 saved only $0.0000586 per use, which explains why it needs many more executions to recover its cost than Q62. The counts depend on single observations.

### How much does scaling change the choice?

The original score gave each normalized term the same coefficient. On the 204 test runs, elapsed time contributed 50.77% of the score on average, modeled cost 32.14% and CPU energy 17.09%. These are the means of the individual terms divided by their sum within each run. They depend on this dataset. The tariff also makes cost depend on elapsed time.

For a **post hoc sensitivity analysis**, we divided each term by that query's own default measurement and averaged the three ratios. We rescored only the existing trials. No search decision or original result was overwritten. Four of the 24 sessions changed their selection. The graph-guided search switched Q62 from trial 2 to 3. FGCS changed Q9 and Q62, and BO without graph initialization changed Join.

| Method after rescoring | Time | Cost | Energy | Mean gap to best observed relative score |
|---|---:|---:|---:|---:|
| Default | 0.00% | 0.00% | 0.00% | 0.169133 |
| Random | +1.40% | −41.37% | −6.63% | 0.013794 |
| Runtime BO | +2.79% | −45.20% | −4.17% | 0.013853 |
| FGCS adaptation | −0.44% | −29.09% | −6.95% | 0.047513 |
| BO without graph initialization | +0.81% | −43.01% | −5.65% | 0.009623 |
| GraphSAGE + BO | +0.66% | −43.63% | −5.25% | 0.008414 |

The two score definitions have different units. Compare gaps within each table. The graph-guided search retained the lowest mean gap under this alternative, although each denominator rests on one default run.

### Where did the time go?

Join [action-times.csv](data/action-times.csv) to [trials.csv](data/trials.csv) by `run_id`. The file contains 549 verified successful applications and omits the aborted reservation. The [extraction script](extract_times.py) reconciles application and outcome logs. `planned_s` covers table registration and planning. `query_s` covers the blocking `collect()` call, including result transfer. `runtime_s` measures the entire submitted process. Only that last measurement drives the tariff.

| Query | Default action (s) | Selected action (s) | Default elapsed (s) | Selected elapsed (s) |
|---|---:|---:|---:|---:|
| TPC-H Q9 | 6.966 | 8.903 | 12.152 | 14.153 |
| TPC-H Q18 | 8.550 | 7.490 | 13.651 | 12.646 |
| TPC-DS Q62 | 2.972 | 2.867 | 8.587 | 8.033 |
| HiBench Join | 2.715 | 2.689 | 7.634 | 7.583 |

To test the half-second pattern, [review.py](review.py) maps each time to a phase modulo 0.5 s and takes the length of the mean unit vector. A value of 1 means exact alignment. For the 204 original test jobs, concentration was **0.660** for total elapsed time, **0.140** for the action and **0.049** from submission to Spark's application-end event. That last interval uses wall-clock timestamps and is approximate. The stronger alignment appears at process exit.

The PySpark accumulator server calls Python's `serve_forever()` with its default 0.5 s polling interval. Spark stops the server during shutdown. In a [standalone probe](../experiment/scripts/poll_probe.py), asking it to stop after 0.08–0.48 s produced total lifetimes around 0.50 s. With a 0.05 s interval the same requests produced lifetimes around 0.10–0.50 s. The [14 measurements](data/poll-probe.csv) support a shutdown-delay explanation. The probe isolates one component and cannot establish how much of each original duration it caused. We made no timing correction.
