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
