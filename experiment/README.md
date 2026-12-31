# Reproduce the experiment

For a quick review of the submitted results, use [the offline check](../results/check.py) from the repository root. The commands below are for running a **new** study from this directory. They write to local, ignored folders under `experiment/`. The sibling [results folder](../results/README.md) remains unchanged.

### Setup on Ubuntu

The original machine ran Ubuntu 24.04 x86-64 on an Intel i5-12450H with about 15 GiB of RAM. Use a normal user account, GNU build tools, Git, curl, patch, tar, Python 3 with venv or uv, internet access and several GB of free disk above the 5 GiB reserve. Setup downloads pinned dependencies, including Java 17, Spark 3.5.10, PyTorch CPU and the upstream benchmark sources. The full run takes hours.

```bash
cd experiment
./bd08 verify
./bd08 setup
./bd08 test -rs
./bd08 cluster start
./bd08 smoke
./bd08 data
./bd08 baseline
./bd08 plans
./bd08 pilot
```

The smoke checks sum the integers from 0 through 999 in Spark shell and PySpark. Both expect 499500. The baseline uses an isolated Python environment. The historical comparison uses the original dataset. The laptop search adapts the framework to local Spark settings and keeps adaptive execution off for FGCS.

### Measure and evaluate

Keep mains power connected. Check `./bd08 energy` for Intel package-0 readings. If permission is denied and local policy allows it, run `bash scripts/energy-access.sh` from a separate terminal inside this directory. The helper uses sudo to open one counter read-only, drops privileges and serves readings locally. Close it with Ctrl+C after measurement. Without a compatible meter, use the offline check.

```bash
set -e
./bd08 energy
./bd08 collect
./bd08 train
./bd08 development
./bd08 development --baselines
./bd08 evaluate
./bd08 export
./bd08 audit
.venv/bin/python report/derive.py
./bd08 test -rs
```

Use `./bd08 status` to check progress. Keep one runner active. After an interruption, check that no Spark job or runner remains before using `./bd08 recover` for a pending reservation. Recovery counts an incomplete reservation against the budget. Resume the interrupted step from the same folder. Timings and energy depend on hardware and background activity.

Run `./bd08 dashboard` after generating local data to inspect that local run in Streamlit. Stop the dashboard with Ctrl+C and use `./bd08 cluster stop` after all jobs finish. Some tests need local experiment records or optional timing diagnostics and skip when those are absent.

### Code path

- [Configuration](config/study.json) fixes the resource grid, tariff, session budgets and seed. [Splits](config/splits.json) keep entire query templates separate.
- [Offline sampling](tuner/offline.py) spreads settings across the grid. [Model fitting](tuner/model.py#L127) uses valid training records, with validation for checkpoint selection.
- [Forecast checks](tuner/freeze.py) preserve each initial prediction before the first held-out submission. [Online sessions](tuner/online.py#L63) use different histories for each method.
- [Resource checks](tuner/resources.py), [temperature checks](tuner/thermal.py) and [reservations](tuner/ledger.py) guard submissions. [Energy](tuner/energy.py#L22) sums counter changes, [validation](tuner/validation.py) checks answers against DuckDB, and [metrics](tuner/metrics.py) calculates the trade-offs.

### Recommend settings without executing a query

After setup, start the worker and prepare the benchmark data. The included model is used when there is no local measured model. Its training data version, split, resource limits and tariff must agree with the local study. A different data version requires a compatible checkpoint. Use `./bd08 plans` before recommending a registered template by name.

```bash
./bd08 cluster start
./bd08 data
./bd08 recommend examples/revenue.sql
./bd08 plans
./bd08 recommend tpcds-62
./bd08 cluster stop
```

Supply a trusted, single read-only Spark SQL query using the generated benchmark tables. Use unqualified table names such as `lineitem` and `orders`. The planner restricts the logical plan and checks that Spark recorded no jobs for the query. It is designed for project SQL and does not sandbox untrusted code. No new template enters the study manifest. The printed flags use the project’s standalone master and require an application path. A SQL file by itself is not a Spark application. Each complete ranking is saved in `results/rankings/`.

### Independent timing repeats

With the original benchmark data available, the following commands repeat the **published** default, selected and fixed settings. They also compare the selected and FGCS settings with AQE disabled. Identical settings share one observation within a query and block. This process runs 90 fresh applications serially, validates their allocations and compares all output rows with DuckDB. It does not launch a new optimization search or write to the training or evaluation ledger. It deliberately records no energy readings.

```bash
./bd08 cluster start
./bd08 replicate
PYTHONPATH=. .venv/bin/python ../results/replication.py --export results/replication --folder results/review
./bd08 cluster stop
```

Resuming the command verifies the protocol and skips completed jobs. If a job is interrupted, inspect the numbered directory, preserve it separately and check the worker before resuming. The optional `./bd08 capacity` command uses a separate TPC-H SF16 input directory and three training templates. It can take several minutes and requires additional disk space.

### Offline model checks

Run these inside `experiment/` using the installed environment. They use the published dataset. The second command trains temporary models with three seeds and rotating held-out templates. It leaves the original checkpoint untouched.

```bash
.venv/bin/python ../results/predict.py
.venv/bin/python ../results/predict.py --refit --out results/review
```

The [sample dashboard](dashboard/sample.py) opens automatically when no benchmark manifest exists. On a machine with a local study, append `?sample=1` to the dashboard address to switch to the saved data.
