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
