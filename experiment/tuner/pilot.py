from benchmarks.generate import verify
from .common import CFG, ROOT, RESULTS, digest, read, save, key
from .ledger import Halt, Ledger, serial_lock
from .metrics import valid
from .resources import Config
from .runner import submit
from .thermal import wait_for_headroom

PILOT = ["tpch-06", "tpcds-03", "hibench-aggregation", "tpch-03", "tpch-01"]


def pilot():
    with serial_lock():
        m, store = verify(), Ledger()
        results = []
        for name in PILOT:
            spec = dict(split="train", version=m["version"], limits=CFG["limits"], protocol=key(CFG))
            sid = store.session("pilot",name,"development-check",CFG["seed"],spec,cap=10)
            if m["workloads"][name]["split"] != "train":
                raise ValueError("Pilot must be development only")
            previous = [r for r in store.rows(sid) if r["status"] == "ok"]
            c = Config(2, 2, 1, 32, True) if name=="tpch-03" else Config(*CFG["reference"])
            if previous:
                r = previous[0]
            else:
                wait = wait_for_headroom(c.required_gib(), cooldown=8)
                r = submit(store, sid, c, m, {"reason": "correctness and development sizing",
                                           "headroom": wait}, required=False)
            if r["status"] != "ok":
                raise RuntimeError(f"Inspect results/raw/{r['run_id']}")
            results.append(r)
        elapsed = sum(r["runtime_s"] for r in results)
        size = sum(sum(f.stat().st_size for f in (ROOT/"results/raw"/r["run_id"]).rglob("*") if f.is_file()) for r in results)
        n = len(results)
        summary = dict(count=n, all_correct=True, total_s=elapsed, mean_s=elapsed/n, mean_log_bytes=size/n,
                       planned_train_s=elapsed/n * 300, planned_train_log_bytes=size/n * 300,
                       max_observed_s=max(r["runtime_s"] for r in results), runs=[r["run_id"] for r in results],
                       energy_pairs=sum(r["energy_j"] is not None for r in results))
        save(ROOT / "evidence/m5/pilot.json",summary)
        print(summary)


def record_measured_round(rows, manifest):
    """Reconcile the first paired design round without submitting any extra jobs."""
    from .audit import check_meter

    expected = {name for name, spec in manifest["workloads"].items()
                if spec["split"] in {"train", "validation"}}
    items = [r for r in rows if r["phase"] in {"training", "validation"} and r["attempt"] == 1]
    if not expected or len(items) != len(expected) or {r["template"] for r in items} != expected:
        raise Halt("Expected exactly one measured first-round attempt for every development template")
    observations = []
    for row in items:
        spec = manifest["workloads"][row["template"]]
        phase = "training" if spec["split"] == "train" else "validation"
        if (row["status"] == "pending" or not row["energy_required"] or row["phase"] != phase
                or row["version"] != manifest["version"] or row["split_id"] != manifest["split_id"]
                or row["split"] != spec["split"] or row["family"] != spec["family"]):
            raise Halt("Mismatched or unfinished first-round observation " + row["run_id"])
        folder = RESULTS / "raw" / row["run_id"]
        trace = folder / "energy.json"
        samples = 0
        if row.get("energy_j") is not None:
            samples = check_meter(row, read(trace))
        if row["status"] == "ok" and not valid(row):
            raise Halt("Accepted first-round observation has no usable package trace")
        observations.append(dict(
            run_id=row["run_id"], template=row["template"], family=row["family"], phase=phase,
            status=row["status"], eligible=bool(valid(row)), runtime_s=row.get("runtime_s"),
            cost_usd=row["cost_usd"], energy_j=row.get("energy_j"), samples=samples,
            meter_sha256=digest(trace) if trace.is_file() else None,
            log_bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())))
    training = [r for r in observations if r["phase"] == "training"]
    eligible = [r for r in observations if r["eligible"]]

    def total(group, field):
        values = [r[field] for r in group]
        return sum(values) if values and all(v is not None for v in values) else None

    # A common design has one observation per training template per round.
    # Multiplying the sum avoids mixing the validation workload distribution into the projection.
    multiplier = CFG["training"]["per_template"]
    seconds = total(training, "runtime_s")
    report = dict(version=manifest["version"], split_id=manifest["split_id"], attempts=len(items),
                  paired_and_correct=len(eligible), observed_families=sorted({r["family"] for r in eligible}),
                  first_round_total_j=total(observations, "energy_j"),
                  first_round_cost_usd=total(observations, "cost_usd"),
                  first_round_log_bytes=total(observations, "log_bytes"),
                  projected_training_s=seconds * multiplier if seconds is not None else None,
                  projected_training_log_bytes=total(training, "log_bytes") * multiplier if training else None,
                  observations=observations,
                  scope="First assigned paired runs. Training projections exclude cooling, planning outside the application and analysis.")
    destination = ROOT / "evidence/m5/paired-round.json"
    if destination.exists():
        if read(destination) != report:
            raise Halt("First measured round differs from the archived evidence")
    else:
        save(destination, report, exclusive=True)
    print("First measured round verified", len(eligible), "eligible of", len(items), destination, flush=True)
    return report
