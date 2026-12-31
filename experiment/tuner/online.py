"""Predeclared comparison protocol with a persistent session per method/job/seed."""
import math
import random
import time
from .common import CFG, ROOT, RESULTS, read, save, key, digest, utc
from .energy import check, Package
from .ledger import Ledger, Halt, serial_lock
from .metrics import valid, roles, pareto
from .optimizer import admissible, choose
from .resources import Config, feasible, available_gib, rate
from .runner import submit
from .thermal import require_mains, wait_for_headroom
from .offline import estimate
from benchmarks.generate import verify


def preregister(m):
    pilot = estimate()
    limits = CFG["limits"]
    if limits["attempts"]>10 or limits["timeout_s"]<limits["deadline_s"]:
        raise ValueError("Invalid safety policy")
    if min(CFG["evaluation"]["normalization"]+CFG["evaluation"]["reference"]) <= 0:
        raise ValueError("Expected positive normalization constants")
    worst_hour = max(rate(c) for c in feasible())
    if (limits["deadline_s"]*worst_hour*limits["attempts"]/3600)>limits["session_usd"]+1e-10:
        raise ValueError("Inconsistent deadline and maximum tariff")
    plan = dict(config=CFG, split=read(ROOT/"config/splits.json"), version=m["version"], split_id=m["split_id"],
                pilot_runs=pilot["runs"], max_development_s=pilot["max_observed_s"],
                worst_hourly_usd=worst_hour, reference="pooled best observed within workload and seed after all methods close",
                starter="full predicted ideal, two diverse choices. No-GNN uses random then maximin.",
                scoring="mean of fixed normalized objective losses for reporting only", no_warmups=True)
    path=RESULTS/"protocol.json"
    if path.exists():
        if read(path)!=plan:
            raise Halt("Frozen protocol changed. Do not reset the test budget.")
    else:
        save(path,plan,exclusive=True)
    return key(plan)


def latest_model(runtime_only=False):
    folder=RESULTS/"models"/("runtime" if runtime_only else "measured")
    if not (folder/"latest.json").is_file():
        raise Halt("A compatible trained checkpoint is required")
    return folder / read(folder/"latest.json")["id"]


def full_prediction(m, name, folder, pool, session):
    from .model import recommend
    path=RESULTS/"predictions"/(key(session)+".json")
    if path.exists():
        prediction=read(path)
        if (prediction["template"]!=name or prediction["version"]!=m["version"] or
                prediction["split_id"]!=m["split_id"] or
                prediction["checkpoint_sha256"]!=digest(folder/"model.pt") or prediction["runtime_only"]):
            raise Halt("Frozen forecast mismatch")
        return prediction
    result=recommend(folder,m,name,pool,runtime_only=False)
    save(path,result,exclusive=True)
    return result


def session(store,m,protocol,phase,name,method,seed,required,folder=None,*,sealed=None):
    group=m["workloads"][name]["split"]
    if (phase=="test") != (group=="test"):
        raise Halt("Only unseen templates may enter formal evaluation")
    if phase=="test" and not required:
        raise Halt("Measured energy required")
    if method in ("full","no_gnn") and not required:
        raise Halt("Three-objective optimization requires measured outcomes")
    cap = 1 if method=="default" else CFG["limits"]["attempts"]
    if method=="full" and folder is None:
        raise Halt("Measured checkpoint required")
    spec = dict(version=m["version"],protocol=protocol,split=group,limits=CFG["limits"],
                checkpoint=digest(folder/"model.pt") if method=="full" else None,
                measured=required)
    sid=store.session(phase,name,method,seed,spec,cap)
    while len(store.rows(sid)) < cap:
        history = store.rows(sid)
        saved_stop=store.db.execute("SELECT reason FROM stops WHERE session=?",(sid,)).fetchone()
        if saved_stop:
            print(sid, "closed:", saved_stop[0])
            break
        if required:
            Package().sample()
        if any(r["status"]=="pending" for r in history):
            raise Halt("Recover unfinished attempt first")
        try:
            _,_,left,seconds=store.remaining(sid)
        except Halt as exc:
            store.stop(sid,str(exc))
            break
        # Wait for the required first allocation if the fixed references need it.
        minimum = min(c.required_gib() for c in feasible())
        archived = RESULTS/"predictions"/(key(sid)+".json")
        if not history and method=="fgcs":
            minimum = Config(*CFG["reference"]).required_gib()
        if method=="full":
            if sealed is not None and (not archived.exists() or digest(archived) != sealed["file_sha256"]):
                raise Halt("Changed or missing sealed forecast for " + sid)
            if history and not archived.exists():
                raise Halt("Missing frozen pre-execution prediction. Inspect the session before resuming.")
            if not history and archived.exists():
                minimum = Config(*read(archived)["initial"]).required_gib()
        wait=wait_for_headroom(minimum,cooldown=8)
        # Cooling and waiting for memory both consume the session clock.
        try:
            _,_,left,seconds=store.remaining(sid)
        except Halt as exc:
            store.stop(sid,str(exc))
            break
        pool=admissible(history,available_gib(),left,seconds,CFG["limits"])
        if method=="fgcs":
            pool=[c for c in pool if not c.a]
        if method=="full" and archived.exists() and len(history)<3:
            ranked={tuple(p["config"]) for p in read(archived)["predictions"]}
            pool=[c for c in pool if c in ranked]
        if not pool:
            store.stop(sid,"No feasible remaining allocation fits spend and time")
            break
        start=time.monotonic()
        if method=="fgcs":
            from baselines.fgcs.bridge import suggest
            if history and not valid(history[0], required):
                store.stop(sid,"No valid FGCS initial characterization")
                break
            c,reason=suggest(history,pool,store.rows(),seed,runtime_only=not required)
        else:
            pred = None
            if method == "full" and len(history) < 3:
                pred = read(archived) if sealed is not None else full_prediction(m,name,folder,pool,sid)
            c,reason=choose(method,pool,history,seed,CFG["limits"],left,prediction=pred)
        elapsed=time.monotonic()-start
        if sealed is not None and not history:
            # Include the one-time inference even though it preceded all test sessions.
            reason["precomputed_inference_s"] = sealed["inference_s"]
            elapsed += sealed["inference_s"]
        reason.update(overhead_s=elapsed,headroom=wait,pool_size=len(pool),pool_hash=key(pool))
        if method=="full":
            reason["pre_run_forecast"]=str((RESULTS/"predictions"/(key(sid)+".json")).relative_to(ROOT))
        if c not in pool:
            raise Halt("Infeasible or repeated decision")
        reason["pre_submit_headroom"] = wait_for_headroom(c.required_gib())
        try:
            result=submit(store,sid,c,m,reason,required=required)
        except Halt as exc:
            # A slow model fit can consume the last admissible seconds. No submission is made.
            if not str(exc).startswith(("A full deadline", "Attempt, spend or time budget exhausted")):
                raise
            store.stop(sid,str(exc))
            break
        if required and result.get("energy_j") is None:
            raise Halt("Lost RAPL. Attempt counted, restore the reader before resuming.")
    rows=store.rows(sid)
    summary=dict(session=sid,attempts=len(rows),measured_front=[r["run_id"] for r in pareto(rows)],choices=roles(rows),
                 valid_count=sum(bool(valid(r,required)) for r in rows),requested_energy=required)
    save(RESULTS/"sessions"/(key(sid)+".json"),summary)
    print(summary,flush=True)
    return summary


def development_methods(m, runtime_only=False, baseline_check=False):
    """The Q3 measured integration cannot collide with the optional timing sessions on Q6."""
    if baseline_check and runtime_only:
        raise Halt("The separate baseline rehearsal needs measured training history and package access")
    if baseline_check:
        name, methods = "tpch-03", ["default", "fgcs", "runtime_bo"]
    else:
        name = "tpch-06"
        methods = ["default","fgcs","runtime_bo","random"] if runtime_only else ["full"]
    if m["workloads"][name]["split"] != "train":
        raise Halt("Only training workloads are eligible for development")
    return [name], methods


def evaluate(development=False, runtime_only=False, baseline_check=False):
    if baseline_check and (not development or runtime_only):
        raise Halt("Baseline rehearsal requires measured development mode")
    if runtime_only and not development:
        raise Halt("Timing-only tests must use development data")
    require_mains()
    with serial_lock():
        m=verify()
        protocol=preregister(m)
        if not runtime_only:
            access=check()
            save(RESULTS/"access"/(utc().replace(":","-")+".json"),access)
            folder=latest_model()
            from .model import load_model
            from .provenance import check_design, check_model_inputs
            measured_rows = Ledger().rows()
            complete = not development or baseline_check
            check_design(measured_rows, m, False, require_complete=complete)
            check_model_inputs(measured_rows, m, folder, False, require_complete=complete)
            load_model(folder,m,runtime_only=False)
        else:
            folder=None
            # The FGCS adapter needs a stable, disjoint pool across resumptions.
            from .provenance import check_design
            check_design(Ledger().rows(), m, True, require_complete=True)
        store=Ledger()
        sealed = {}
        methods=CFG["evaluation"]["methods"]
        if development:
            names,methods=development_methods(m,runtime_only,baseline_check)
        else:
            from .freeze import assemble
            times = [r["decision_utc"] for r in measured_rows if r["phase"] == "test"]
            proof = assemble(m, folder, times, protocol, create=True)
            sealed = {(f["template"], f["seed"]): f for f in proof["forecasts"]}
            print("Verified pre-test forecasts", proof["sealed_utc"], flush=True)
            names=read(ROOT/"config/splits.json")["test"]
        for seed in CFG["seeds"]:
            for name in names:
                order=list(methods)
                if not development:
                    random.Random(seed ^ int(key(name)[:8],16)).shuffle(order)
                for method in order:
                    # Do not start a new session's wall-clock budget during a power pause.
                    require_mains()
                    session(store,m,protocol, "development" if development else "test",
                            name,method,seed,not runtime_only,folder,
                            sealed=sealed[name,seed] if method=="full" and not development else None)
