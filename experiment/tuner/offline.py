"""Frozen, balanced development design. No unseen templates accepted."""
import math
import random
import time
from .common import ROOT, CFG, RESULTS, read, save, key, utc
from .ledger import Ledger, serial_lock, Halt
from .resources import feasible, Config, rate
from .runner import submit
from .energy import Package, check
from .thermal import wait_for_headroom
from .provenance import sampling_order, check_design
from benchmarks.generate import verify


def design(seed, size):
    """Maximin coverage over the allowed discrete grid, followed by a fixed seeded order."""
    rnd = random.Random(seed)
    choices = feasible()
    if not 1 <= size <= len(choices):
        raise ValueError("Invalid design size")
    def distance(x,y):
        return sum(((a-b)/s)**2 for a,b,s in zip(x[:3],y[:3],[2,3,3])) + (
            math.log(x.p/y.p)/math.log(25))**2 + int(x.a != y.a)
    rnd.shuffle(choices)
    selected = [Config(*CFG["reference"])]
    choices.remove(selected[0])
    while len(selected) < size:
        c = max(choices,key=lambda c:min(distance(c, s) for s in selected))
        selected.append(c)
        choices.remove(c)
    return selected


def estimate():
    pilot = read(ROOT / "evidence/m5/pilot.json")
    if not pilot["all_correct"] or pilot["count"] < 3:
        raise Halt("Pass the development pilot first")
    # Keep the predeclared conservative ceilings. New studies need to size against their own pilot.
    if pilot["max_observed_s"] >= CFG["limits"]["deadline_s"]:
        raise Halt("Development workload already exceeds the proposed deadline")
    return pilot


def collect(runtime_only=False, rounds=None):
    pilot = estimate()
    print("Pilot estimate before scaling", pilot, flush=True)
    m = verify()
    split = read(ROOT/"config/splits.json")
    seed = CFG["seed"]
    prefix = "runtime-" if runtime_only else ""
    grid = design(seed, CFG["training"]["per_template"])
    count = len(grid)
    splits = [("train","training", count),("validation","validation",CFG["training"]["validation_per_template"])]
    design_file = RESULTS / "design" / (prefix + "offline.json")
    protocol = dict(version=m["version"], split_id=m["split_id"], config_hash=key(CFG),
                    seed=seed, grid=[list(c) for c in grid], runtime_only=runtime_only)
    if design_file.exists():
        if read(design_file) != protocol:
            raise Halt("Frozen design differs")
    else:
        save(design_file, protocol, exclusive=True)
    if not runtime_only:
        access = check()
        save(RESULTS/"access"/("offline-"+utc().replace(":","-")+".json"), access, exclusive=True)
        print("RAPL preflight", access, flush=True)
    store = Ledger()
    with serial_lock():
        existing = store.rows()
        check_design(existing, m, runtime_only)
        if any(row["status"] == "pending" for row in existing):
            raise Halt("Recover unfinished submissions before collecting more data")
        # Round-robin templates so a short interrupted pilot still covers diverse jobs.
        for i in range(min(rounds or count, count)):
            order = []
            for group, kind, n in splits:
                for name in split[group]:
                    if i < n:
                        order.append((name,group,kind,n))
            random.Random(seed+i).shuffle(order)
            for name, group, kind, n in order:
                if name in split["test"] or m["workloads"][name]["split"] != group:
                    raise ValueError("Test leakage")
                limits = {**CFG["limits"], "session_s": 7*24*3600, "session_usd": 0.20}
                sid = store.session(prefix+kind,name,"maximin",seed,
                                    dict(version=m["version"], split=group, limits=limits, protocol=key(protocol)),n)
                past = store.rows(sid)
                if len(past)>i:
                    continue
                if len(past)!=i or any(r["status"]=="pending" for r in past):
                    raise Halt("Recover interrupted attempts before continuing")
                if runtime_only:
                    try:
                        Package().sample()
                    except (OSError, ValueError):
                        pass
                    else:
                        raise Halt("Package access now works. Switch to measured collection.")
                # Same unordered design per group, independent seeded orders.
                c = sampling_order(name, grid, n, seed)[i]
                headroom = wait_for_headroom(c.required_gib(),cooldown=8)
                trial = submit(store, sid, c, m, dict(reason="seeded, maximin offline design",
                               round=i+1, headroom=headroom), required=not runtime_only)
                if trial["status"] in {"missing_energy", "aborted","incorrect"} or (
                        trial["status"] == "failed" and not any(r["status"]=="ok" for r in past)):
                    raise Halt(f"Check attempt {trial['run_id']} before continuing")
                if trial["status"]!="ok" and past and past[-1]["status"]!="ok":
                    raise Halt("Consecutive unsuccessful trials, inspect logs")
            if not runtime_only and i == 0:
                from .pilot import record_measured_round
                record_measured_round(store.rows(), m)
    print("Offline design complete through round", min(rounds or count,count), flush=True)
