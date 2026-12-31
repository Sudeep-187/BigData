"""Commit every held-out recommendation to disk before the first test reservation.

The candidate list is the common resource-feasible grid. Live filtering can only
remove points. A frozen first choice waits for its own memory headroom.
"""
import math
from .common import CFG, RESULTS, ROOT, digest, key, read, save, utc
from .ledger import Halt
from .metrics import nondominated
from .plan import read_plan
from .resources import feasible, cost
from .thermal import wait_for_headroom


def validate(pred, template, m, fingerprint, pool):
    graph=read_plan(m,template)[0]
    if (not math.isfinite(pred["inference_s"]) or pred["inference_s"] < 0
            or m["workloads"][template]["split"]!="test" or pred["template"]!=template
            or pred["runtime_only"] or pred["version"]!=m["version"] or pred["split_id"]!=m["split_id"]
            or pred["graph_id"]!=graph["graph_id"] or graph["job_ids"]
            or pred["objectives"]!=["runtime_s","cost_usd","energy_j"]
            or pred["checkpoint_sha256"]!=fingerprint or len(pred["embedding"])!=64
            or not all(map(math.isfinite,pred["embedding"]))):
        raise Halt("Forecast has invalid graph, template, checkpoint or objectives")
    items=pred["predictions"]
    if [list(c) for c in pool]!=[p["config"] for p in items]:
        raise Halt("Inconsistent forecast pool")
    values=[p["predicted"] for p in items]
    for c,v in zip(pool,values,strict=True):
        if (len(v)!=3 or not all(0<x<math.inf for x in v)
                or not math.isclose(cost(c,v[0]),v[1],rel_tol=1e-10)):
            raise Halt("Invalid cost, energy or runtime forecast")
    front=nondominated(values)
    bounds=[(min(v),max(v)) for v in zip(*values,strict=True)]
    for i,p in enumerate(items):
        distance=math.sqrt(sum(((v-lo)/(hi-lo or 1))**2
                               for v,(lo,hi) in zip(values[i],bounds,strict=True)))
        if p["front"]!=(i in front) or not math.isclose(p["distance"],distance,abs_tol=1e-10):
            raise Halt("Inconsistent predicted trade-off set or distance")
    first=min(front,key=lambda i:(items[i]["distance"],pool[i]))
    if pred["initial"]!=list(pool[first]) or pred["predicted"]!=values[first]:
        raise Halt("Forecast choice differs from its saved ranking")


def assemble(m, folder, test_times, protocol, *, create=False):
    """On resume only inspect existing forecasts. Never backfill one after a test."""
    filename=RESULTS/"frozen.json"
    split=read(ROOT/"config/splits.json")
    if key(split)!=m["split_id"]:
        raise Halt("Test split has changed")
    fingerprint=digest(folder/"model.pt")
    earliest=min(test_times,default=None)
    previous=read(filename) if filename.exists() else None
    if previous is None and (earliest or not create):
        raise Halt("Cannot recreate a missing pre-test forecast index after testing")
    if previous is not None and earliest and previous["sealed_utc"]>earliest:
        raise Halt("Forecast index postdates an evaluation decision")
    pool=feasible()
    if previous is None:
        ready=wait_for_headroom(max(c.required_gib() for c in pool))
    else:
        ready=previous["headroom"]
    if feasible(ready["available_gib"])!=pool:
        raise Halt("Original forecast grid does not fit the recorded memory")
    entries=[]
    for seed in CFG["seeds"]:
        for name in split["test"]:
            sid=f"test/{name}/full/{seed}"
            path=RESULTS/"predictions"/(key(sid)+".json")
            if path.exists():
                pred=read(path)
            else:
                if previous is not None or earliest or not create:
                    raise Halt("Missing original pre-test forecast for "+name)
                from .online import full_prediction
                pred=full_prediction(m,name,folder,pool,sid)
            validate(pred,name,m,fingerprint,pool)
            entries.append(dict(session=sid,template=name,seed=seed,graph_id=pred["graph_id"],
                                initial=pred["initial"],predicted=pred["predicted"],
                                decision_time=pred["decision_time"],inference_s=pred["inference_s"],
                                front_size=sum(p["front"] for p in pred["predictions"]),
                                file_sha256=digest(path)))
    sealed=previous["sealed_utc"] if previous is not None else utc()
    if any(s["decision_time"]>sealed for s in entries):
        raise Halt("A forecast was generated after the common seal")
    proof=dict(version=m["version"],split_id=m["split_id"],protocol=protocol,checkpoint_sha256=fingerprint,
               pool_size=len(pool),pool_sha256=key(pool),headroom=ready,sealed_utc=sealed,forecasts=entries)
    if previous is None:
        save(filename,proof,exclusive=True)
    elif previous!=proof:
        raise Halt("Original forecast evidence changed. Inspect it before continuing.")
    return proof
