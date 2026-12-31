"""Optional paired-study environmental log. No elevated access or power controls.

Record into a fresh file during collection with --record. Ctrl+C ends observation.
Without the flag, summarize the saved samples and trial-level throttle counters.
"""
import argparse
import bisect
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
LOGS=ROOT/"evidence/m5/conditions"


def record():
    from tuner.thermal import ac_connected,package_c,package_throttle_ms
    battery=Path("/sys/class/power_supply/BAT1")
    LOGS.mkdir(parents=True,exist_ok=True)
    dest=LOGS/time.strftime("host-%Y%m%d-%H%M%S.csv",time.gmtime())
    print("Writing observations to",dest)
    with dest.open("x") as f:
        w=csv.writer(f)
        w.writerow(["time_utc","mains","battery_status","capacity_pct","package_c","package_throttle_ms"])
        while True:
            stamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            readings=[p.read_text().strip() if p.exists() else None for p in (battery/"status",battery/"capacity")]
            w.writerow([stamp,int(ac_connected()),*readings,package_c(),package_throttle_ms()])
            f.flush()
            time.sleep(2)


def summarize():
    with (ROOT/"results/tables/runs.csv").open(newline="") as f:
        runs=[r for r in csv.DictReader(f) if r["energy_required"]=="True" and r["status"]!="pending"]
    records=[]
    for path in sorted(LOGS.glob("host-*.csv")):
        with path.open(newline="") as f:
            records.extend(csv.DictReader(f))
    def epoch(s):
        return datetime.fromisoformat(s).timestamp()
    records.sort(key=lambda r:epoch(r["time_utc"]))
    clock=[epoch(s["time_utc"]) for s in records]
    def window(r):
        if not r.get("start_utc") or not r.get("end_utc"):
            return {"coverage":"unknown","samples":0}
        a,b=epoch(r["start_utc"]),epoch(r["end_utc"])
        i,j=bisect.bisect_left(clock,a),bisect.bisect_right(clock,b)
        points=records[i:j]
        times=[a,*clock[i:j],b]
        temps=[float(x["package_c"]) for x in points if x["package_c"]]
        gaps=[t-u for t,u in zip(times[1:],times)]
        if any(s["mains"]=="0" for s in points):
            label="battery_observed"
        elif not points:
            label="unknown"
        elif max(gaps)>3:
            label="partial"
        else:
            label="mains_sampled"
        return dict(run_id=r["run_id"],coverage=label,samples=len(points),
                    max_gap_s=round(max(gaps),3),peak_sampled_c=max(temps,default=None))
    def group(rows):
        windows=[window(r) for r in rows]
        delta=[float(r["throttle_window_ms"]) for r in rows if r["throttle_window_ms"]]
        temps=[s["peak_sampled_c"] for s in windows if s.get("peak_sampled_c") is not None]
        return dict(attempts=len(rows),coverage=dict(Counter(s["coverage"] for s in windows)),
                    max_sampled_c=max(temps,default=None),throttle_readings=len(delta),
                    throttle_increases=sum(x>0 for x in delta),
                    median_throttle_delta_ms=statistics.median(delta) if delta else None,
                    runs_needing_context=[s for s in windows if s["coverage"]!="mains_sampled"])
    return dict(interval_s=2,available_samples=len(records),
                scope="The host log observes conditions periodically. Package joules come exclusively from the per-application RAPL traces. Throttle increments span the runner checks.",
                phases={p:group([r for r in runs if r["phase"]==p]) for p in sorted({r["phase"] for r in runs})})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    if parser.parse_args().record:
        try:
            record()
        except KeyboardInterrupt:
            print("Observer ended")
    else:
        print(json.dumps(summarize(),indent=2))
