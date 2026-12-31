"""Single reproducible entry point. Help and status don't launch applications."""
import argparse
import json
import subprocess
import sys
from .common import CFG, RESULTS, ROOT, save, read, utc
from .ledger import Ledger, Halt, serial_lock


def main():
    parser=argparse.ArgumentParser(prog="./bd08", description="BD-08 standalone Spark tuning",
        epilog="Also available through the launcher: verify, setup, test, dashboard.")
    commands=parser.add_subparsers(dest="action",required=True)
    cluster_cmd=commands.add_parser("cluster",help="Private master and one worker")
    cluster_cmd.add_argument("operation",choices=["start","status","stop"])
    for name, desc in {
        "energy":"Read two real package samples and check their delta",
        "smoke":"Run the standalone Scala shell and PySpark checks",
        "data":"Generate or verify three benchmark families",
        "capacity":"Separate larger-input check on three TPC-H training queries only",
        "baseline":"Re-run the historical FGCS model and capture its first suggestion",
        "plans":"Save or verify the fixed pre-action Spark plans",
        "pilot":"Run five development checks, then estimate offline costs",
        "diagnostic":"Separate timing-only collection, never uses the test templates",
        "collect":"Collect paired runtime and RAPL measurements on train and validation",
        "train":"Fit the prediction model and verify a reload",
        "recommend":"Write a pre-execution ranking for one workload without submitting it",
        "preview":"Save timing-only predictions on the four held-out plans without running Spark",
        "development":"Run counted optimizer integrations on a development template",
        "evaluate":"Run all methods on the frozen test templates, requires real RAPL",
        "export":"Rebuild audit tables, curves and fronts from the ledger",
        "status":"Report coverage and reader availability",
        "recover":"Conservatively close abandoned reservations after a crash",
        "audit":"Verify raw run links, metrics, energy traces and trial budgets",
        "full":"Resume the entire measured study through evaluation and export",
    }.items():
        cmd=commands.add_parser(name,help=desc)
        if name in {"train","recommend","development"}:
            cmd.add_argument("--runtime-only",action="store_true",help="Use isolated timing diagnostics")
        if name=="development":
            cmd.add_argument("--baselines",action="store_true",
                             help="Verify measured defaults, FGCS and runtime BO on training query TPC-H Q3")
        if name in {"diagnostic","collect"}:
            cmd.add_argument("--rounds",type=int,choices=range(1,CFG["training"]["per_template"]+1),
                             help="Complete through this many configuration rounds, resuming previous work")
        if name=="recommend":
            cmd.add_argument("workload",help="Template ID from config/splits.json")
    args=parser.parse_args()
    action=args.action
    from . import cluster
    from .common import CAPACITY
    if CAPACITY != (action=="capacity"):
        raise Halt("Use the ./bd08 launcher for the selected experiment.")
    if action=="capacity":
        from benchmarks.capacity import run
        run()
        return
    if action=="cluster":
        result={"start":cluster.start,"stop":cluster.stop,"status":cluster.ready}[args.operation]()
        if result:
            print(result["url"],"alive workers",result["aliveworkers"],"active applications",len(result["activeapps"]))
        return
    if action=="energy":
        from .energy import check
        report=check()
        save(ROOT/"evidence/m1"/("counter-"+utc().replace(":","-")+".json"),report)
        print(json.dumps(report,indent=2))
        return
    if action=="smoke":
        cluster.smoke()
    if action=="status":
        from .reporting import print_status
        print_status()
    if action=="recover":
        with serial_lock():
            cluster.ready(idle=True)
            Ledger().recover()
    if action=="full":
        # Check both physical prerequisites before creating sessions or starting a worker.
        from .thermal import require_mains
        from .energy import Package
        require_mains()
        Package().sample()
        cluster.start()
        if not any((ROOT/"evidence/m2").glob("*/completed.json")):
            cluster.smoke()
    if action in ("data","full"):
        from benchmarks.generate import generate
        generate()
    if action=="baseline" or (action=="full" and not (ROOT/"evidence/m4/comparison.json").exists()):
        replay_baseline()
    if action in ("plans","full"):
        from .planning import prepare_plans
        prepare_plans()
    if action in ("pilot","full"):
        from .pilot import pilot
        pilot()
    if action in ("collect","diagnostic","full"):
        from .offline import collect
        collect(runtime_only=action=="diagnostic",rounds=getattr(args,"rounds",None))
    if action in ("train","full"):
        from .model import fit
        fit(runtime_only=getattr(args,"runtime_only",False))
    if action=="preview":
        from .preview import preview
        preview()
    if action=="recommend":
        from benchmarks.generate import verify
        from .model import recommend
        from .online import latest_model
        from .resources import feasible, available_gib
        m=verify()
        if args.workload not in m["workloads"]:
            raise ValueError("Workload is not in the input manifest")
        prediction=recommend(latest_model(args.runtime_only),m,args.workload,feasible(available_gib()),runtime_only=args.runtime_only)
        path=RESULTS/"rankings"/(args.workload+"-"+utc().replace(":","-")+".json")
        save(path,prediction,exclusive=True)
        print("No execution. Predicted",prediction["objectives"], prediction["predicted"],
              "at",prediction["initial"],path)
    if action in ("development","full"):
        from .online import evaluate
        evaluate(development=True,runtime_only=getattr(args,"runtime_only",False),
                 baseline_check=getattr(args,"baselines",False))
    if action in ("evaluate","full"):
        from .online import evaluate
        evaluate()
    if action in ("export","full"):
        from .reporting import export
        export()
    if action in ("audit","full"):
        from .audit import audit
        audit()


def replay_baseline():
    root=ROOT/"evidence/m4"
    root.mkdir(parents=True,exist_ok=True)
    script=["bash","baselines/fgcs/run.sh"]
    rerun=root/"reruns"/utc().replace(":","-")
    rerun.mkdir(parents=True)
    for mode in ("original","prepare","historical","proposal"):
        target=rerun/(mode+".log")
        with target.open("x") as fh:
            subprocess.run(script+[mode],stdout=fh,stderr=subprocess.STDOUT,check=True,timeout=600)
    subprocess.run([sys.executable,"baselines/fgcs/verify.py",str(rerun)],check=True)
    # Publish the first successful comparison last. Full uses it as the resume marker.
    if "PROPOSAL_ONLY" not in (rerun/"proposal.log").read_text():
        raise Halt("Original optimizer stopped without a captured proposal")
    for name in ("historical.log", "proposal.log"):
        if not (root/name).exists():
            with (root/name).open("xb") as destination:
                destination.write((rerun/name).read_bytes())
    if not (root/"comparison.json").is_file():
        # The canonical log may predate this rerun. Verify the log actually being published.
        subprocess.run([sys.executable,"baselines/fgcs/verify.py",str(root)],check=True)


if __name__=="__main__":
    try:
        main()
    except (Halt,PermissionError,FileNotFoundError,ConnectionError,ValueError) as exc:
        print("BLOCKED",exc,file=sys.stderr)
        sys.exit(2)
