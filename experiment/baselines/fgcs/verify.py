"""Compare authors' current historical runner with the archived Ridge/Nucleus block."""
from pathlib import Path
import hashlib
import re
import json
import sys

root=Path(__file__).resolve().parents[2]
evidence=Path(sys.argv[1]) if len(sys.argv)>1 else root/"evidence/m4"
archive=root/"external/fgcs/resources/experiment_results/performance_model/garralda_perf_model_result_N.txt"
observed=evidence/"historical.log"
raw=observed.read_text()
original=archive.read_text()
if "Traceback" in raw or "# samples: 800" not in raw or "# unique workloads: 20" not in raw:
    raise RuntimeError("Incomplete upstream result")
start=original.index("RIDGE regression model (alpha=2.0")
expected=original[start:].split("LOGOCV (macro mean",1)[0]
def lines(block):
    return [s.strip() for s in block.splitlines() if s.startswith("[LOGOCV] Grupo fuera:")][:20]
def pooled(block):
    return [s.strip() for s in block.split("LOGOCV (micro/pooled over all left-out groups):",1)[1].strip().splitlines()[:2]]
matches=lines(raw)==lines(expected) and len(lines(raw))==20 and pooled(raw)==pooled(expected)
result=dict(all_twenty_groups_and_pooled_metrics_match=matches,archive=str(archive.relative_to(root)),
            settings="Ridge alpha=2.0, Nucleus, beta=1",pooled=pooled(raw),
            sha256=hashlib.sha256(observed.read_bytes()).hexdigest())
print(result)
if not matches:
    raise SystemExit("Historical output differs from archived Ridge block")
record=evidence/"comparison.json"
if record.is_file():
    if json.loads(record.read_text())!=result:
        raise SystemExit("Stored comparison does not match its historical log")
else:
    with record.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
