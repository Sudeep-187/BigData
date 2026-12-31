"""Stop the published optimization runner at its first request for a remote execution."""
import runpy
from pathlib import Path
from framework.proposed import adaptive_optimization_framework as framework


class ProposalObserved(Exception):
    pass


async def observe(**request):
    print("PROPOSAL_ONLY", request["parameters"].model_dump())
    raise ProposalObserved


framework.run_once_workload_hibench = observe
script = Path(__file__).resolve().parents[2] / "work/fgcs/src_resources/runners/optimization_models/garralda_opt_model_runner.py"
try:
    runpy.run_path(str(script), run_name="__main__")
except ProposalObserved:
    print("Original suggestion captured. No remote job was submitted.")
else:
    raise RuntimeError("No configuration was proposed")
