"""I/O bindings around the actual FGCS adaptive loop. Run only in .venv-fgcs."""
import asyncio
import json
import random
import sys
from pathlib import Path
import numpy as np
from framework.proposed import adaptive_optimization_framework as framework
from framework.proposed.bayesian_optimization.acquisition_function import CandidateSpaceGlobal
from framework.proposed.workload_characterization.workload import WorkloadCharacterized
from runners.optimization_models import garralda_opt_model_runner as published

folder = Path(sys.argv[1])
inputs = json.loads((folder/"inputs.json").read_text())
random.seed(inputs["seed"])
np.random.seed(inputs["seed"])
target = [WorkloadCharacterized.model_validate(row) for row in inputs["observed"]]
source = [WorkloadCharacterized.model_validate(row) for row in inputs["source"]]
cursor = 0


# The published workload accepts fractional seconds, but both reporting models
# require integers. Keep the observed precision in the local JSON replay only.
class LocalTarget(framework.TargetWorkloadOptimization):
    execution_time: float


class LocalMetrics(framework.EvaluationOptimizationMetrics):
    execution_time: float
    target_workload: LocalTarget


framework.TargetWorkloadOptimization = LocalTarget
framework.EvaluationOptimizationMetrics = LocalMetrics


class StopBeforeSubmission(Exception):
    pass


class Repository:
    def __init__(self, **kwargs):
        pass

    def get_characterized_workloads(self,**filters):
        if any(x.app_benchmark_workload == target[0].app_benchmark_workload for x in source):
            raise ValueError("Target template is present in source history")
        return source

    def get_characterized_workload(self,workload_id):
        if workload_id != target[0].id:
            raise ValueError(workload_id)
        return target[0].model_copy(deep=True)

    def save_optimized_workload_into_mongo(self,record):
        with (folder/"replay.jsonl").open("a") as f:
            print(record.model_dump_json(), file=f)


def discrete_grid(self,seed=None):
    # The native five-dimensional control pool maps to seven FGCS fields.
    # AQE is held off (absent from the published parameter vector).
    # In this study at least 24 AQE-off points fit the minimum admissible
    # memory, before removing up to nine observations. Upstream's guard for
    # an empty inclusion band selects eight neighbours.
    if len(inputs["candidates"][cursor]) < 8:
        raise ValueError("FGCS requires at least eight feasible candidates")
    print("ADAPTER using the prefiltered discrete BD-08 pool in place of the Sobol generator")
    return np.asarray([[1,1,c,n,m,p,1] for n,c,m,p,a in inputs["candidates"][cursor] if not a],dtype=int)


async def ask(**kwargs):
    global cursor
    params = kwargs["parameters"]
    c = [params.executor_instances,params.executor_cores,params.executor_memory,
         params.sql_shuffle_partitions,False]
    if c not in inputs["candidates"][cursor]:
        raise ValueError("Unapproved proposal")
    if cursor + 1 == len(target):
        (folder/"suggestion.json").write_text(json.dumps(dict(controls=c,author_fields=params.model_dump()),indent=2))
        print("Requested next local evaluation",c)
        raise StopBeforeSubmission
    cursor+=1
    seen=target[cursor].environment
    expected=[seen.executor_instances,seen.executor_cores,seen.executor_memory_gb,seen.sql_shuffle_partitions,False]
    if c!=expected:
        raise ValueError(f"Replay diverged: expected {expected}, got {c}")
    print("Replaying real observation",target[cursor].id)
    return target[cursor].model_copy(deep=True)


published.WorkloadRepository = Repository
framework.WorkloadRepository = Repository
framework.run_once_workload_hibench = ask
CandidateSpaceGlobal.sobol_generate_candidates = discrete_grid
config=dict(app_benchmark_group_id="bd08_train",framework="fgcs-laptop-adapter",
            experiment_id=target[0].id,collection_historical_dataset="training",
            collection_save_results="replay",workload_target_type=target[0].app_benchmark_workload,
            enable_update_real_executions=True,beta=1,alpha=1,adaptive_alpha_lcb=False,tolerance_perc=3)
try:
    asyncio.run(published.main(workload_id=target[0].id,budget=len(target),best_lhs_time=target[0].time_execution,
                bounds=[(1,1,1),(1,1,1),(1,4,1),(1,3,1),(1,3,1),(8,200,1),(1,1,1)],config=config))
except StopBeforeSubmission:
    print("Suggestion obtained, no Spark or SSH call made by adapter")
else:
    raise RuntimeError("Original adaptive loop returned without a proposal")
