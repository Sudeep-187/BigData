"""Sequential decisions. Every online observation belongs to the supplied session."""
import math
import random
import time
from .common import CFG
from .resources import Config, feasible, bounded_seconds
from .metrics import valid, vector, normalized


def coordinates(c):
    return [(c.n-1)/2,(c.c-1)/3,(c.m-1)/3,math.log(c.p/8)/math.log(25),float(c.a)]


def dist2(a,b):
    return sum((x-y)**2 for x,y in zip(coordinates(a),coordinates(b)))


def diverse(pool, tried, prediction):
    remaining = {tuple(row["config"]):row for row in prediction["predictions"]}
    pool = [c for c in pool if c in remaining]
    if not pool:
        raise ValueError("None of the frozen predictions is currently feasible")
    front = [c for c in pool if remaining[c]["front"]]
    eligible = front or sorted(pool, key=lambda c:(remaining[c]["distance"],c))[:max(3,len(pool)//5)]
    c = min(eligible,key=lambda c:(-min(dist2(c,t) for t in tried),remaining[c]["distance"],c))
    return c, {"reason":"maximin on remaining predicted front" if front else "predicted front exhausted, maximin in best quintile",
               "predicted":remaining[c]["predicted"],"front_size":len(front)}


def admissible(history, available, left, seconds, limits):
    if len({r["session"] for r in history}) > 1:
        raise ValueError("Sessions may not be combined")
    if any(r["status"]=="pending" for r in history):
        raise ValueError("A submission is still pending")
    tried = {Config(*r["config"]) for r in history}
    return [c for c in feasible(available) if c not in tried and
            bounded_seconds(c,left,seconds,limits) >= limits["deadline_s"]+2]


def as_maximization(row):
    return [-x for x in normalized(vector(row))]


def safety_weight(c,history):
    # Apply a smoothed local success probability only after observing a failure.
    if all(r["status"]=="ok" and not r.get("violations") for r in history):
        return 1.0
    prior, total = 1.,2.
    for r in history:
        weight = math.exp(-dist2(c,Config(*r["config"]))/0.32)
        prior += weight*int(r["status"]=="ok" and not r.get("violations"))
        total += weight
    return prior/total


def bayesian(pool,history,*,seed,left,limits,runtime_only=False,options=None):
    """Select exactly one candidate by scoring discrete points in bounded CPU batches."""
    import torch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
    if not pool or any(c.rejection() for c in pool):
        raise ValueError("Expected a non-empty feasible pool")
    if len({r["session"] for r in history}) != 1:
        raise ValueError("History must have exactly one session")
    options = options or CFG["online"]
    rows = [r for r in history if valid(r,not runtime_only)]
    if len(rows)<options["min_observations"]:
        raise ValueError("Insufficient valid observations")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    X = torch.tensor([coordinates(Config(*r["config"])) for r in rows],dtype=torch.double)
    scales = CFG["evaluation"]["normalization"]
    Y = torch.tensor([[-r["runtime_s"]/scales[0]] if runtime_only else as_maximization(r) for r in rows],
                     dtype=torch.double)
    gp = SingleTaskGP(X, Y, outcome_transform=Standardize(m=Y.shape[1]))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood,gp),
                     optimizer_kwargs={"options":{"maxiter":options["gp_maxiter"]}},max_attempts=2)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([options["samples"]]), seed=seed)
    constraints = [lambda y: -y[...,0] - limits["deadline_s"]/scales[0]]
    if runtime_only:
        acquisition = qLogNoisyExpectedImprovement(model=gp,X_baseline=X,sampler=sampler,
                                constraints=constraints,eta=0.01,prune_baseline=False)
    else:
        constraints.append(lambda y: -y[...,1] - left/scales[1])
        acquisition = qLogNoisyExpectedHypervolumeImprovement(
            model=gp, ref_point=[-v for v in CFG["evaluation"]["reference"]], X_baseline=X,
            sampler=sampler, constraints=constraints, eta=0.01, prune_baseline=False)
    test = torch.tensor([coordinates(c) for c in pool],dtype=torch.double)
    with torch.no_grad():
        scores = torch.cat([acquisition(batch.unsqueeze(-2)).reshape(-1)
                            for batch in test.split(options["scoring_batch"])])
        prior = torch.tensor([safety_weight(c,history) for c in pool],dtype=torch.double)
        scores += torch.log(prior)
        if len(scores)!=len(pool) or not torch.isfinite(scores).all():
            raise ArithmeticError("Invalid acquisition scores")
        i = int(scores.argmax())
        prediction = gp.posterior(test[i:i+1]).mean.reshape(-1).tolist()
    return pool[i],dict(reason="qLogNEI" if runtime_only else "qLogNEHVI", seed=seed,
                        observations=[r["run_id"] for r in rows], scored=len(pool), acq_log=float(scores[i]),
                        feasibility_weight=float(prior[i]), predicted=[-x*s for x,s in zip(prediction,scales)])


def choose(method,pool,history,seed,limits,left,*,prediction=None,options=None):
    if not pool:
        raise ValueError("No feasible trials")
    attempt = 1+len(history)
    if attempt>min(CFG["limits"]["attempts"],10):
        raise ValueError("Budget exhausted")
    if len({r["session"] for r in history})>1 or any(r.get("method",method)!=method for r in history):
        raise ValueError("Cross-session observations")
    tried = [Config(*r["config"]) for r in history]
    if set(tried) & set(pool):
        raise ValueError("Pool contains previous submissions")
    rng = random.Random(seed+attempt)
    if method == "default":
        c = Config(1,CFG["cluster"]["cores"],1,200,True)
        if history or c not in pool:
            raise ValueError("No safe default reference")
        return c,dict(reason="Spark defaults on the capped worker")
    if method=="random":
        return rng.choice(pool),dict(reason="uniform random without replacement")
    if method not in {"runtime_bo","full","no_gnn"}:
        raise ValueError("Unknown online method")
    if attempt<=3:
        if method=="full":
            if prediction is None or prediction["runtime_only"]:
                raise ValueError("The full method requires the measured graph model")
            if attempt==1:
                c = Config(*prediction["initial"])
                if c not in pool:
                    raise ValueError("Frozen initial configuration became infeasible")
                return c, dict(reason=prediction["rule"],predicted=prediction["predicted"],
                               checkpoint=prediction["checkpoint_sha256"])
            return diverse(pool,tried,prediction)
        if attempt==1:
            return rng.choice(pool),dict(reason="seeded random initialization")
        return min(pool,key=lambda c:(-min(dist2(c,t) for t in tried),c)),dict(reason="maximin initialization")
    single = method=="runtime_bo"
    count = sum(bool(valid(r,not single)) for r in history)
    if count>=CFG["online"]["min_observations"]:
        try:
            return bayesian(pool,history,seed=seed+attempt,left=left,limits=limits,
                            runtime_only=single,options=options)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            error = f"{type(exc).__name__}: {exc}"
    else:
        error = f"Only {count} valid observations"
    return min(pool,key=lambda c:(-safety_weight(c,history),c.heap,c.cores,c)),dict(
        reason="conservative fallback", cause=error, valid_observations=count)
