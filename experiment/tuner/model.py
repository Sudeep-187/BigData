"""CPU GraphSAGE + configuration MLP with training-only preprocessing."""
from copy import deepcopy
from collections import Counter
from dataclasses import asdict
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import SAGEConv, global_mean_pool

from .common import CFG, CLUSTER, ROOT, RESULTS, key, save, digest, read, utc
from .resources import Config, cost, feasible
from .plan import read_plan
from .metrics import nondominated
from .dataset import check_coverage, examples

NUMERIC_NODE = ["depth","log1p(rows)","log1p(bytes)","missing_rows","missing_bytes"]
EXTRA = ["executors","cores","memory","log_partitions","aqe","log_input_bytes","tables",
         "worker_cores","worker_heap_gib","driver_gib"]


def scaler(xs):
    a = np.array(xs,dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Training features must be finite")
    mean = a.mean(axis=0)
    std = a.std(axis=0)
    return dict(mean=mean.tolist(), scale=np.where(std>1e-7,std,1.0).tolist())


def normalize(xs, s):
    return torch.tensor((np.asarray(xs,dtype=np.float64)-s["mean"])/s["scale"],dtype=torch.float32)


def feature(node):
    return [node["depth"], math.log1p(node["rows"] or 0), math.log1p(node["bytes"] or 0),
            int(node["rows"] is None), int(node["bytes"] is None)]


def token(node):
    return node["op"] + ("/"+node["join"] if node["join"] else "")


def extra(c, log_input, n_tables):
    return [c.n, c.c, c.m, math.log2(c.p), int(c.a), log_input, n_tables,
            CLUSTER["cores"], CLUSTER["heap_gib"], CLUSTER["driver_gib"]]


def preprocess(train, graphs):
    if not train:
        raise ValueError("No training rows")
    templates = sorted({x.template for x in train})
    nodes = [node for name in templates for node in graphs[name]["nodes"]]
    vocab = ["<UNK>"] + sorted(set(map(token,nodes)))
    return dict(vocab=vocab, node=scaler([feature(n) for n in nodes]),
                extra=scaler([extra(x.config,x.log_bytes_input,x.n_tables) for x in train]),
                target=scaler(np.log(np.array([x.targets for x in train]))),
                node_features=NUMERIC_NODE, extra_features=EXTRA)


def graph_tensor(graph, prep):
    vocab = {word:i for i,word in enumerate(prep["vocab"])}
    nums = normalize([feature(n) for n in graph["nodes"]],prep["node"])
    ids = torch.tensor([vocab.get(token(n),0) for n in graph["nodes"]])
    x = torch.cat([F.one_hot(ids,len(vocab)).float(),nums],dim=1)
    edges = torch.tensor(graph["edges"],dtype=torch.long).reshape(-1,2).t().contiguous()
    return Data(x=x,edge_index=edges)


class PlanNetwork(nn.Module):
    def __init__(self,input_dim,outputs):
        super().__init__()
        self.conv1 = SAGEConv(input_dim,64)
        self.conv2 = SAGEConv(64,64)
        self.head = nn.Sequential(nn.Linear(64+len(EXTRA),64),nn.ReLU(),
                                  nn.Linear(64,32),nn.ReLU(),nn.Linear(32,outputs))

    def encode(self,graph):
        h = F.relu(self.conv1(graph.x,graph.edge_index))
        h = F.relu(self.conv2(h,graph.edge_index))
        return global_mean_pool(h,graph.batch)

    def forward(self,graph,metadata,indices):
        return self.head(torch.cat([self.encode(graph)[indices],metadata],dim=1))


def arrays(rows, prep, index):
    meta = normalize([extra(r.config,r.log_bytes_input,r.n_tables) for r in rows],prep["extra"])
    target = normalize(np.log([r.targets for r in rows]),prep["target"])
    return meta, target, torch.tensor([index[r.template] for r in rows])


def inverse(scaled, prep):
    a = scaled.detach().cpu().double().numpy()
    pred = np.exp(a * prep["target"]["scale"] + prep["target"]["mean"])
    if not np.isfinite(pred).all() or (pred<=0).any():
        raise ValueError("Invalid predicted objective")
    return pred


def errors(pred, rows, labels):
    y = np.array([r.targets for r in rows])
    error = pred-y
    return {label:{"mae":float(np.abs(error[:,i]).mean()),"rmse":float(np.sqrt((error[:,i]**2).mean()))}
            for i,label in enumerate(labels)}


def operator_baseline(train, validation, graphs, prep):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    counts = {k:Counter(map(token,g["nodes"])) for k,g in graphs.items()}
    def inputs(rows):
        return [[counts[r.template][v] for v in prep["vocab"]]
                + extra(r.config,r.log_bytes_input,r.n_tables) for r in rows]
    model = make_pipeline(StandardScaler(),Ridge(alpha=2.))
    model.fit(inputs(train),np.log([e.targets for e in train]))
    return np.exp(model.predict(inputs(validation))).reshape(len(validation),-1)


def train_model(train, validation, graphs, m, folder, *, runtime_only, config=None, seed=None):
    """No test graph and no validation row can enter fit or preprocessing."""
    check_coverage(train, validation, m)
    labels = ["runtime_s"] if runtime_only else ["runtime_s","energy_j"]
    if any(len(x.targets)!=len(labels) or min(x.targets)<=0 for x in train+validation):
        raise ValueError("Expected complete, strictly positive targets")
    cfg = config or CFG["training"]
    seed = CFG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    prep = preprocess(train,graphs)
    def make_batch(rows):
        names = sorted({x.template for x in rows})
        idx = {k:i for i,k in enumerate(names)}
        b = Batch.from_data_list([graph_tensor(graphs[k],prep) for k in names])
        return b,arrays(rows,prep,idx)
    tr_graph, (tr_x,tr_y,tr_i) = make_batch(train)
    va_graph, (va_x,va_y,va_i) = make_batch(validation)
    model = PlanNetwork(tr_graph.num_node_features,len(labels))
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"],weight_decay=0.0001)
    loss = nn.HuberLoss()
    best, step, curves, weights = math.inf,0,[],None
    for epoch in range(1,cfg["epochs"]+1):
        total = 0.
        model.train()
        for ix in torch.randperm(len(train)).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            pred = model(tr_graph,tr_x[ix],tr_i[ix])
            objective = loss(pred,tr_y[ix])
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total += objective.item()*len(ix)
        model.eval()
        with torch.no_grad():
            evaluation = float(loss(model(va_graph,va_x,va_i),va_y))
        curves.append(dict(epoch=epoch,train=total/len(train),validation=evaluation))
        if evaluation < best - 1e-6:
            best,step,weights = evaluation,epoch,deepcopy(model.state_dict())
        elif epoch-step>=cfg["patience"]:
            break
    if weights is None:
        raise ValueError("No finite validation checkpoint")
    model.load_state_dict(weights)
    with torch.no_grad():
        pred = inverse(model(va_graph,va_x,va_i),prep)
    count_pred = operator_baseline(train,validation,graphs,prep)
    report = dict(labels=labels, runtime_only=runtime_only, seed=seed, best_epoch=step, validation_loss=best,
                  train_rows=len(train), validation_rows=len(validation), split_id=m["split_id"],
                  version=m["version"], train_templates=sorted({x.template for x in train}),
                  validation_templates=sorted({x.template for x in validation}),
                  train_runs=[x.run_id for x in train], validation_runs=[x.run_id for x in validation],
                  graph_sage=errors(pred,validation,labels), operator_ridge=errors(count_pred,validation,labels),
                  elapsed_s=time.monotonic()-start, created=utc(), config=cfg, limits=CLUSTER,
                  pricing=CFG["tariff"], hidden=64, node_dim=tr_graph.num_node_features)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder / "model.pt").exists():
        raise FileExistsError("Refusing to overwrite a frozen checkpoint")
    save(folder/"validation.json", [dict(template=r.template,config=list(r.config),run_id=r.run_id,
         actual=list(r.targets), predicted=pred[i].tolist(), operator_counts=count_pred[i].tolist())
         for i,r in enumerate(validation)])
    save(folder/"curves.json",curves)
    save(folder/"preprocessing.json",prep)
    torch.save(dict(weights=weights, report=report, prep=prep),folder/"model.pt")
    report["checkpoint_sha256"] = digest(folder/"model.pt")
    save(folder/"metrics.json",report)
    return report


def load_model(folder, m, *, runtime_only):
    torch.set_num_threads(1)
    info = read(folder/"metrics.json")
    if info["checkpoint_sha256"] != digest(folder/"model.pt"):
        raise ValueError("Corrupt model")
    saved = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
    rep = saved["report"]
    if rep != {k:v for k,v in info.items() if k!="checkpoint_sha256"}:
        raise ValueError("Model metadata mismatch")
    if (rep["runtime_only"]!=runtime_only or rep["version"]!=m["version"] or rep["split_id"]!=m["split_id"]
            or rep["limits"]!=CLUSTER or rep["pricing"]!=CFG["tariff"]):
        raise ValueError("Checkpoint not compatible with the study")
    model = PlanNetwork(rep["node_dim"],len(rep["labels"]))
    model.load_state_dict(saved["weights"])
    return model.eval(),saved["prep"]


@torch.no_grad()
def predict_pool(model, prep, graph, workload, pool):
    if not pool or any(c.rejection() for c in pool):
        raise ValueError("Empty or infeasible prediction pool")
    batch = Batch.from_data_list([graph_tensor(graph,prep)])
    embedding = model.encode(batch)
    meta = normalize([extra(c, math.log1p(workload["input_bytes"]),len(workload["tables"])) for c in pool], prep["extra"])
    pred = inverse(model.head(torch.cat([embedding.expand(len(pool),-1),meta],dim=1)),prep)
    objectives = [[float(y[0]),cost(c,float(y[0])),*map(float,y[1:])] for c,y in zip(pool,pred)]
    return embedding[0].tolist(),objectives


def rank(pool, objectives):
    front = nondominated(objectives)
    a = np.array(objectives)
    lo, hi = a.min(axis=0), a.max(axis=0)
    distance = np.linalg.norm((a-lo)/np.where(hi>lo,hi-lo,1),axis=1)
    by_score = sorted(range(len(pool)),key=lambda i:(float(distance[i]),tuple(pool[i])))
    chosen = next(i for i in by_score if i in front)
    return chosen, front, distance.tolist()


def recommend(folder, m, name, pool, *, runtime_only=False):
    plan, graph = read_plan(m,name)
    return recommend_graph(folder, m, name, pool, plan, graph, runtime_only=runtime_only)


def recommend_graph(folder, m, name, pool, plan, graph, *, runtime_only=False):
    then = time.monotonic()
    model, prep = load_model(folder,m,runtime_only=runtime_only)
    embedding,pred = predict_pool(model,prep,graph,m["workloads"][name],pool)
    i, front, distances = rank(pool,pred)
    return dict(template=name, version=m["version"], split_id=m["split_id"], decision_time=utc(),
                graph_id=plan["graph_id"], embedding=embedding, inference_s=time.monotonic()-then,
                checkpoint_sha256=digest(folder/"model.pt"), runtime_only=runtime_only,
                objectives=["runtime_s","cost_usd"] if runtime_only else ["runtime_s","cost_usd","energy_j"],
                predictions=[dict(config=list(c),predicted=y,front=j in front,distance=distances[j])
                             for j,(c,y) in enumerate(zip(pool,pred))], initial=list(pool[i]),
                predicted=pred[i], rule="minimum Euclidean distance to pool ideal on normalized predicted front, then lexicographic controls")


def fit(runtime_only=False):
    from benchmarks.generate import verify
    from .ledger import Ledger
    m = verify()
    train, validation, graphs = examples(Ledger().rows(),m,runtime_only=runtime_only)
    kind = "runtime" if runtime_only else "measured"
    ck = key([CFG, [x.run_id for x in train+validation], digest(Path(__file__))])
    folder = RESULTS / "models" / kind / ck
    if not (folder/"metrics.json").exists():
        train_model(train,validation,graphs,m,folder,runtime_only=runtime_only)
    example_name = read(ROOT/"config/splits.json")["validation"][0]
    recommendation = recommend(folder,m,example_name,feasible(),runtime_only=runtime_only)
    save(folder/"example.json",recommendation)
    save(folder.parent/"latest.json",dict(id=ck))
    info = read(folder/"metrics.json")
    print("Reloaded",folder)
    print({k:info[k] for k in ["train_rows","validation_rows","graph_sage","operator_ridge","best_epoch"]})
    print("Validation recommendation",example_name,recommendation["initial"],recommendation["predicted"])
    return folder
