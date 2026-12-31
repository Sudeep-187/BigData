"""Read-only views. These functions never call a tuner or execute a Spark query."""
import json
import sqlite3
from collections import defaultdict
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tuner.common import RESULTS, ROOT, read
from tuner.reporting import flatten
from tuner.metrics import summarize_evaluation, roles

INK="#152F3B"
GREEN="#00776B"
BLUE="#315CB5"
AMBER="#B65B21"
MUTED="#597079"
GRID="#DCE4E4"
PALETTE=[GREEN,BLUE,AMBER,"#7546A4","#9A355C","#587340"]
NAMES={"default":"Spark defaults","random":"Random search","runtime_bo":"Runtime BO",
       "fgcs":"FGCS adapter","full":"GraphSAGE + BO","no_gnn":"BO without GNN",
       "maximin":"Offline design","development-check":"Pilot"}
LABELS={"pilot":"Pilot","runtime-training":"Timing · training","runtime-validation":"Timing · validation",
        "training":"Measured training","validation":"Measured validation","development":"Development sessions",
        "test":"Unseen evaluation"}


def load():
    db=RESULTS/"runs.sqlite"
    if not db.exists():
        return [],[],[]
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute("BEGIN")
        rows=[{**json.loads(r["decision"]), **(json.loads(r["outcome"]) if r["outcome"] else
              {"status":"pending","cost_usd":r["charged"]})} for r in conn.execute("select * from attempts order by rowid")]
        stops={r["session"] for r in conn.execute("select session from stops")}
        rejects=[dict(r) for r in conn.execute("select * from rejections")]
    return rows,stops,rejects


def title(name):
    family,index=name.split("-")
    if family=="hibench":
        return "HiBench · " + index.title()
    return ("TPC-H" if family=="tpch" else "TPC-DS")+" · Q"+index


def time_chart(df):
    columns=[("runtime_s","Runtime (s)",GREEN),("cost_usd","Modeled cost (USD)",BLUE)]
    if "energy_j" in df and df.energy_j.notna().any():
        columns.append(("energy_j","Package energy (J)",AMBER))
    fig=make_subplots(rows=len(columns),cols=1,shared_xaxes=True,vertical_spacing=.13)
    for i,(col,axis,color) in enumerate(columns,1):
        fig.add_trace(go.Scatter(x=df.attempt,y=df[col],mode="lines+markers",
                     line={"width":2.5,"color":color}, marker=dict(size=9,line=dict(width=1,color="#fff")),
                     customdata=df[["status","n","c","m","p","a"]], name=axis,connectgaps=False,
                     hovertemplate="Attempt %{x} · %{customdata[0]}<br>"+axis+" %{y:.6g}<br>"+
                         "%{customdata[1]} executors, %{customdata[2]} cores each<br>%{customdata[3]} GiB each · "+
                         "%{customdata[4]} partitions · AQE %{customdata[5]}<extra></extra>"),row=i,col=1)
        fig.update_yaxes(title=axis,gridcolor=GRID,zeroline=False,nticks=5,rangemode="tozero",row=i,col=1)
    fig.update_xaxes(title_text="Submission number",row=len(columns),col=1)
    fig.update_xaxes(dtick=1,showgrid=False,range=[.55,max(df.attempt)+.45])
    fig.update_layout(template="plotly_white",showlegend=False,height=200*len(columns),
                      margin=dict(l=8,r=14,t=12,b=10),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK,size=13))
    return fig


def chart3d(df):
    fig=go.Figure()
    for member,color,title in [(False,"#A1B4BC","Dominated"),(True,GREEN,"Non-dominated")]:
        rows=df[df.pareto==member]
        if rows.empty:
            continue
        fig.add_trace(go.Scatter3d(x=rows.runtime_s,y=rows.cost_usd,z=rows.energy_j,
            name=title,text=rows.attempt,mode="markers",marker=dict(size=8 if member else 5,color=color),
            hovertemplate="Trial %{text}<br>%{x:.2f} s<br>USD %{y:.6f}<br>%{z:.1f} J<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="Runtime (s)", yaxis_title="Cost (USD)",zaxis_title="Package energy (J)"),
                      height=470,margin=dict(l=0,r=0,t=10,b=0))
    return fig


def graph_dot(graph, compact):
    hidden={"WholeStageCodegen","InputAdapter","ColumnarToRow"} if compact else set()
    nodes=graph["nodes"]
    kept={i for i,n in enumerate(nodes) if n["op"] not in hidden}
    parents=defaultdict(list)
    for child,parent in graph["edges"]:
        parents[child].append(parent)
    def targets(i):
        for j in parents[i]:
            if j in kept:
                yield j
            else:
                yield from targets(j)
    lines=['digraph plan {','rankdir=BT; graph [bgcolor="transparent", nodesep=0.24, ranksep=0.25];',
           'node [fontname="sans-serif",shape=box,style="filled,rounded",fontcolor="#132E35",fontsize=12];',
           'edge [color="#73878D",arrowsize=0.6];']
    for i in sorted(kept):
        n=nodes[i]
        op=n["op"]
        fill=("#D5EFE8" if "Scan" in op else "#DCE6FF" if "Join" in op else "#FBE4D5" if "Exchange" in op
              else "#EAE1F7" if "Aggregate" in op else "#EAF0F2")
        label=op+(" · "+n["join"] if n["join"] else "")
        lines.append(f'n{i} [label={json.dumps(label)},fillcolor="{fill}",color="{fill}"];')
        lines.extend(f"n{i} -> n{parent};" for parent in sorted(set(targets(i))))
    return "\n".join(lines+["}"])


def baseline_folds():
    import re
    path=ROOT/"evidence/m4/historical.log"
    if not path.exists():
        return pd.DataFrame()
    matches=re.findall(r"Grupo fuera: (\w+) \| MAE=([\d.]+) RMSE=([\d.]+)",path.read_text())
    return pd.DataFrame([{"Group":k,"MAE (s)":float(a),"RMSE (s)":float(b)} for k,a,b in matches])
