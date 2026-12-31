"""Plot only observed outcomes and clearly identified validation predictions."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .views import GRID, GREEN, BLUE, AMBER, INK, PALETTE, title, NAMES


def offline_chart(frame):
    ordered = frame.groupby("template").runtime_s.median().sort_values().index
    fig=go.Figure()
    palette={"tpch":BLUE,"tpcds":GREEN,"hibench":AMBER}
    for family,label in (("tpch","TPC-H"),("tpcds","TPC-DS"),("hibench","HiBench")):
        block=frame.loc[frame.family==family]
        if block.empty:
            continue
        fig.add_trace(go.Box(y=block.template.map(title),x=block.runtime_s,orientation="h",
                         name=label,line_color=palette[family],marker_size=4,boxpoints="all",
                         jitter=.30,pointpos=0,customdata=block[["attempt","n","c","m","p","a"]],
                         hovertemplate="%{y} · run %{customdata[0]}<br>%{x:.3f} s<br>"+
                             "%{customdata[1]} × %{customdata[2]} cores, %{customdata[3]} GiB each"+
                             "<br>%{customdata[4]} partitions · AQE %{customdata[5]}<extra></extra>"))
    fig.update_yaxes(categoryorder="array",categoryarray=[title(t) for t in ordered])
    fig.update_xaxes(title_text="Submission to completion (s)",rangemode="tozero",gridcolor=GRID)
    fig.update_layout(template="plotly_white",height=max(300,100+32*len(ordered)),legend_orientation="h",
                      margin=dict(l=10,r=16,t=8,b=12),font=dict(color=INK,size=13))
    return fig


def forecast_chart(preview):
    """Time vs tariff cost, predicted from the plan before an execution."""
    fig = go.Figure()
    for label, color, size, key in (("Other candidates", "#9CB0B6", 6, "rest"),
                                    ("Predicted front", BLUE, 10, "front"),
                                    ("Selected", GREEN, 15, "initial")):
        values = [p for p in preview["predictions"]
                  if ("initial" if p["config"] == preview["initial"] else "front" if p["front"] else "rest") == key]
        if not values:
            continue
        fig.add_trace(go.Scatter(
            x=[p["predicted"][0] for p in values], y=[p["predicted"][1] for p in values],
            mode="markers", name=label, customdata=[p["config"] for p in values],
            marker=dict(color=color, size=size, symbol="diamond" if key=="initial" else "circle"),
            hovertemplate=("%{x:.2f} s predicted, USD %{y:.6f}<br>%{customdata[0]} executors, "
                           "%{customdata[1]} cores each<br>%{customdata[2]} GiB each, %{customdata[3]} partitions"
                           "<br>AQE %{customdata[4]}<extra>" + label + "</extra>")))
    fig.update_xaxes(title="Predicted runtime (s)", gridcolor=GRID)
    fig.update_yaxes(title="Predicted cost (USD)", tickformat=".6f", gridcolor=GRID)
    fig.update_layout(template="plotly_white", height=390, legend_orientation="h",
                      margin=dict(t=15,b=15,l=15,r=15),font=dict(color=INK,size=13))
    return fig


def development_frame(trials):
    df=pd.DataFrame([r for r in trials if r["phase"]=="development" and not r["energy_required"]
                     and r["status"]!="pending"])
    if df.empty:
        return df
    df=df.sort_values(["session","attempt"]).copy()
    df["Timing method"]=df.method.map(NAMES)
    df["Correct time (s)"]=df.runtime_s.where(df.correct_timing)
    df["Best so far (s)"]=df.groupby("session")["Correct time (s)"].cummin()
    df["Best so far (s)"]=df.groupby("session")["Best so far (s)"].ffill()
    return df


def development_chart(df):
    figure=px.line(df,x="attempt",y="Best so far (s)",color="Timing method",line_group="session",
                   markers=True,labels={"attempt":"Submission number"},color_discrete_sequence=PALETTE,
                   hover_data=["status","template","method","seed","cost_usd"])
    figure.update_xaxes(dtick=1)
    figure.update_layout(legend_orientation="h",margin=dict(t=20,b=30),height=345)
    return figure


def validation_frame(records,labels):
    return pd.DataFrame([{"Workload":title(row["template"]),"Run":row["run_id"],
                          "Objective":label,"Measured":row["actual"][j],
                          "GraphSAGE":row["predicted"][j],"Operator counts":row["operator_counts"][j]}
                         for row in records for j,label in enumerate(labels)])


def prediction_chart(frame,objective):
    df=frame.loc[frame.Objective==objective]
    units={"runtime_s":"s","energy_j":"J"}[objective]
    fig=go.Figure()
    lower=min(df[c].min() for c in ("Measured","GraphSAGE","Operator counts"))*.96
    upper=max(df[c].max() for c in ("Measured","GraphSAGE","Operator counts"))*1.04
    fig.add_shape(type="line",x0=lower,y0=lower,x1=upper,y1=upper,
                  line=dict(dash="dot",color="#728891",width=1.5),layer="below")
    for name,color,symbol in [("GraphSAGE",GREEN,"circle"),("Operator counts",BLUE,"diamond-open")]:
        fig.add_trace(go.Scatter(x=df.Measured,y=df[name],name=name,mode="markers",
                    marker=dict(color=color,symbol=symbol,size=10),text=df.Workload,
                    hovertemplate="%{text}<br>Measured %{x:.3f} "+units+"<br>Predicted %{y:.3f} "+units+
                                  "<extra>"+name+"</extra>"))
    fig.update_xaxes(title="Measured ("+units+")",range=[lower,upper],gridcolor=GRID)
    fig.update_yaxes(title="Predicted ("+units+")",range=[lower,upper],gridcolor=GRID)
    fig.update_layout(template="plotly_white",height=370,legend_orientation="h",margin=dict(t=10,b=16))
    return fig


def package_chart(meter):
    """Counter deltas only. Reject a trace that cannot reproduce its recorded total."""
    import math
    samples=meter["samples"]
    if (meter["domain"]!="package-0" or meter["unit"]!="microjoules" or meter.get("error")
            or len(samples)<2 or meter["range_uj"]<=0):
        raise ValueError("A complete CPU package trace is required")
    origin=samples[0]["mono_ns"]
    elapsed=[(s["mono_ns"]-origin)/1e9 for s in samples]
    energy=[0.]
    wraps=total=0
    for before,after in zip(samples,samples[1:]):
        if after["mono_ns"]<=before["mono_ns"]:
            raise ValueError("Package samples are out of sequence")
        change=after["uj"]-before["uj"]
        if change<0:
            wraps+=1
            change+=meter["range_uj"]
        total+=change
        energy.append(total/1e6)
    if wraps!=meter["wraps"] or not math.isclose(energy[-1],meter["energy_j"],abs_tol=1e-9):
        raise ValueError("Stored energy differs from raw measurements")
    fig=go.Figure(go.Scatter(x=elapsed,y=energy,mode="lines+markers",
                line=dict(width=2.5,color=GREEN),marker=dict(size=4),
                hovertemplate="%{x:.3f} s · %{y:.3f} J<extra>CPU package</extra>"))
    fig.update_xaxes(title="Time since first sample (s)",gridcolor=GRID,rangemode="tozero")
    fig.update_yaxes(title="Cumulative energy (J)",gridcolor=GRID,rangemode="tozero")
    fig.update_layout(template="plotly_white",height=270,margin=dict(l=8,r=14,t=12,b=8),
                      showlegend=False,font=dict(color=INK,size=13))
    return fig


def comparison_chart(rows, metric, label):
    """Stable method colors across all five charts, with points only at real attempts."""
    order=["full","no_gnn","runtime_bo","fgcs","random","default"]
    colors=[GREEN,BLUE,AMBER,"#7546A4","#9A355C","#53636E"]
    fig=go.Figure()
    for method,color in zip(order,colors):
        group=rows.loc[rows.method==method].sort_values("attempt")
        if group.empty or group[metric].isna().all():
            continue
        if group.session.nunique()!=1:
            raise ValueError("Select one workload and seed for the comparison")
        fig.add_trace(go.Scatter(x=group.attempt,y=group[metric],mode="lines+markers",
            name=NAMES[method],connectgaps=False,line=dict(color=color,width=3 if method=="full" else 1.8,
            dash="solid" if method in ("full","runtime_bo","random") else "dash"),
            marker=dict(symbol="diamond" if method=="default" else "circle",size=9 if method in ("full","default") else 6),
            hovertemplate="Attempt %{x}<br>"+label+" · %{y:.6g}<extra>"+NAMES[method]+"</extra>"))
    fig.update_xaxes(title_text="Counted attempt",dtick=1,range=[.7,max(int(rows.attempt.max()),1)+.3])
    fig.update_yaxes(title=label,gridcolor=GRID,zeroline=False)
    fig.update_layout(template="plotly_white",height=360,legend_orientation="h",hovermode="x unified",
                      font=dict(color=INK,size=13),margin=dict(l=5,r=18,t=16,b=10))
    return fig


def initial_chart(prediction):
    """Three predicted objectives in their own plot. No observed label enters these points."""
    if prediction.get("runtime_only") or prediction["objectives"]!=["runtime_s","cost_usd","energy_j"]:
        raise ValueError("Expected the paired forecast")
    fig=go.Figure()
    for key,label,colour,size in (("other","Other predictions","#98ADB3",3.5),
                                  ("front","Predicted front",BLUE,6),("initial","First choice",GREEN,10)):
        points=[p for p in prediction["predictions"] if (
            "initial" if p["config"]==prediction["initial"] else "front" if p["front"] else "other")==key]
        if not points:
            continue
        fig.add_trace(go.Scatter3d(x=[p["predicted"][0] for p in points],
            y=[p["predicted"][1] for p in points],z=[p["predicted"][2] for p in points],
            customdata=[p["config"] for p in points],name=label,mode="markers",
            marker=dict(size=size,color=colour,symbol="diamond" if key=="initial" else "circle",
                        opacity=.5 if key=="other" else 1),
            hovertemplate=("%{x:.2f} s · USD %{y:.6f} · %{z:.1f} J<br>%{customdata[0]} executors · "
                           "%{customdata[1]} cores each · %{customdata[2]} GiB each<br>"
                           "%{customdata[3]} partitions · AQE %{customdata[4]}<extra>"+label+"</extra>")))
    fig.update_layout(template="plotly_white",height=425,legend_orientation="h",
                      margin=dict(l=8,r=8,b=8,t=8),font=dict(color=INK,size=13),
                      scene=dict(xaxis_title="Predicted time (s)",yaxis_title="Predicted USD",
                                 zaxis_title="Predicted energy (J)"))
    return fig
