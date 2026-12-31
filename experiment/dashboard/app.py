"""Streamlit interface for BD-08. Run with ./bd08 dashboard."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from dashboard.views import (load, title, time_chart, chart3d, graph_dot, baseline_folds,
                             GREEN, BLUE, AMBER, LABELS, NAMES)
from dashboard.figures import (offline_chart, development_frame, development_chart,
                               validation_frame, prediction_chart, forecast_chart,
                               package_chart, comparison_chart, initial_chart)
from tuner.preview import current as current_preview
from tuner.common import CFG, RESULTS, DATA, read, key
from tuner.reporting import flatten
from tuner.metrics import roles, summarize_evaluation
from tuner.plan import read_plan, directory
from benchmarks.generate import manifest

st.set_page_config(page_title="Spark tuning lab · BD-08",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top: 2.35rem; padding-bottom: 3rem; max-width: 1500px}
h1 {font-size: 2.05rem !important; letter-spacing:-.045em; padding-top:.3rem !important;}
h2,h3 {letter-spacing:-.025em}
[data-testid=stMetric] {border-top: 2px solid #B2C8C6; padding:.55rem 0;}
[data-testid=stMetricValue] {font-variant-numeric: tabular-nums; font-size:1.65rem;}
[data-testid=stSidebar] {border-right:1px solid #DAE4DF}
.kicker {font-weight:700;font-size:.73rem;color:#00776B;letter-spacing:.14em}
.small {color:#526B75;font-size:.86rem;line-height:1.55}
</style>""",unsafe_allow_html=True)
st.sidebar.markdown('<div class="kicker">BD-08 &nbsp;/&nbsp; SPARK 3.5.10</div>',unsafe_allow_html=True)
st.sidebar.header("Spark tuning lab")
if not (DATA/"manifest.json").exists() or st.query_params.get("sample") == "1":
    from dashboard.sample import render
    render()
    st.stop()
m=manifest()
rows,stops,rejections=load()
trials=list(flatten(rows))
all_names=sorted(m["workloads"])
with st.sidebar:
    family=st.selectbox("Benchmark",["All families","TPC-H","TPC-DS","HiBench"])
    names=[name for name in all_names if family=="All families" or title(name).startswith(family+" ·")]
    evaluated=[r["template"] for r in rows if r["phase"]=="test" and r["method"]=="full"
               and r["status"]!="pending" and r["template"] in names]
    preferred=evaluated[0] if evaluated else "tpch-03" if "tpch-03" in names else names[0]
    name=st.selectbox("Workload",names,format_func=title,index=names.index(preferred))
    candidates=[r for r in rows if r["template"]==name]
    sessions=list(dict.fromkeys(r["session"] for r in candidates))
    def label(s):
        phase,_,method,seed=s.split("/")
        return LABELS.get(phase,phase)+" · "+NAMES.get(method,method)+" · "+seed
    first=next((i for i,s in enumerate(sessions) if s.split("/")[2]=="full"),len(sessions)-1)
    sid=st.selectbox("Session",sessions,format_func=label,index=first) if sessions else None
    if st.button("Refresh from ledger",use_container_width=True):
        st.rerun()
    st.divider()
    st.markdown("**Experiment coverage**")
    finished=[r for r in trials if r["status"]!="pending"]
    tested={r["template"] for r in finished if r["phase"]=="test"}
    n_train=sum(r["phase"]=="training" for r in finished)
    holdouts=sum(w["split"]=="test" for w in m["workloads"].values())
    st.caption(f"{len(finished)} completed attempts · {len(tested)} of {holdouts} unseen jobs submitted")
    paired=sum(r["eligible_3d"] for r in finished)
    st.caption(f"{paired} correct, safe runs with CPU package readings")
    expected=sum(w["split"]=="train" for w in m["workloads"].values())*CFG["training"]["per_template"]
    st.progress(min(n_train/expected,1.0),text=f"Paired study · {n_train} / {expected} training attempts")
    planned=holdouts*(1+(len(CFG["evaluation"]["methods"])-1)*CFG["limits"]["attempts"])*len(CFG["seeds"])
    n_test=sum(r["phase"]=="test" for r in finished)
    st.progress(min(n_test/planned,1.0),text=f"Evaluation · {n_test} / {planned} available attempts used")
    diagnostic=sum(r["phase"]=="runtime-training" for r in finished)
    if diagnostic:
        st.caption(f"Separate timing diagnostic · {diagnostic} training attempts")
    st.caption("One worker · 4 cores · 3 GiB heap · local only")
    if finished:
        st.download_button("Download all completed runs",pd.DataFrame(finished).to_csv(index=False),
                           "bd08-runs.csv","text/csv",use_container_width=True)
spec=m["workloads"][name]
flats=[r for r in trials if r["session"]==sid and r["status"]!="pending"]
shown=[r for r in rows if r["session"]==sid and r["status"]!="pending"]
df=pd.DataFrame(flats)
st.markdown(f'<div class="kicker">{spec["split"].upper()} &nbsp;/&nbsp; {len(spec["tables"])} TABLES &nbsp;/&nbsp; {spec["input_bytes"]/1e6:.1f} MB</div>',unsafe_allow_html=True)
st.title(title(name))
st.caption(label(sid) if sid else "Plan only · no recorded executions")
n_ok=sum(bool(r["correct_timing"]) for r in flats)
n_j=sum(r.get("energy_j") is not None for r in flats)
fastest=min((r["runtime_s"] for r in flats if r["correct_timing"]),default=None)
cols=st.columns(4)
cols[0].metric("Correct runs",f"{n_ok} / {len(flats)}")
cols[1].metric("Fastest correct run",f"{fastest:.2f} s" if fastest is not None else "—")
cols[2].metric("Modeled spend",f"\u0024{sum(r['cost_usd'] for r in flats):.5f}" if flats else "—")
cols[3].metric("Package readings",f"{n_j} / {len(flats)}" if flats else "—")
if any(r["session"]==sid and r["status"]=="pending" for r in rows):
    st.caption("One submission is pending. It will appear after the outcome is recorded.")
if flats and not n_j:
    st.info("No package energy is recorded for this session. Three-objective results are unavailable.")
if not sid and spec["split"]=="test":
    st.info("This template is held out. Viewing its pre-action plan consumes no submission.")
run_tab,plan_tab,front_tab,compare_tab,model_tab=st.tabs(["Trials","Physical plan","Pareto front","Comparisons","Model & sources"])
with run_tab:
    if df.empty:
        st.caption("Select the Physical plan tab to inspect this workload before any action.")
        forecast = current_preview(name, m) if spec["split"] == "test" else None
        if forecast:
            st.subheader("First configuration from the physical plan")
            st.caption("Timing model only. These predictions have no measured outcome and do not enter the formal search.")
            n, cores, heap, partitions, adaptive = forecast["initial"]
            st.write(f"{n} executor{'s' if n != 1 else ''} with {cores} core{'s' if cores != 1 else ''} "
                     f"and {heap} GiB each, {partitions} shuffle partitions, AQE {'on' if adaptive else 'off'}.")
            seconds, dollars = forecast["predicted"]
            st.write(f"The model predicts **{seconds:.2f} s** and **USD {dollars:.6f}**. "
                     f"It ranked {len(forecast['predictions'])} feasible settings. Energy remains unmeasured.")
            st.plotly_chart(forecast_chart(forecast),use_container_width=True,config={"displaylogo":False})
            st.caption("The selected setting lies closest to the lowest predicted time and cost after normalization. "
                       "The price depends on the requested cores and memory.")
            st.download_button("Download forecast", json.dumps(forecast, indent=2),
                               name+"-timing-forecast.json", "application/json")
    else:
        if shown[0]["method"]=="full":
            first_run=shown[0]
            path=RESULTS/"predictions"/(key(sid)+".json")
            if path.exists():
                prediction=read(path)
                if (prediction["version"]!=m["version"] or prediction["template"]!=name
                        or prediction["graph_id"]!=first_run["graph_id"]
                        or prediction["checkpoint_sha256"]!=first_run["checkpoint"]
                        or prediction["decision_time"]>first_run["decision_utc"]
                        or prediction["initial"]!=first_run["config"]
                        or prediction["predicted"]!=first_run["decision"]["predicted"]):
                    st.error("The saved forecast and the original decision differ. Inspect the audit before use.")
                else:
                    st.subheader("First choice from the physical plan")
                    n,cores,heap,partitions,adaptive=prediction["initial"]
                    front_size=sum(p["front"] for p in prediction["predictions"])
                    st.write(f"**{n} executor{'s' if n!=1 else ''} · {cores} core{'s' if cores!=1 else ''} each · "
                             f"{heap} GiB each · {partitions} partitions · AQE {'on' if adaptive else 'off'}**")
                    st.caption(f"Before submission, the model scored {len(prediction['predictions'])} feasible settings. "
                               f"It chose the point closest to the normalized ideal among {front_size} predicted trade-offs.")
                    pair=[["Plan prediction",*prediction["predicted"]],
                          ["Trial 1 · "+first_run["status"],*[first_run.get(k) for k in prediction["objectives"]]]]
                    st.dataframe(pd.DataFrame(pair,columns=["Source","Time (s)","Modeled USD","Package energy (J)"]),
                                 hide_index=True,use_container_width=True,column_config={
                                  "Time (s)":st.column_config.NumberColumn(format="%.3f"),
                                  "Modeled USD":st.column_config.NumberColumn(format="%.6f"),
                                  "Package energy (J)":st.column_config.NumberColumn(format="%.2f")})
                    with st.expander("Inspect the prediction before trial 1"):
                        st.plotly_chart(initial_chart(prediction),use_container_width=True,key="predicted-controls")
                        st.caption(f"Forecast saved {prediction['decision_time']} · decision recorded {first_run['decision_utc']}")
                        st.download_button("Download frozen forecast",path.read_bytes(),name+"-forecast.json","application/json")
        st.subheader("Submission history")
        st.plotly_chart(time_chart(df),use_container_width=True,config={"displaylogo":False})
        st.caption("Every point includes application startup and shutdown. Cost uses an illustrative linear USD tariff.")
        detail=["attempt","status","n","c","m","p","a","runtime_s","cost_usd","energy_j","tasks","violation"]
        st.dataframe(df[detail],hide_index=True,use_container_width=True,column_config={
            "n":"Executors","c":"Cores each","m":"GiB each","p":"Partitions","a":"AQE","attempt":"Trial",
            "runtime_s":st.column_config.NumberColumn("Time (s)",format="%.2f"),
            "cost_usd":st.column_config.NumberColumn("Cost (USD)",format="%.6f"),
            "energy_j":st.column_config.NumberColumn("Energy (J)",format="%.2f")})
        left,right=st.columns([3,1])
        select=left.selectbox("Inspect attempt",list(df.attempt),format_func=lambda i:f"Trial {i}")
        right.download_button("Session CSV",df.to_csv(index=False),name+"-session.csv","text/csv")
        trial=next(r for r in shown if r["attempt"]==select)
        st.caption("Run ID  "+trial["run_id"])
        decision=trial["decision"]
        st.write("**Selection rule**  "+decision["reason"])
        if decision.get("cause"):
            st.caption("Fallback reason · "+decision["cause"])
        if "overhead_s" in decision:
            st.caption(f"Decision time {decision['overhead_s']:.3f} s · {decision['pool_size']} feasible untried settings "
                       f"· USD {trial['remaining_before_usd']:.6f} available before reservation")
        with st.expander("Decision, resources and outcome"):
            st.json({k:v for k,v in trial.items() if k not in ("machine", "tariff")},expanded=False)
        with st.expander("Measurement boundary"):
            st.write("The counter measures the entire CPU package during this application's wall-clock window. Background activity is included.")
            st.json(trial["tariff"])
            st.caption(trial.get("energy_error") or "Counter samples are in the run's energy.json.")
            if trial.get("energy_j") is not None:
                path=RESULTS/"raw"/trial["run_id"]/"energy.json"
                meter=read(path)
                st.caption(f"{len(meter['samples'])} samples · {meter['wraps']} wraps · {meter['domain']} · "
                           f"{meter['energy_j']:.3f} J across {trial['runtime_s']:.3f} s")
                st.plotly_chart(package_chart(meter),use_container_width=True,key="observed-energy")
                st.dataframe(pd.DataFrame(meter["samples"]),hide_index=True,use_container_width=True)
                st.download_button("Download energy trace",path.read_bytes(),trial["run_id"]+"-energy.json","application/json")
with plan_tab:
    plan_path=directory(m["version"],name)
    if not (plan_path/"meta.json").exists():
        st.info("Run ./bd08 plans to capture metadata.")
    else:
        meta,g=read_plan(m,name)
        st.subheader("Reference plan")
        st.caption(f"{len(g['nodes'])} operators · {len(g['edges'])} data-flow edges · {len(meta['job_ids'])} Spark jobs during capture")
        st.caption("Read from inputs to consumers. Green marks scans, blue joins, orange exchanges and violet aggregation.")
        compact=st.checkbox("Collapse code generation and row conversion",value=True)
        st.graphviz_chart(graph_dot(g,compact),use_container_width=True)
        with st.expander("SQL and physical plan"):
            st.code((DATA/"sql"/(name+".spark.sql")).read_text(),language="sql")
            st.code((plan_path/"formatted.txt").read_text(),language="text")
        with st.expander("Graph features"):
            st.dataframe(pd.DataFrame(g["nodes"]),use_container_width=True)
            st.download_button("Download graph",json.dumps(g,indent=2),name+"-graph.json","application/json")
with front_tab:
    st.subheader("Measured trade-offs")
    if shown and shown[0]["phase"] in ("test","development") and any(r["eligible_3d"] for r in flats):
        st.plotly_chart(chart3d(df[df.eligible_3d]),use_container_width=True)
        selected=roles(shown)
        st.caption("Each choice is a measured run from this session. One run can serve several roles.")
        for choice,run_id in selected.items():
            row=next(r for r in shown if r["run_id"]==run_id)
            n,c,heap,p,aqe=row["config"]
            st.markdown(f"**{choice.replace('_',' ').title()}** &nbsp; Trial {row['attempt']} · {row['runtime_s']:.2f} s · USD {row['cost_usd']:.6f} · {row['energy_j']:.1f} J")
            st.caption(f"{n} × {c} executor cores · {heap} GiB per executor · {p} partitions · AQE {'on' if aqe else 'off'}")
        st.caption("The balanced role minimizes the mean of seconds / 90, USD / 0.006 and joules / 9,000.")
        st.download_button("Pareto CSV",df[df.pareto].to_csv(index=False),name+"-front.csv","text/csv")
    else:
        st.write("This view requires a tuning session with a correct full run, measured joules and no safety violation.")
        st.caption("Missing readings and predictions never qualify for the measured front.")
with compare_tab:
    st.subheader("Unseen workload comparisons")
    curves,summaries,fronts=summarize_evaluation([r for r in rows if r["template"]==name],stops)
    if summaries:
        seed=st.selectbox("Comparison seed",sorted({v["seed"] for v in summaries}))
        summary_df=pd.DataFrame([v for v in summaries if v["seed"]==seed])
        summary_df["Method"]=summary_df.method.map(NAMES)
        curve_df=pd.DataFrame([v for v in curves if v["seed"]==seed])
        st.caption("First submission compared with final results. Regret appears only after the common reference set closes.")
        st.dataframe(summary_df[["Method","first_status","first_runtime_s","first_cost_usd","first_energy_j",
                                 "attempt","front_size","violation_pct","failures","incorrect"]],
                     hide_index=True,use_container_width=True,column_config={
                         "first_status":"Status at 1","first_runtime_s":st.column_config.NumberColumn("First (s)",format="%.2f"),
                         "first_cost_usd":st.column_config.NumberColumn("First USD",format="%.6f"),
                         "first_energy_j":st.column_config.NumberColumn("First J",format="%.1f"),
                         "attempt":"Attempts","front_size":"Front","violation_pct":"Unsafe (%)",
                         "failures":"Failures","incorrect":"Wrong"})
        st.markdown("**Selected job and total tuning budget**")
        st.dataframe(summary_df[["Method","balanced_attempt","balanced_runtime_s","balanced_cost_usd",
                                 "balanced_energy_j","regret","hypervolume","cumulative_cost_usd","cumulative_energy_j"]],
                     hide_index=True,use_container_width=True,column_config={
                         "balanced_attempt":"Trial","balanced_runtime_s":st.column_config.NumberColumn("Time (s)",format="%.2f"),
                         "balanced_cost_usd":st.column_config.NumberColumn("Job USD",format="%.6f"),
                         "balanced_energy_j":st.column_config.NumberColumn("Job J",format="%.1f"),
                         "regret":st.column_config.NumberColumn("Regret",format="%.6f"),
                         "hypervolume":st.column_config.NumberColumn("Hypervolume",format="%.5f"),
                         "cumulative_cost_usd":st.column_config.NumberColumn("Total USD",format="%.6f"),
                         "cumulative_energy_j":st.column_config.NumberColumn("Total J",format="%.1f")})
        st.caption("Changes versus the correct default run are percentages. A negative change means lower loss.")
        comparison_fields={stage+"_"+field+"_vs_default_pct":name_+" "+label_+" (%)"
                           for stage,name_ in [("first","First"),("balanced","Selected")]
                           for field,label_ in [("runtime_s","time"),("cost_usd","cost"),("energy_j","energy")]}
        st.dataframe(summary_df[["Method",*comparison_fields]].rename(columns=comparison_fields).round(2),
                     hide_index=True,use_container_width=True)
        st.caption("The balanced choice is one observed feasible point. Total tuning spend includes that point once.")
        st.markdown("**Progress within the trial budget**")
        st.caption("Lower regret is better. Higher hypervolume indicates more coverage of the common reference box. "
                   "Single-run defaults appear at attempt 1 only.")
        for col,axis in [("regret","Empirical regret"),("hypervolume","Normalized hypervolume"),
                         ("violation_pct","Safety violations (%)"),("cumulative_cost_usd","Cumulative spend (USD)"),
                         ("cumulative_energy_j","Cumulative package energy (J)")]:
            if not curve_df[col].isna().all():
                st.plotly_chart(comparison_chart(curve_df,col,axis),use_container_width=True,key="progress-"+col)
        left,right=st.columns(2)
        left.download_button("Comparison CSV",summary_df.to_csv(index=False),name+"-comparisons.csv","text/csv")
        right.download_button("Trial curves CSV",curve_df.to_csv(index=False),name+"-curves.csv","text/csv")
    else:
        st.caption("No unseen evaluation for this template. Development trials and the authors’ historical records are separate.")
    dev=development_frame(finished)
    if not dev.empty:
        st.subheader("TPC-H Q6 development check")
        st.caption("Timing only on a training template. Spark defaults run once. The FGCS adapter holds AQE off and consumes one characterization run.")
        st.plotly_chart(development_chart(dev),use_container_width=True)
        overview=dev.groupby("Timing method",sort=False).agg(Attempts=("attempt","size"),Correct=("correct_timing","sum"),
                           Best_s=("Correct time (s)","min"),Total_USD=("cost_usd","sum"),
                           Violations=("violation","sum")).reset_index()
        st.dataframe(overview,hide_index=True,use_container_width=True)
        st.download_button("Development CSV",dev.to_csv(index=False),"development-timing.csv","text/csv")
    for phase,study in [("training","Measured training"),("runtime-training","Timing study")]:
        offline=pd.DataFrame([r for r in finished if r["phase"]==phase and r["correct_timing"]])
        if offline.empty:
            continue
        st.subheader(study+" by workload")
        st.caption(f"{len(offline)} correct runs. Each point uses one configuration. Spreads include configuration differences and concurrent laptop activity.")
        st.plotly_chart(offline_chart(offline),use_container_width=True,key="spread-"+phase)
    if rejections:
        with st.expander("Pre-launch rejections"):
            st.caption("A rejected configuration does not count as a submission.")
            st.dataframe(pd.DataFrame(rejections),hide_index=True,use_container_width=True)
    st.subheader("FGCS historical reproduction")
    folds=baseline_folds()
    if not folds.empty:
        st.caption("Authors’ archived HiBench data · leave one workload group out · historical error in seconds")
        st.plotly_chart(px.bar(folds.sort_values("MAE (s)"),x="MAE (s)",y="Group",orientation="h",
                              color_discrete_sequence=[BLUE],height=490,hover_data=["RMSE (s)"]),use_container_width=True)
        st.download_button("Historical errors CSV",folds.to_csv(index=False),"fgcs-errors.csv","text/csv")
with model_tab:
    st.subheader("Validation")
    for kind,title_text in [("measured","Runtime and energy"),("runtime","Runtime diagnostic")]:
        parent=RESULTS/"models"/kind
        if not (parent/"latest.json").exists():
            st.caption(title_text+" · no saved checkpoint")
            continue
        model_dir=parent/read(parent/"latest.json")["id"]
        info=read(model_dir/"metrics.json")
        st.markdown("**"+title_text+"**")
        st.caption(f"{info['train_rows']} training rows · {info['validation_rows']} validation rows · selected epoch {info['best_epoch']}")
        st.dataframe(pd.DataFrame([dict(model=model,objective=k,**v) for model in ("graph_sage","operator_ridge")
                                    for k,v in info[model].items()]),hide_index=True,use_container_width=True)
        st.plotly_chart(px.line(pd.DataFrame(read(model_dir/"curves.json")),x="epoch",y=["train","validation"],
                                     labels={"value":"Huber loss","epoch":"Epoch","variable":"Split"},
                                     color_discrete_sequence=[GREEN,AMBER]),use_container_width=True,key="loss-"+kind)
        observations=validation_frame(read(model_dir/"validation.json"),info["labels"])
        st.caption("Each dot is a validation configuration. The diagonal shows perfect agreement.")
        for objective in info["labels"]:
            st.plotly_chart(prediction_chart(observations,objective),use_container_width=True,
                            key="pred-"+kind+objective)
        st.download_button(title_text+" validation CSV",observations.to_csv(index=False),
                           kind+"-validation.csv","text/csv")
        if (model_dir/"example.json").is_file():
            example=read(model_dir/"example.json")
            with st.expander(title_text+" recommendation example"):
                st.caption(f"Prediction only for {title(example['template'])}. No application was submitted to create this ranking.")
                st.json({"controls (n, c, m, p, a)":example["initial"],
                         "forecast":dict(zip(example["objectives"],example["predicted"])),
                         "embedding_dimensions":len(example["embedding"]),"ranked_candidates":len(example["predictions"]),
                         "selection_rule":example["rule"]})
                st.download_button("Download "+kind+" ranking",json.dumps(example,indent=2),
                                   kind+"-ranking.json","application/json")
    st.subheader("Input provenance")
    source=m["sources"][spec["family"]]
    st.write(source["generator"])
    st.caption(source["license"])
    st.dataframe(pd.DataFrame([dict(table=t,rows=source["tables"][t]["rows"],bytes=source["tables"][t]["bytes"])
                              for t in spec["tables"]]),hide_index=True,use_container_width=True)
    st.caption("Input version  "+m["version"])
    st.download_button("Input manifest",json.dumps(m,indent=2),"manifest.json","application/json")
