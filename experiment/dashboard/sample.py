"""Read-only viewer of the four original test queries. No Spark or study ledger required."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parents[2] / "results/data"
QUERIES = {"tpcds-62": "TPC-DS Q62", "tpch-09": "TPC-H Q9",
           "tpch-18": "TPC-H Q18", "hibench-join": "HiBench Join"}
METHODS = {"full": "GraphSAGE + BO", "no_gnn": "BO without GNN", "fgcs": "FGCS adapter",
           "runtime_bo": "Runtime BO", "random": "Random search", "default": "Spark defaults"}
UNITS = {"runtime_s": "Elapsed time (s)", "query_s": "Query action (s)",
         "cost_usd": "Modeled cost (USD)", "energy_j": "CPU package energy (J)"}


def render():
    data = pd.read_csv(DATA / "trials.csv")
    test = data[data.phase == "test"].merge(pd.read_csv(DATA / "action-times.csv"),
                                            on="run_id", validate="1:1")
    summary = pd.read_csv(DATA / "comparisons.csv")
    with st.sidebar:
        st.caption("Original Ubuntu measurements")
        q = st.selectbox("Query", list(QUERIES), format_func=QUERIES.get)
        method = st.selectbox("Search method", list(METHODS), format_func=METHODS.get)
        metric = st.radio("Plot", list(UNITS), format_func=UNITS.get)
        st.divider()
        st.markdown("**Saved study**")
        st.caption(f"{len(test)} test runs · {summary.template.nunique()} queries · "
                   f"{summary.method.nunique()} methods")
        st.caption("One Spark worker with four cores and 3 GiB of executor heap.")
        st.download_button("Download test runs", test.to_csv(index=False), "bd08-test.csv", "text/csv")
    trials = test[test.template == q].sort_values("attempt")
    session = trials[trials.method == method]
    baseline = trials[trials.method == "default"].iloc[0]
    chosen = summary[(summary.template == q) & (summary.method == method)].iloc[0]
    point = session[session.run_id == chosen.balanced].iloc[0]
    st.title(QUERIES[q] + "  ·  " + METHODS[method])
    st.caption(f"Selected trial {point.attempt} of {len(session)}. Changes below are relative to Spark defaults.")
    for col, (field, label) in zip(st.columns(4), UNITS.items()):
        value = point[field]
        text = f"${value:.6f}" if field == "cost_usd" else f"{value:.3f}"
        col.metric(label, text, f"{100 * (value / baseline[field] - 1):+.2f}%", delta_color="inverse")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=session.attempt, y=session[metric], name="Observed",
                             line=dict(color="#144969", width=2), mode="lines+markers", marker_size=8))
    if len(session) > 1:
        fig.add_trace(go.Scatter(x=[1, len(session)], y=[baseline[metric]]*2,
                                 name="Spark defaults", mode="lines", line=dict(color="#798691", dash="dash")))
    fig.add_trace(go.Scatter(x=[point.attempt], y=[point[metric]], mode="markers", name="Selected trial",
                             marker=dict(symbol="diamond", size=14, color="#bd5428")))
    fig.update_layout(height=320, margin=dict(l=20, r=15, t=40, b=20),
                      legend=dict(orientation="h", x=0, y=1.16), xaxis_title="Trial number",
                      yaxis_title=UNITS[metric], xaxis_tickvals=list(session.attempt), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.subheader("Selected settings")
    st.write(f"{point.n} executor{'s' if point.n != 1 else ''} · "
             f"{point.c} core{'s' if point.c != 1 else ''} per executor · {point.m} GiB per executor · "
             f"{point.p} shuffle partitions · adaptive execution {'on' if point.a else 'off'}")
    st.caption("The selected trial minimizes the original three-objective score. "
               "Action time covers collect() only. Elapsed time includes application startup and exit.")
    with st.expander("Compare all six methods"):
        picked = summary[summary.template == q].set_index("method").balanced
        view = trials[trials.run_id.isin(picked)].copy()
        view["Method"] = view.method.map(METHODS)
        st.dataframe(view[["Method", *UNITS]].rename(columns=UNITS), hide_index=True,
                     use_container_width=True, column_config={"Modeled cost (USD)":
                         st.column_config.NumberColumn(format="%.6f")})


if __name__ == "__main__":
    st.set_page_config(page_title="BD-08 · Saved Spark results", layout="wide")
    st.sidebar.header("Spark tuning lab")
    render()
