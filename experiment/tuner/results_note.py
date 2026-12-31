"""A portable Markdown results update built only from the current export."""
from collections import defaultdict


def number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def study_note(summary, rejected, stops):
    config = summary["config"]
    counts = summary["counts"]
    methods = config["evaluation"]["methods"]
    labels = {"default":"Spark defaults", "random":"Random search", "runtime_bo":"Runtime BO",
              "fgcs":"FGCS adapter", "no_gnn":"BO without GNN", "full":"GraphSAGE + BO"}
    out = ["# BD-08 experiment results", "", "Exported " + summary["created"] + ".",
           "", f"Input version `{summary['version']}`. Split `{summary['split_id']}`.",
           "", f"{counts['closed']} attempts closed. {counts['pending']} pending. "
               f"{counts['measured']} attempts have package energy, including {counts['measured_tests']} "
               "correct and safe held-out attempts.",
           "", "## Execution coverage", "",
           "| Phase | Attempts | Correct and safe | Mean time (s) | SD (s) | Modeled USD | Recorded energy (J) | Violations |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in summary["phase"].values():
        out.append(f"| {p['phase']} | {p['attempts']} | {p['correct']} | {number(p['mean_correct_s'])} | "
                   f"{number(p['sample_sd_s'])} | {number(p['total_cost_usd'],6)} | "
                   f"{number(p['total_energy_j'])} | {p['violations']} |")
    out.extend(["", "Time includes application launch through shutdown. Phase standard deviations combine "
                "different workloads and allocations. Prices use the illustrative CPU and memory tariff. "
                "An em dash means unavailable. Package totals require a usable trace on every included attempt.",
                "", f"Pre-launch rejections across the study numbered {len(rejected)}. These do not use trial slots. "
                f"The ledger records {counts['incorrect']} incorrect outputs and {counts['failures']} other failures.",
                "", "## Validation on separate templates"])
    if not summary["models"]:
        out.extend(["", "No fitted checkpoint is present."])
    for kind, model in sorted(summary["models"].items()):
        info = model["metrics"]
        title = "Timing diagnostic" if kind=="runtime" else "Paired prediction model"
        out.extend(["", f"### {title}", "",
                    f"The checkpoint used {info['train_rows']} training rows and {info['validation_rows']} validation rows. "
                    f"Validation selected epoch {info['best_epoch']}.", "",
                    "| Target | GraphSAGE MAE | Count model MAE | GraphSAGE RMSE | Count model RMSE |",
                    "|---|---:|---:|---:|---:|"])
        for target in info["labels"]:
            graph = info["graph_sage"][target]
            count = info["operator_ridge"][target]
            out.append(f"| {target} | {number(graph['mae'])} | {number(count['mae'])} | "
                       f"{number(graph['rmse'])} | {number(count['rmse'])} |")
        if model["forecasts"]:
            out.extend(["", "#### Timing forecasts before any held-out submission", "",
                        "Predictions use runtime and modeled cost only. The controls are executor count, cores and "
                        "GiB per executor, shuffle partitions and AQE.", "",
                        "| Template | Controls | Candidates | Predicted seconds | Predicted USD |",
                        "|---|---|---:|---:|---:|"])
            for r in model["forecasts"]:
                settings=", ".join(str(x) for x in r["controls"])
                out.append(f"| {r['template']} | {settings} | {r['candidates']} | {number(r['forecast_s'])} | "
                           f"{number(r['modeled_usd'],6)} |")
    if summary["development"]:
        out.extend(["", "## Development runs on TPC-H Q6", "",
                    "This timing check uses a training template. The FGCS adapter fixes AQE off and counts the first characterization.",
                    "", "| Method | Attempts | Correct | First (s) | Fastest observed (s) | Tuning spend (USD) |",
                    "|---|---:|---:|---:|---:|---:|"])
        for r in summary["development"]:
            out.append(f"| {labels[r['method']]} | {r['attempts']} | {r['correct']} | {number(r['first_s'])} | "
                       f"{number(r['best_s'])} | {number(r['total_usd'],6)} |")
    if summary["capacity"]:
        cap=summary["capacity"]
        out.extend(["", "## Separate larger-input check", "",
                    f"The TPC-H capacity check used {cap['bytes']:,} Parquet bytes. It contributes no training or test rows.",
                    "", "| Template | Status | Time (s) | Modeled USD |", "|---|---|---:|---:|"])
        for r in cap["templates"]:
            out.append(f"| {r['template']} | {r['status']} | {number(r['runtime_s'])} | {number(r['cost_usd'],6)} |")
    out.extend(["", "## Held-out evaluation", ""])
    expected = {(g["template"],seed) for g in summary["graphs"] if g["split"]=="test" for seed in config["seeds"]}
    blocks = defaultdict(dict)
    for r in summary["comparisons"]:
        blocks[r["template"],r["seed"]][r["method"]]=r
    complete = sum(all(m in blocks[k] and blocks[k][m]["reference_closed"] for m in methods) for k in expected)
    out.append(f"{counts['tests']} held-out attempts have closed. All six methods have closed in "
               f"{complete} of {len(expected)} planned workload and seed combinations.")
    if not counts["tests"]:
        out.extend(["", "No held-out result is available. The five assigned metrics remain unreported for these workloads. "
                    "Timing forecasts cannot establish a gain over Spark defaults."])
    else:
        out.extend(["", "The first result describes attempt 1 even when it fails. The balanced selection is a correct, "
                    "feasible, observed point. Its cost is included once in total spend. Smaller losses and regret are preferable. "
                    "Higher normalized hypervolume is preferable. A default comparison needs a correct and safe default run."])
    for (name,seed), block in sorted(blocks.items()):
        if not block:
            continue
        out.extend(["", f"### {name}, seed {seed}", "",
                    "| Method | First status | First (s) | First USD | First J | Balanced trial | Balanced (s) | Balanced USD | Balanced J |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for method in methods:
            if method not in block:
                continue
            s=block[method]
            out.append(f"| {labels[method]} | {s['first_status']} | {number(s['first_runtime_s'])} | "
                       f"{number(s['first_cost_usd'],6)} | {number(s['first_energy_j'])} | {s['balanced_attempt'] or '—'} | "
                       f"{number(s['balanced_runtime_s'])} | {number(s['balanced_cost_usd'],6)} | {number(s['balanced_energy_j'])} |")
        out.extend(["", "| Method | Closed | Attempts | Front size | Empirical regret | Hypervolume | Tuning USD | Tuning J | Violations (%) |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for method in methods:
            if method not in block:
                continue
            s=block[method]
            out.append(f"| {labels[method]} | {'Yes' if s['session_closed'] else 'No'} | {s['attempt']} | {s['front_size']} | "
                       f"{number(s['regret'],6)} | {number(s['hypervolume'],6)} | {number(s['cumulative_cost_usd'],6)} | "
                       f"{number(s['cumulative_energy_j'])} | {number(s['violation_pct'],2)} |")
        if all(m in block and block[m]["reference_closed"] for m in methods):
            for field, description, extreme in (("hypervolume","Highest final hypervolume",max),
                                                 ("regret","Lowest empirical regret",min)):
                valid=[m for m in methods if block[m][field] is not None]
                if valid:
                    best=extreme(block[m][field] for m in valid)
                    names=", ".join(labels[m] for m in valid if abs(block[m][field]-best)<1e-12)
                    out.extend(["", f"{description} came from {names} ({number(best,6)})."])
                else:
                    out.extend(["", "No eligible measured point was observed in this block."])
                    break
    if stops:
        out.extend(["", "## Early stops", ""])
        for stop in stops:
            out.append(f"- {stop['session']} ended because of the following condition. {stop['reason']}")
    out.extend(["", "## Interpretation", "",
                "For each workload and seed, empirical regret uses the best feasible normalized score observed across "
                "methods after all methods close. Each score averages time, price and energy divided by the declared "
                f"scales {config['evaluation']['normalization']}. Hypervolume uses the fixed normalized reference "
                f"{config['evaluation']['reference']}. Each safety violation counts once per submission.",
                "", "The study uses one planned seed. Within-study variation cannot establish reproducibility across seeds.",
                "", "See [per-attempt metrics](curves.csv), [method comparisons](comparisons.csv), "
                "[measured fronts](fronts.csv), [rejections](rejections.csv), [all runs](runs.csv) and "
                "[validation errors](validation.csv).", ""])
    return "\n".join(out)
