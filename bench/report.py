"""Render the README benchmark tables and the convergence charts from results/*.json.

    uv run python -m bench.report          # rewrite the tables in README.md and the SVGs in assets/
    uv run python -m bench.report --check  # fail if README.md or a chart is out of date
"""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

from . import chart
from .semantic import BASELINES, JEV, MODEL, MODELS, RESULTS, losses, paths

README = Path(__file__).resolve().parent.parent / "README.md"
ASSETS = README.parent / "assets"
NAMES = {
    "trec": "TREC",
    "stackexchange": "StackExchange",
    "ag-news": "AG News",
    "bbc-news": "BBC News",
    "20-newsgroups": "20 Newsgroups",
    "banking77": "Banking77",
}
METHODS = BASELINES + ["d-means"]
METRIC = {"acc": "ACC", "nmi": "NMI", "ari": "ARI"}


def _pct(v: float) -> str:
    return f"{100 * v:.1f}"


def _name(d: str) -> str:
    return NAMES.get(d, d)


def _cells(mean: dict, metric: str) -> list[str]:
    best = max(mean[m][metric] for m in METHODS)
    return [f"**{_pct(mean[m][metric])}**" if mean[m][metric] == best else _pct(mean[m][metric]) for m in METHODS]


def _delta(mean: dict, metric: str) -> str:
    return f"{100 * (mean['d-means'][metric] - max(mean[b][metric] for b in BASELINES)):+.1f}"


def _usd(res: dict, d: str) -> float | None:
    usd = res.get("usd_per_decision")
    rate = usd.get(d) if isinstance(usd, dict) else usd
    return None if rate is None else rate * res["datasets"][d]["mean"]["d-means"]["decisions"]


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def summary(res: dict) -> str:
    """One generated paragraph: where d-means wins, where it trails, and what backs the numbers."""
    ds = list(res["datasets"])
    lost = losses(res)
    wins = [d for d in ds if not lost[d]]
    every_seed = [
        d for d in wins
        if all(r["acc"] > max(res["datasets"][d]["runs"][b][i]["acc"] for b in BASELINES) for i, r in enumerate(res["datasets"][d]["runs"]["d-means"]))
    ]
    out = f"D-means beats the best baseline on ACC, NMI and ARI on {len(wins)} of {len(ds)} datasets"
    out += "."
    if every_seed:
        out += f" ACC leads on every seed for {_and([_name(d) for d in every_seed])}."
    trails = []
    for d in ds:
        if lost[d]:
            mean = res["datasets"][d]["mean"]
            trails.append(f"{_name(d)} ({', '.join(METRIC[m] + ' ' + _delta(mean, m) for m in lost[d])})")
    if trails:
        out += f" It trails on {_and(trails)}."
    model = res.get("jev_model", MODEL)
    answers = paths(model)[0]
    n = res.get("jev_answers")
    if n:
        out += f" Every D-means number comes from {MODELS.get(model, model)} answers through OpenRouter ({n:,} decisions, committed in [`bench/results/{answers.name}`](bench/results/{answers.name}))."
    return out


def semantic_table(res: dict) -> str:
    ds = list(res["datasets"])
    model = res.get("jev_model", MODEL)
    headers = [method.capitalize().replace("-", "&#8209;") for method in METHODS]
    headers[METHODS.index("d-means")] = "**D&#8209;means**"
    rows = [
        "| Dataset | " + " | ".join(headers) + " |",
        "|:--|" + "--:|" * len(METHODS),
    ]
    run_details = [
        "| Dataset | Texts | Clusters | Lead (pp) | Cost/run |",
        "|:--|--:|--:|--:|--:|",
    ]
    for d in ds:
        r = res["datasets"][d]
        usd = _usd(res, d)
        cost = "-" if usd is None else f"${usd:.3f}"
        rows.append(f"| {_name(d)} | " + " | ".join(_cells(r["mean"], "acc")) + " |")
        run_details.append(
            f"| {_name(d)} | {r['n']:,} | {r['k']} | {_delta(r['mean'], 'acc')} | {cost} |"
        )
    detail = [
        "| Dataset | " + " | ".join(f"{m.capitalize()} NMI" for m in METHODS) + " | " + " | ".join(f"{m.capitalize()} ARI" for m in METHODS) + " |",
        "|:--|" + "--:|" * (2 * len(METHODS)),
    ]
    for d in ds:
        mean = res["datasets"][d]["mean"]
        detail.append(f"| {_name(d)} | " + " | ".join(_cells(mean, "nmi") + _cells(mean, "ari")) + " |")
    seeds = ", ".join(map(str, res["seeds"]))
    model_name = MODELS.get(model, model)
    evidence = f"D-means uses {model_name}. "
    return (
        "\n".join(rows)
        + f"\n\nClustering accuracy (%), mean of seeds {seeds}. "
        + evidence
        + summary(res)
        + "\n\n<details><summary>Run details, NMI and ARI</summary>\n\n"
        + "\n".join(run_details)
        + "\n\nLead is the accuracy difference from the best baseline, in percentage points.\n\n"
        + "\n".join(detail)
        + "\n\n</details>"
    )


# Column order of the decision-model table; each column reads that model's run of the default strategy.
STUDY = [MODEL, "google/gemini-decision-1", JEV, "openai/gpt-6-luna-decisions", "liquid/d1.2-ultra"]


def current_results() -> dict[str, dict]:
    """Each STUDY model's committed run of the current default strategy, in STUDY order."""
    out = {}
    for model in STUDY:
        f = paths(model)[1]
        if f.exists():
            res = json.loads(f.read_text())
            if res.get("strategy") == "kmeans":
                out[model] = res
    return out


def models_table(models: dict[str, dict]) -> str:
    """Compare decision models within the shipped d-means strategy: ACC (%), best of each row in bold, "-" where not run."""
    ref = max(models.values(), key=lambda r: len(r["datasets"]))  # baselines are the same in every file
    rows = [
        "| Dataset | Best baseline | " + " | ".join(MODELS[m] for m in models) + " |",
        "|:--|--:|" + "--:|" * len(models),
    ]
    refusals = []
    for d in NAMES:
        if d not in ref["datasets"]:
            continue
        baseline = max(ref["datasets"][d]["mean"][b]["acc"] for b in BASELINES)
        values = [baseline] + [r["datasets"][d]["mean"]["d-means"]["acc"] if d in r["datasets"] else None for r in models.values()]
        best = max(v for v in values if v is not None)
        cells = ["-" if v is None else f"**{_pct(v)}**" if v == best else _pct(v) for v in values]
        for i, (m, r) in enumerate(models.items(), start=1):
            if r["datasets"].get(d, {}).get("refusals"):
                cells[i] += " †"
                refusals.append(f"{MODELS[m]} on {_name(d)} ({r['datasets'][d]['refusals']:,})")
        rows.append(f"| {_name(d)} | " + " | ".join(cells) + " |")
    lines = []
    for m, r in models.items():
        n = len(r["datasets"])
        w = sum(r["datasets"][d]["mean"]["d-means"]["acc"] > max(r["datasets"][d]["mean"][b]["acc"] for b in BASELINES) for d in r["datasets"])
        lines.append(f"{MODELS[m]} {w} of {n}")
    note = f"\n\nACC (%), mean of seeds {', '.join(map(str, ref['seeds']))}. Datasets where D-means beats the best baseline: {_and(lines)}."
    pending = [MODELS[m] for m, r in models.items() if len(r["datasets"]) < len(ref["datasets"])]
    if pending:
        note += f" A dash is a run not recorded yet: {_and(pending)} still need{'s' if len(pending) == 1 else ''} the remaining datasets."
    if refusals:
        note += (
            f"\n\n† The provider refused some requests, which count as neutral answers (equal probabilities): {', '.join(refusals)}. "
            "A refused point keeps its K-means assignment and stays in the accuracy denominator."
        )
    return "\n".join(rows) + note


def ablation_table(res: dict) -> str:
    ds = list(res["datasets"])
    rows = [
        "| Variant | " + " | ".join(_name(d) for d in ds) + " | decisions / point |",
        "|:--|" + "--:|" * (len(ds) + 1),
        "| best baseline | " + " | ".join(_pct(max(res["datasets"][d]["mean"][b]["acc"] for b in BASELINES)) for d in ds) + " | 0 |",
    ]
    first = res["datasets"][ds[0]]["mean"]
    lead = [m for m in ("geometric merge (no decisions)", "k-means start only (no decisions)") if m in first]
    order = lead + [m for m in first if m not in BASELINES and m not in lead]
    for m in order:
        means = [res["datasets"][d]["mean"][m] for d in ds]
        dpp = [v.get("decisions_per_point", 0.0) for v in means]
        span = "0" if not any(dpp) else f"{min(dpp):.2f}" if f"{min(dpp):.2f}" == f"{max(dpp):.2f}" else f"{min(dpp):.2f} to {max(dpp):.2f}"
        rows.append(f"| {'**D-means (default)**' if m == 'd-means' else m.replace('k-means', 'K-means')} | " + " | ".join(_pct(v["acc"]) for v in means) + f" | {span} |")
    return "\n".join(rows) + "\n\nACC (%), mean of the same seeds."


def backbone_table(study: dict) -> str:
    """D-means started from each baseline's own partition: ACC before and after, and the gain."""
    ds = list(study["datasets"])
    heads = ["K-means", "E-means", "O-means"]
    rows = [
        "| Dataset | " + " | ".join(f"{h} → D-means" for h in heads) + " |",
        "|:--|" + "--:|" * len(heads),
    ]
    gains = {h: [] for h in heads}
    for d in ds:
        avg_runs = study["datasets"][d]["mean"]
        cells = []
        for h in heads:
            b, dm = avg_runs[f"backbone {h.lower()}"]["acc"], avg_runs[f"d-means on {h.lower()}"]["acc"]
            gains[h].append(dm - b)
            after = f"**{_pct(dm)}**" if dm > b else _pct(dm)
            cells.append(f"{_pct(b)} → {after} ({100 * (dm - b):+.1f})")
        rows.append(f"| {_name(d)} | " + " | ".join(cells) + " |")
    avg = " | ".join(f"**{100 * mean(gains[h]):+.1f}**" for h in heads)
    rows.append(f"| Mean gain | {avg} |")
    up = sum(g > 0 for h in heads for g in gains[h])
    return "\n".join(rows) + (
        f"\n\nACC (%), mean of seeds {', '.join(map(str, study['seeds']))}, Clef, 30% of points asked. "
        f"Each column starts D-means from that baseline's own partition, so the gain is measured against the partition it starts from. "
        f"D-means improves its backbone in {up} of {len(heads) * len(ds)} cases."
    )


def budget_table(study: dict) -> str:
    """How many points to ask about, and which: ACC per budget on the K-means backbone, and a random 30%."""
    ds = list(study["datasets"])
    first = study["datasets"][ds[0]]["mean"]
    budgets = [m for m in first if m.startswith("budget ")]
    rows = [
        "| Points asked | " + " | ".join(_name(d) for d in ds) + " |",
        "|:--|" + "--:|" * len(ds),
    ]
    for m in budgets + ["random 30%"]:
        share = float(m.split()[1]) if m != "random 30%" else None
        label = "0% (K-means)" if share == 0 else "**30% by margin (default)**" if share == 0.30 else "100% (every point)" if share == 1.0 else f"{100 * share:.0f}% by margin" if share is not None else "30% at random"
        vals = [study["datasets"][d]["mean"][m]["acc"] for d in ds]
        rows.append(f"| {label} | " + " | ".join(_pct(v) for v in vals) + " |")
    return "\n".join(rows) + "\n\nACC (%), mean of the same seeds, Clef, K-means backbone. 100% asks the model about every point."


def mse_table(res: dict) -> str:
    rows = ["| Problem | Epochs | E-means MSE vs Lloyd@25 | O-means MSE vs Lloyd@25 | O-means distances vs E-means | Lloyd@25 time | E-means time | O-means time |", "|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for name, r in res.items():
        lloyd_s = r["Lloyd"][-1]["seconds"]
        for e, o in zip(r["e-means"], r["o-means"]):
            rows.append(
                f"| {name} | {e['epochs']} | {100 * e['mse_vs_lloyd25']:+.2f}% | {100 * o['mse_vs_lloyd25']:+.2f}% | "
                f"{o['distance_evals_vs_emeans']:.2f}x | {lloyd_s:.1f}s | {e['seconds']:.1f}s | {o['seconds']:.1f}s |"
            )
    return "\n".join(rows)


def _decider(p: dict) -> str:
    d = chart.decider(p)
    return d if d != p["decider"] else "a " + d.replace("simulated,", "simulated decider,")


def reach_sentence(p: dict) -> tuple[str, str]:
    """(chart alt text, README sentence): whether D-means reaches the best baseline's final accuracy first, as measured."""
    reach = p["epochs_to_target"]
    d = reach["d-means"]
    base = min((reach[m], m) for m in BASELINES if reach[m] is not None)
    if d is None:
        best = max(p["mean"]["d-means"])
        return (
            "D-means never reaches the best baseline's final accuracy",
            f"D-means does not reach it at any budget: its best is {100 * best:.1f}%. {base[1].capitalize()} gets there first, at {base[0]:.3g} epochs.",
        )
    when = f"at its first budget, {d:.3g} epochs" if d == p["passes"]["d-means"][0] else f"at {d:.3g} epochs"
    if d < base[0]:
        return (
            f"D-means clears the best baseline's final accuracy after {d:.3g} epochs",
            f"D-means passes it {when}, {base[0] / d:.0f}x sooner than the fastest baseline gets there ({base[1].capitalize()}, {base[0]:.3g} epochs).",
        )
    return (
        f"D-means reaches the best baseline's final accuracy after {d:.3g} epochs, not first",
        f"D-means reaches it {when}; {base[1].capitalize()} gets there first, at {base[0]:.3g} epochs.",
    )


def stage_sentence(p: dict) -> str:
    """Where D-means' accuracy comes from at the smallest, middle and largest budget (merge path stages)."""
    st = p.get("stages")
    if not st:
        return ""
    ep = p["epochs"]["d-means"]
    idx = [0, ep.index(1), len(ep) - 1]
    def row(key: str) -> str:
        return " → ".join(_pct(st[key][i]) for i in idx)
    return (
        f" Stages at {', '.join(chart.frac(ep[i]) for i in idx)} epochs: micro-cluster purity {row('micro_purity')}%, "
        f"Noul AUC {row('noul_auc')}%, ACC after the merge {row('merge_acc')}%, after settling {row('settle_acc')}%."
    )


def convergence_block(res: dict) -> str:
    parts = []
    for prob, p in res["problems"].items():
        img = f"assets/convergence-{prob}"
        target, reach = p["target"], p["epochs_to_target"]
        cols = [p["epochs"]["d-means"][0], 1, p["epochs"]["d-means"][-1]]
        head = "| Method | " + " | ".join(f"ACC at {chart.frac(t)} epoch{'s' if t > 1 else ''}" for t in cols) + f" | Epochs to reach {100 * target['acc']:.1f}% |"
        rows = [head, "|:--|" + "--:|" * (len(cols) + 1)]
        at = {m: dict(zip(p["epochs"][m], p["mean"][m])) for m in p["mean"]}
        fastest = min(v for v in reach.values() if v is not None)
        for m in at:
            cells = []
            for t in cols:
                best = max(a.get(t, 0.0) for a in at.values())
                cells.append("-" if t not in at[m] else (f"**{_pct(at[m][t])}**" if at[m][t] == best else _pct(at[m][t])))
            r = reach[m]
            cells.append("never" if r is None else (f"**{r:.3g}**" if r == fastest else f"{r:.3g}"))
            rows.append(f"| {'**D-means**' if m == 'd-means' else m.capitalize()} | " + " | ".join(cells) + " |")
        alt, verdict = reach_sentence(p)
        parts.append(
            f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{img}-dark.svg">\n'
            f'  <img alt="{chart.TITLE}: {alt}" src="{img}-light.svg" width="100%">\n</picture>\n\n'
            + "\n".join(rows)
            + f"\n\n{chart.name(p)}, mean of {len(p['acc']['d-means'])} seeds, decisions from {_decider(p)}. The best baseline ends at {100 * target['acc']:.1f}% "
            f"({target['method'].capitalize()}, {chart.frac(target['epochs'])} epochs). {verdict}"
            + stage_sentence(p)
        )
    return "\n\n".join(parts)


def charts() -> dict[Path, str]:
    """SVG files for every problem in results/convergence.json, light and dark."""
    path = RESULTS / "convergence.json"
    if not path.exists():
        return {}
    res = json.loads(path.read_text())
    files = {ASSETS / f"convergence-{prob}-{theme}.svg": chart.svg(p, theme) for prob, p in res["problems"].items() for theme in chart.THEMES}
    files[ASSETS / "clustering-comparison.svg"] = chart.comparison_svg(res["problems"])
    return files


def render(text: str) -> str:
    main = json.loads(paths(MODEL)[1].read_text())
    blocks = {"semantic": semantic_table(main), "ablation": ablation_table(main), "models": models_table(current_results())}
    if (RESULTS / "study-clef.json").exists():
        study = json.loads((RESULTS / "study-clef.json").read_text())
        blocks["backbones"], blocks["budget"] = backbone_table(study), budget_table(study)
    if (RESULTS / "mse.json").exists():
        blocks["mse"] = mse_table(json.loads((RESULTS / "mse.json").read_text()))
    if (RESULTS / "convergence.json").exists():
        blocks["convergence"] = convergence_block(json.loads((RESULTS / "convergence.json").read_text()))
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- bench:{name} -->\n).*?(<!-- /bench:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README.md has no bench:{name} block")
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    old = README.read_text()
    new = render(old)
    svgs = charts()
    if a.check:
        stale = (["README.md"] if old != new else []) + [f.name for f, body in svgs.items() if not f.exists() or f.read_text() != body]
        if stale:
            print(f"out of date: {', '.join(stale)}; run: uv run python -m bench.report", file=sys.stderr)
            return 1
        print(f"README.md tables and {len(svgs)} charts match bench/results")
        return 0
    README.write_text(new)
    for f, body in svgs.items():
        f.parent.mkdir(exist_ok=True)
        f.write_text(body)
    print(f"README.md tables and {len(svgs)} charts updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
