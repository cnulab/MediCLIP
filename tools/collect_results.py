"""
[added, not in original code]
Update the experiment tracker. You never edit the CSVs by hand: just run this after training.

    python tools/collect_results.py        # in the `mediclip` conda env

What it does
1. Scans results/*/logger.log for FINISHED runs of experiment configs (configs that have an
   `exp_name` label, see config/experiments/). Ignored: runs started with --epochs (smoke tests),
   unfinished runs, and configs without `exp_name`.
2. Adds new runs to experiments/runs.csv (one row per run) and recomputes all metrics.
3. Writes experiments/curves.csv (AUROC + training loss per validation epoch) for figures, and
   experiments/summary.csv (each experiment averaged over its seeds: mean ± std, paired Δ vs baseline).
4. Regenerates the results table in experiments/EXPERIMENTS.md.

Runs with `score_ablation: true` also log the same trained model scored with the C2 / C3 test-time
variants; each variant becomes its own row (column `variant`). Variants added later by re-scoring saved
checkpoints (tools/rescore_checkpoints.py) are read from results/<run>/rescore.log.

To remove a run from the tracker, move its results/<timestamp>/ folder into results/_archived/
(rows whose log no longer exists are dropped).
"""
import csv
import glob
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
RUNS_CSV = os.path.join(EXP, "runs.csv")

VAL_RE = re.compile(r"\((\w+)\): Epoch: (\d+), image auroc: ([0-9.]+)(?:, pixel_auroc: ([0-9.]+))?")
LOSS_RE = re.compile(r"Epoch: \[(\d+)/\d+\]\s+Iter: \[\d+/\d+\]\s+Loss [0-9.]+ \(([0-9.]+)\)")
VARIANT_RE = re.compile(r"\((\w+)\) variant ([\w.]+), Epoch: (\d+), image auroc: ([0-9.]+)(?:, pixel_auroc: ([0-9.]+))?")
DECL_RE = re.compile(r"score variant ([\w.]+) \| type: (\w+) \| change: ([\w+]+) \| description: (.+)$")
TYPE_ORDER = {"baseline": 0, "major": 1, "variation": 2}

META_FIELDS = ["run_id", "dataset", "type", "change", "description", "seed", "config", "log", "date", "variant"]
METRIC_FIELDS = ["mean_last3", "last", "best", "best_epoch", "delta_vs_baseline", "pixel_mean_last3"]


def find(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def parse_log(path, dataset, variant=""):
    """Validation AUROC per epoch and the training loss logged closest before each validation.
    With `variant`, the AUROC of that scoring variant (score_ablation runs) instead of the main score."""
    vals, loss = [], {}
    rescore = os.path.join(os.path.dirname(path), "rescore.log")
    if variant and os.path.exists(rescore) and not any(
            VARIANT_RE.search(l) and VARIANT_RE.search(l).group(2) == variant
            for l in open(path, encoding="utf-8", errors="replace")):
        path = rescore          # this variant was only scored later, from the saved checkpoints
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if variant:
                m = VARIANT_RE.search(line)
                if m and m.group(1) == dataset and m.group(2) == variant:
                    vals.append((int(m.group(3)), float(m.group(4)), float(m.group(5)) if m.group(5) else None))
                    continue
            else:
                m = VAL_RE.search(line)
                if m and m.group(1) == dataset:
                    vals.append((int(m.group(2)), float(m.group(3)), float(m.group(4)) if m.group(4) else None))
                    continue
            m = LOSS_RE.search(line)
            if m:
                loss[int(m.group(1))] = float(m.group(2))  # running average reported at that epoch
    return vals, loss


def discover_new_runs(known):
    """known: set of (log, variant) pairs already in runs.csv."""
    new = []
    for log in sorted(glob.glob(os.path.join(ROOT, "results", "*", "logger.log"))):
        rel = os.path.relpath(log, ROOT).replace("\\", "/")
        with open(log, encoding="utf-8", errors="replace") as f:
            head = f.read(20000)
        name = find(r"'exp_name': '([^']+)'", head)
        if name is None:                                   # not an experiment config
            continue
        if find(r"epochs=(\w+)", head) not in (None, "None"):  # smoke test (--epochs override)
            continue
        dataset = find(r"'train_dataset': '(\w+)'", head)
        n_epochs = int(find(r"'epoch': (\d+)", head))
        vals, _ = parse_log(log, dataset)
        if not vals or vals[-1][0] < n_epochs:              # unfinished / crashed
            continue
        seed = find(r"seed=(\w+)", head)
        row = {
            "run_id": f"{name}_s{seed}",
            "dataset": dataset,
            "type": find(r"'exp_type': '([^']+)'", head),
            "change": find(r"'exp_change': '([^']+)'", head),
            "description": find(r"'exp_description': ['\"](.+?)['\"](?:,|\})", head),
            "seed": seed,
            "config": find(r"config_path='([^']+)'", head),
            "log": rel,
            "date": find(r"^\[(\d{4}-\d\d-\d\d)", head),
            "variant": "",
        }
        if (rel, "") not in known:
            new.append(row)
        # scoring variants of the same trained model (logged during training, or re-scored later)
        decls = {}
        for path in (log, os.path.join(os.path.dirname(log), "rescore.log")):
            if os.path.exists(path):
                with open(path, encoding="utf-8", errors="replace") as f:
                    for m in map(DECL_RE.search, f):
                        if m:
                            decls.setdefault(m.group(1), m.groups())
        for v, typ, change, desc in decls.values():
            if (rel, v) in known:
                continue
            if row["type"] == "baseline":
                new.append(dict(row, run_id=f"{dataset}_{v}_s{seed}", type=typ, change=change,
                                description=desc.strip(), variant=v))
            else:   # e.g. the C1 model scored with C2+C3
                new.append(dict(row, run_id=f"{name}+{v}_s{seed}", type=typ, change=f"{row['change']}+{change}",
                                description=f"{row['description']}; scored with {desc.strip()}", variant=v))
    return new


def main():
    rows = []
    if os.path.exists(RUNS_CSV):
        with open(RUNS_CSV, newline="", encoding="utf-8") as f:
            rows = [{k: r.get(k) or "" for k in META_FIELDS} for r in csv.DictReader(f)]
    rows = [r for r in rows if os.path.exists(os.path.join(ROOT, r["log"]))]   # archived runs drop out
    new = discover_new_runs({(r["log"], r["variant"]) for r in rows})
    rows += new

    curves = []
    for r in rows:
        vals, loss = parse_log(os.path.join(ROOT, r["log"]), r["dataset"], r["variant"])
        imgs = [v[1] for v in vals]
        b = max(range(len(imgs)), key=imgs.__getitem__)
        r.update(mean_last3=round(100 * statistics.mean(imgs[-3:]), 2), last=round(100 * imgs[-1], 2),
                 best=round(100 * imgs[b], 2), best_epoch=vals[b][0])
        pix = [v[2] for v in vals if v[2] is not None]   # pixel AUROC (BUSI only)
        r["pixel_mean_last3"] = round(100 * statistics.mean(pix[-3:]), 2) if pix else ""
        for ep, img, pix in vals:
            curves.append({"run_id": r["run_id"], "dataset": r["dataset"], "seed": r["seed"], "epoch": ep,
                           "image_auroc": img, "pixel_auroc": "" if pix is None else pix,
                           "train_loss": loss.get(ep, "")})

    # delta vs the baseline run of the same dataset and seed
    base = {(r["dataset"], r["seed"]): r["mean_last3"] for r in rows if r["type"] == "baseline"}
    for r in rows:
        b = base.get((r["dataset"], r["seed"]))
        r["delta_vs_baseline"] = "" if r["type"] == "baseline" or b is None else round(r["mean_last3"] - b, 2)

    rows.sort(key=lambda r: (r["dataset"], TYPE_ORDER.get(r["type"], 9), r["change"], r["run_id"]))
    write_csv(RUNS_CSV, rows, META_FIELDS[:6] + METRIC_FIELDS + META_FIELDS[6:])
    write_csv(os.path.join(EXP, "curves.csv"), curves,
              ["run_id", "dataset", "seed", "epoch", "image_auroc", "pixel_auroc", "train_loss"])
    summary = summarize(rows)
    rnd = lambda v: round(v, 2) if isinstance(v, float) else v
    write_csv(os.path.join(EXP, "summary.csv"), [{k: rnd(v) for k, v in x.items()} for x in summary],
              list(summary[0].keys()))
    update_markdown(summary)
    print(f"{len(rows)} runs in experiments/runs.csv ({len(new)} new); curves.csv, summary.csv and EXPERIMENTS.md updated")
    for r in new:
        print("  added:", r["run_id"])


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    """Average the runs of each experiment over seeds. Δ is paired: each run minus the baseline run of the
    same dataset and seed, then averaged (± std over seeds). One dict per experiment, in table order."""
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        groups = {}
        for r in rows:
            if r["dataset"] == ds:
                groups.setdefault(r["run_id"].rsplit("_s", 1)[0], []).append(r)
        base = [g for g in groups.values() if g[0]["type"] == "baseline"]
        base_by_seed = {r["seed"]: r["mean_last3"] for r in base[0]} if base else {}
        for name, g in groups.items():
            m = [r["mean_last3"] for r in g]
            pix = [r["pixel_mean_last3"] for r in g if r["pixel_mean_last3"] != ""]
            paired = [r["mean_last3"] - base_by_seed[r["seed"]] for r in g if r["seed"] in base_by_seed]
            sd = lambda v: statistics.stdev(v) if len(v) > 1 else ""
            out.append({
                "dataset": ds, "experiment": name, "type": g[0]["type"], "change": g[0]["change"],
                "description": g[0]["description"], "n_seeds": len(g), "seeds": " ".join(r["seed"] for r in g),
                "mean_last3": statistics.mean(m), "std_last3": sd(m),
                "delta_paired": "" if g[0]["type"] == "baseline" or not paired else statistics.mean(paired),
                "delta_paired_std": "" if g[0]["type"] == "baseline" else sd(paired),
                "n_better": "" if g[0]["type"] == "baseline" else sum(d > 0 for d in paired),
                "pixel_mean_last3": statistics.mean(pix) if pix else "", "pixel_std": sd(pix) if pix else "",
                "last": statistics.mean(r["last"] for r in g), "best": statistics.mean(r["best"] for r in g),
                "best_epoch": g[0]["best_epoch"] if len(g) == 1 else "",
            })
    return out


def update_markdown(summary):
    """One table per dataset; runs of the same experiment (different seeds) are averaged (mean ± std)."""
    pm = lambda v, s: f"{v:.1f}" + (f" ± {s:.1f}" if s != "" else "")
    out = []
    for ds in sorted({x["dataset"] for x in summary}):
        xs = [x for x in summary if x["dataset"] == ds]
        has_pix = any(x["pixel_mean_last3"] != "" for x in xs)
        out.append(f"\n### {ds}\n")
        out.append("| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline (paired) | Better than baseline | Last | Best (epoch) |"
                   + (" Pixel AUROC (mean last 3) |" if has_pix else ""))
        out.append("|---|---|---|---|---|---|---|---|---|---|" + ("---|" if has_pix else ""))
        for x in xs:
            delta = "—" if x["delta_paired"] == "" else (f"{x['delta_paired']:+.1f}"
                                                         + (f" ± {x['delta_paired_std']:.1f}" if x["delta_paired_std"] != "" else ""))
            better = "—" if x["n_better"] == "" else f"{x['n_better']}/{x['n_seeds']} seeds"
            best = f"{x['best']:.1f}" + (f" ({x['best_epoch']})" if x["best_epoch"] != "" else "")
            out.append(f"| {x['experiment']} | {x['type']} | {x['change']} | {x['description']} | "
                       f"{x['seeds'].replace(' ', ', ')} | **{pm(x['mean_last3'], x['std_last3'])}** | {delta} | {better} | "
                       f"{x['last']:.1f} | {best} |"
                       + (f" {pm(x['pixel_mean_last3'], x['pixel_std'])} |" if x["pixel_mean_last3"] != "" else (" |" if has_pix else "")))
    path = os.path.join(EXP, "EXPERIMENTS.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    s, e = "<!-- AUTO-RESULTS:START -->", "<!-- AUTO-RESULTS:END -->"
    i, j = text.index(s) + len(s), text.index(e)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text[:i] + "\n" + "\n".join(out) + "\n" + text[j:])


if __name__ == "__main__":
    main()
