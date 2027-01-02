"""Regenerate the README result tables from a run_benchmark.py CSV.

Rewrites, in place, for the platform given by --platform:

  apple (default)
    benchmark/README.md  the Apple results table (small models), the adult
                         pipeline's engine-only table and the footprint table
    README.md            the Performance table (the same table)
  linux
    benchmark/README.md  the Linux results table (small models) and the table
                         of medium and large models

Every cell where ORT is faster than OMLE is bolded on the ORT side and marked
with a visible dagger (†), and a note under the table lists those cells. The
note is plain text, so it renders in any Markdown viewer. The prose around the
tables quotes figures by hand: check it against the printed summary.

    python3 gen_readme_tables.py results/results_YYYYMMDD_HHMMSS.csv
    python3 gen_readme_tables.py run.csv --platform linux
    python3 gen_readme_tables.py run.csv --no-runtime-readme
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_BENCH = Path(__file__).resolve().parent
BATCHES = [1, 10, 100, 1000, 10000]

# (framework, task, row label), in table order.
MODELS = [
    ("xgboost", "regression", "xgb/regression"),
    ("xgboost", "binary", "xgb/binary"),
    ("xgboost", "multiclass", "xgb/multiclass"),
    ("xgboost", "mnist", "xgb/mnist"),
    ("lgbm", "regression", "lgbm/regression"),
    ("lgbm", "binary", "lgbm/binary"),
    ("lgbm", "multiclass", "lgbm/multiclass"),
    ("lgbm", "mnist", "lgbm/mnist"),
    ("rf", "regression", "sklearn-rf/regression"),
    ("rf", "binary", "sklearn-rf/binary"),
    ("rf", "multiclass", "sklearn-rf/multiclass"),
    ("linear", "regression", "sklearn-linear/regression"),
    ("linear", "binary", "sklearn-linear/binary"),
    ("linear", "multiclass", "sklearn-linear/multiclass"),
    ("pipeline", "adult", "adult pipeline"),
]

# The heading each platform's table sits under in benchmark/README.md.
PLATFORMS = {"apple": "### Apple M3 Pro\n", "linux": "### Linux x86-64\n"}


def load(csv_path: Path) -> pd.DataFrame:
    d = pd.read_csv(csv_path)
    d["native"] = d[["nat_sk_min_us", "nat_bp_min_us"]].min(axis=1)
    d["omle"] = d[["omle_model_min_us", "omle_session_min_us"]].min(axis=1)
    return d


def us(x: float) -> str:
    return f"{x / 1000:.2f} ms" if x >= 1000 else f"{x:.1f} µs"


def batch_label(b: int) -> str:
    return f"{b:,}".replace(",", " ")


def cell(r) -> tuple[str, bool]:
    """'ORT / OMLE' speedups over native, the faster bold; ORT wins get †."""
    o, m = r.native / r.ort_min_us, r.native / r.omle
    if o > m:
        return f"**{o:.2f}x** † / {m:.2f}x", True
    return f"{o:.2f}x / **{m:.2f}x**", False


def row(d, fw, task, size, b):
    return d[(d.framework == fw) & (d.task == task) & (d["size"] == size)
             & (d.batch_size == b)].iloc[0]


def engine_only(d) -> str:
    out = ["| Batch | small: ORT / OMLE | medium: ORT / OMLE | large: ORT / OMLE |",
           "|------:|---:|---:|---:|"]
    flagged = []
    for b in BATCHES:
        cells = []
        for size in ["small", "medium", "large"]:
            r = row(d, "pipeline", "adult", size, b)
            o, m = r.ort_prepared_min_us, r.omle_prepared_min_us
            if o < m:
                cells.append(f"**{us(o)}** † / {us(m)}")
                flagged.append(f"{size} at batch {batch_label(b)}")
            else:
                cells.append(f"{us(o)} / **{us(m)}**")
        out.append(f"| {batch_label(b)} | " + " | ".join(cells) + " |")
    if flagged:
        out += ["", "† ORT faster: " + "; ".join(flagged) + ". A batch size that is"
                " not a multiple of eight leaves rows outside OMLE's eight-row"
                " groups, and those go through the forest one row at a time, at"
                " about twice the cost per row. Measured on its own the gap is"
                " about 2%; within a full run it reads larger, as cells this small"
                " vary by more than that between runs."]
    return "\n".join(out)


def footprint(d) -> str:
    lab = {"xgboost": "xgb", "lgbm": "lgbm", "rf": "sklearn-rf",
           "linear": "sklearn-linear", "pipeline": "sklearn"}

    def kb(x):
        return f"{x / 1024:.1f} MB" if x >= 1024 else f"{x:.0f} KB"

    def smaller(a, b, fa, fb):
        """Format a pair, bolding the smaller; equal values stay plain."""
        sa, sb = fa(a), fb(b)
        if b < a:
            sb = f"**{sb}**"
        elif a < b:
            sa = f"**{sa}**"
        return sa, sb

    rows = ["| Model | native | `.onnx` | `.omle` | ORT RSS | OMLE RSS |",
            "|-------|-------:|--------:|--------:|--------:|--------:|"]
    mb = lambda x: f"{x:.1f} MB"  # noqa: E731
    for fw in ["xgboost", "lgbm", "rf", "linear", "pipeline"]:
        groups = d[d.framework == fw].groupby(["framework", "task", "size"], sort=False)
        for (_, task, size), g in groups:
            r = g.iloc[0]
            onnx, omle = smaller(r.onnx_file_kb, r.omle_file_kb, kb, kb)
            ort_rss, omle_rss = smaller(max(r.ort_load_delta_mb, 0),
                                        max(r.omle_load_delta_mb, 0), mb, mb)
            name = (f"adult/{size}" if fw == "pipeline" else
                    f"{lab[fw]}/{task}" if fw == "linear" else f"{lab[fw]}/{task}/{size}")
            rows.append(f"| {name} | {kb(r.native_file_kb)} | {onnx} | {omle} | "
                        f"{ort_rss} | {omle_rss} |")
            # A run without MNIST large (it was once left out for memory) keeps
            # its row, marked as not run.
            if (fw in ("xgboost", "lgbm") and task == "mnist" and size == "medium"
                    and not ((d.framework == fw) & (d.task == "mnist")
                             & (d["size"] == "large")).any()):
                rows.append(f"| {lab[fw]}/mnist/large | — | — | — | — | — |")
    return "\n".join(rows)


def performance_table(d) -> str:
    """One row per small model: the table of each platform."""
    out = ["| Model | " + " | ".join(f"batch {batch_label(b)}" for b in BATCHES) + " |",
           "|-------|" + "|".join("----------:" for _ in BATCHES) + "|"]
    flagged = []
    for fw, task, label in MODELS:
        cells = []
        for b in BATCHES:
            r = row(d, fw, task, "small", b)
            text, ort_wins = cell(r)
            cells.append(text)
            if ort_wins:
                flagged.append(f"{label} at batch {batch_label(b)}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    if flagged:
        out += ["", "† ORT faster: " + "; ".join(flagged) + "."]
    return "\n".join(out)


def larger_models(d) -> str:
    """Medium and large models at batch 10 000, one row per model."""
    out = ["| Model | medium | large |", "|-------|-------:|------:|"]
    flagged = []
    for fw, task, label in MODELS:
        if fw == "linear":  # small only
            continue
        cells = []
        for size in ["medium", "large"]:
            text, ort_wins = cell(row(d, fw, task, size, 10000))
            cells.append(text)
            if ort_wins:
                flagged.append(f"{label} {size}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    if flagged:
        out += ["", "† ORT faster: " + "; ".join(flagged) + "."]
    return "\n".join(out)


def splice(text: str, start: str, end: str, new: str) -> str:
    """Replace text from `start` up to (not including) `end`."""
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new + text[j:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path, help="CSV written by run_benchmark.py")
    p.add_argument("--platform", choices=sorted(PLATFORMS), default="apple",
                   help="which platform's tables the CSV is for (default: apple)")
    p.add_argument("--readme", type=Path, default=_BENCH / "README.md",
                   help="benchmark README to update (default: benchmark/README.md)")
    p.add_argument("--runtime-readme", type=Path, default=_BENCH.parent / "README.md",
                   help="top-level README whose Performance table to update")
    p.add_argument("--no-runtime-readme", action="store_true",
                   help="leave the top-level README alone")
    args = p.parse_args()
    d = load(args.csv)

    s = args.readme.read_text()
    i = s.index(PLATFORMS[args.platform])
    s = s[:i] + splice(s[i:], "| Model | batch 1 | batch 10 |", "\n\n###",
                       performance_table(d))
    if args.platform == "apple":
        s = splice(s, "| Batch | small: ORT / OMLE |",
                   "\n\n## Footprint", engine_only(d))
        s = splice(s, "| Model | native | `.onnx` | `.omle` | ORT RSS | OMLE RSS |",
                   "\n\n**On disk `.omle`", footprint(d))
    else:
        s = splice(s, "| Model | medium | large |", "\n\nOMLE is ahead of the native",
                   larger_models(d))
    args.readme.write_text(s)
    print(f"updated {args.readme}")

    if args.platform == "apple" and not args.no_runtime_readme:
        s = args.runtime_readme.read_text()
        s = splice(s, "| Model | batch 1 | batch 10 |", "\n\n**OMLE is ahead of ONNX Runtime",
                   performance_table(d))
        args.runtime_readme.write_text(s)
        print(f"updated {args.runtime_readme}")

    # Every ORT win in the run, all sizes: the prose quotes these by hand.
    w = d[d.native / d.ort_min_us > d.native / d.omle]
    print(f"ORT faster in {len(w)} of {len(d)} cells:")
    for r in w.itertuples():
        print(f"  {r.framework}/{r.task}/{r.size} batch {r.batch_size}: "
              f"ORT {r.ort_min_us:.1f} µs, OMLE {r.omle:.1f} µs")
    a = d[d.framework == "pipeline"]
    eng = [(r.size, r.batch_size) for r in a.itertuples()
           if r.ort_prepared_min_us < r.omle_prepared_min_us]
    print(f"adult engine-only, ORT faster: {eng or 'none'}")
    print(f"correctness: {'all pass' if d.correctness_pass.min() == 1 else 'FAILURES'}")


if __name__ == "__main__":
    main()
