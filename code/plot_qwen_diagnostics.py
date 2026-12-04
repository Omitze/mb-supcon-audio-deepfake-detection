"""Plot reviewer-requested Qwen2-Audio training and embedding diagnostics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_mean(values, window=100):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def load_run(path):
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    geometry = [row for row in rows if "embedding_effective_rank" in row]
    logged_rank = np.asarray([row["embedding_effective_rank"] for row in geometry], dtype=float)
    rank = np.where(logged_rank < 0, -1.0 / logged_rank, logged_rank)
    return {
        "steps": np.asarray([row["step"] for row in rows]),
        "lm_loss": np.asarray([row["lm_loss"] for row in rows]),
        "supcon_loss": np.asarray([row["supcon_loss"] for row in rows]),
        "geometry_steps": np.asarray([row["step"] for row in geometry]),
        "effective_rank": rank,
        "cosine_std": np.asarray([row["embedding_cosine_std"] for row in geometry]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nomb", required=True, help="no-MB diagnostics.jsonl")
    parser.add_argument("--mb", required=True, help="MB-SupCon diagnostics.jsonl")
    parser.add_argument("--init-seed", type=int, default=None,
                        help="initialization seed; defaults to --data-seed")
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--output", required=True, help="output path without extension")
    args = parser.parse_args()

    runs = {
        "no-MB": (load_run(args.nomb), "#C44E52", "o"),
        "MB-SupCon": (load_run(args.mb), "#3178A7", "s"),
    }
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.83,
                        wspace=0.25, hspace=0.38)
    panels = [
        ("lm_loss", "(a) Language-model loss", "Cross-entropy loss", 100, False),
        ("supcon_loss", "(b) Supervised contrastive loss", "SupCon loss", 100, False),
        ("effective_rank", "(c) Embedding effective rank", "Effective rank", 1, True),
        ("cosine_std", "(d) Pairwise cosine spread", "Standard deviation", 1, True),
    ]
    for axis, (key, title, ylabel, window, geometry) in zip(axes.flat, panels):
        for label, (run, color, marker) in runs.items():
            if geometry:
                x = run["geometry_steps"]
                y = run[key]
                axis.plot(x, y, color=color, linewidth=1.8, marker=marker,
                          markersize=3.0, markevery=6, label=label)
            else:
                x = run["steps"]
                y = run[key]
                axis.plot(x, y, color=color, alpha=0.12, linewidth=0.6)
                smooth = rolling_mean(y, window)
                smooth_x = x[len(x) - len(smooth):]
                axis.plot(smooth_x, smooth, color=color, linewidth=1.8, label=label)
        axis.set_title(title)
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
               ncol=2, frameon=False)
    init_seed = args.init_seed if args.init_seed is not None else args.data_seed
    fig.suptitle(f"Qwen2-Audio diagnostics, initialization {init_seed} and data order {args.data_seed}",
                 fontsize=12, y=0.985)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    for label, (run, _, _) in runs.items():
        print(label, "effective_rank_range", float(run["effective_rank"].min()),
              float(run["effective_rank"].max()),
              "cosine_std_range", float(run["cosine_std"].min()),
              float(run["cosine_std"].max()))


if __name__ == "__main__":
    main()
