"""Summarize completed per-run EER values without hiding missing evaluations."""
import argparse
import json
import re
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="outputs/reproduction_summary.md")
    args = parser.parse_args()
    root = Path(args.outputs)
    groups = {}
    for directory in sorted(root.glob("*_init*_data*")):
        match = re.fullmatch(r"(nomb|mb)_init(\d+)_data(\d+)", directory.name)
        if not match:
            continue
        method, init_seed, data_seed = match.groups()
        for dataset in ("la", "itw", "cf"):
            path = directory / f"summary_{dataset}.json"
            if not path.exists():
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            groups.setdefault((method, int(init_seed), int(data_seed)), {})[dataset] = (
                100.0 * summary["overall"]["eer"]
            )
    lines = [
        "# Reproduction summary", "",
        "| Method | Init seed | Data seed | LA EER (%) | ITW EER (%) | CodecFake EER (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (method, init_seed, data_seed), values in sorted(groups.items()):
        lines.append(
            f"| {method} | {init_seed} | {data_seed} | "
            + " | ".join(f"{values[d]:.3f}" if d in values else "MISSING"
                         for d in ("la", "itw", "cf")) + " |"
        )
    lines.extend(["", "## Five-seed ITW EER", "",
                  "| Method | Complete seeds | Mean (%) | Standard deviation (%) |",
                  "|---|---|---:|---:|"])
    for method in ("nomb", "mb"):
        values = [values["itw"] for (m, init, data), values in groups.items()
                  if m == method and init == data and init in (101, 202, 303, 404, 505)
                  and "itw" in values]
        mean = f"{statistics.mean(values):.3f}" if values else "MISSING"
        std = f"{statistics.stdev(values):.3f}" if len(values) > 1 else "MISSING"
        lines.append(f"| {method} | {len(values)}/5 | {mean} | {std} |")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
