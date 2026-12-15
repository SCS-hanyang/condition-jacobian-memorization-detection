"""Strict evaluation of complete prompt-by-noise score grids."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


def evaluate(directory: Path, group_sizes=None, group_seed=0):
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["status"] != "completed":
        raise ValueError("Feature extraction is incomplete; metrics were not computed.")
    count = metadata["num_noises"]
    sizes = group_sizes or [n for n in (1, 4) if n <= count]
    if any(n <= 0 or n > count or count % n for n in sizes):
        raise ValueError("Each group size must divide the number of noises exactly.")
    variants = ["jc", "joint"] if metadata["variant"] == "both" else [metadata["variant"]]
    keys = [(category, i) for category, total in metadata["prompt_counts"].items()
            for i in range(total)]
    expected = {(category, i, j) for category, i in keys for j in range(count)}
    records = {}
    for line in (directory / "scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["category"], row["prompt_index"], row["noise_index"])
        if key not in expected or key in records:
            raise ValueError(f"Unexpected or duplicate score key: {key}")
        if row["noise_seed"] != metadata["seed"] + row["noise_index"]:
            raise ValueError(f"Inconsistent noise seed: {key}")
        records[key] = row
    if set(records) != expected:
        raise ValueError(f"Incomplete score grid: expected {len(expected)}, got {len(records)}.")
    labels = np.array([int(category == "memorized") for category, _ in keys])
    if set(labels) != {0, 1}:
        raise ValueError("Both prompt categories are required.")
    fields = ["jc_score"] if variants == ["jc"] else ["jx_score", "jc_score"]
    features = np.array([[[records[(category, i, j)][field] for field in fields]
                          for j in range(count)] for category, i in keys], dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite features cannot be evaluated.")
    rows, summary, boundaries = [], [], []
    for n in sizes:
        groups = np.random.default_rng(group_seed).permutation(count).reshape(-1, n)
        for variant in variants:
            group_rows = []
            for index, group in enumerate(groups):
                mean_features = features[:, group].mean(axis=1)
                if variant == "jc":
                    scores = mean_features[:, -1]
                else:
                    scaler = StandardScaler().fit(mean_features)
                    standardized = scaler.transform(mean_features)
                    model = LogisticRegression().fit(standardized, labels)
                    scores = model.decision_function(standardized)
                    boundaries.append({"n": n, "group": index,
                        "feature_order": ["jx_score", "jc_score"],
                        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                        "coefficient": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])})
                fpr, tpr, _ = roc_curve(labels, scores)
                row = {"variant": variant, "n": n, "group": index,
                       "noise_seeds": [metadata["seed"] + int(j) for j in group],
                       "auc": float(roc_auc_score(labels, scores)),
                       "tpr_at_1pct_fpr": float(tpr[fpr <= 0.01].max())}
                rows.append(row)
                group_rows.append(row)
            entry = {"variant": variant, "n": n, "groups": len(groups)}
            for metric in ("auc", "tpr_at_1pct_fpr"):
                values = np.array([r[metric] for r in group_rows])
                entry[metric + "_mean"] = float(values.mean())
                entry[metric + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            summary.append(entry)
            def display(metric):
                std = entry[metric + "_std"]
                return f"{entry[metric + '_mean']:.6f}" + (f" ± {std:.6f}" if std is not None else " (one group)")
            print(f"{variant:5s} n={n:3d}: AUC {display('auc')}; TPR@1%FPR {display('tpr_at_1pct_fpr')}")
    report = {"protocol": "Joint logistic regression fitted on the evaluated prompts; raw Jc for jc-only",
              "group_seed": group_seed, "fpr": 0.01, "summary": summary,
              "groups": rows, "joint_boundaries": boundaries}
    (directory / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (directory / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group-sizes", type=int, nargs="+")
    parser.add_argument("--group-seed", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.directory, args.group_sizes, args.group_seed)
