"""Analyze inference scores: overall + per-attack EER/ACC/AUC.

Usage: python analyze_results.py --scores add_llm/output/test_scores.json
"""
import argparse
import csv
import json

import numpy as np


def eer_from_scores(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    ths = np.sort(scores)
    fprs, fnrs = [], []
    for th in ths:
        pred = (scores >= th).astype(int)
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        tp = ((pred == 1) & (labels == 1)).sum()
        tn = ((pred == 0) & (labels == 0)).sum()
        fprs.append(fp / max(fp + tn, 1))
        fnrs.append(fn / max(fn + tp, 1))
    fprs, fnrs = np.array(fprs), np.array(fnrs)
    idx = np.argmin(np.abs(fprs - fnrs))
    return float((fprs[idx] + fnrs[idx]) / 2), fprs[idx], fnrs[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--meta", default="add_llm/data/test_meta.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = json.load(open(args.scores))
    scores, labels = data["scores"], data["labels"]

    # overall
    eer, fpr, fnr = eer_from_scores(list(scores.values()), list(labels.values()))
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(list(labels.values()), list(scores.values()))
    acc = ((np.array(list(scores.values())) >= 0).astype(int) == np.array(list(labels.values()))).mean()
    print(f"=== OVERALL (n={len(scores)}) ===")
    print(f"EER={eer*100:.3f}%  ACC={acc*100:.2f}%  AUC={auc*100:.2f}%")

    # per-attack EER: fake scores of this attack + ALL real scores as negatives
    meta = {}
    with open(args.meta) as f:
        for row in csv.DictReader(f):
            meta[row["path"]] = row["system_id"]
    real_scores = [s for n, s in scores.items() if labels[n] == 0]
    attacks = {}
    for name, s in scores.items():
        sid = meta.get(name, "?")
        attacks.setdefault(sid, []).append((s, labels[name]))
    print("=== PER-ATTACK EER (fake scores vs all real) ===")
    rows = []
    for sid in sorted(attacks):
        if sid == "-":
            continue
        s_list = [x[0] for x in attacks[sid]]
        e, _, _ = eer_from_scores(s_list + real_scores,
                                  [1] * len(s_list) + [0] * len(real_scores))
        rows.append((sid, e, len(s_list)))
    for sid, e, n in rows:
        print(f"{sid}: EER={e*100:.3f}%  (n={n})")
    mean_eer = np.mean([e for _, e, _ in rows])
    print(f"MEAN over {len(rows)} attacks: {mean_eer*100:.3f}%")

    if args.out:
        json.dump({"overall": {"eer": eer, "acc": acc, "auc": float(auc)},
                   "per_attack": [{"id": sid, "eer": e, "n": n} for sid, e, n in rows]},
                  open(args.out, "w"), indent=1)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
