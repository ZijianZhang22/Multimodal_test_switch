#!/usr/bin/env python3
"""One-process, matched-data visual-supervision/regularization ablation.

All five conditions:
  - reuse the same frozen Rosetta ZH/DE base checkpoints;
  - use the same image IDs for matched and matched_joint;
  - reuse identical disjoint FR-ZH / FR-DE fit and calibration splits;
  - give French ZERO paired-image training;
  - train only the two independently fitted text-pivot maps;
  - fuse the paths 50/50, without graph regularization or French OT.

Only ZH/DE pivot image supervision and its frozen-map prior are varied.
Output includes per-query paired bootstrap comparisons; no data-derived
hyperparameter selection is performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run import (
    PCA, anchored_pivots, build_projected, compare_hits, digest, fit_independent,
    fuse, load_french, load_pivot_ckpt, normalized_drift, pair_hits, project,
    split_anchor_indices, text_link_split, unit, validate_base, validate_sources,
    write_csv,
)

# Name, pivot supervision, prior coefficient. "base" performs no image update.
CONDITIONS = (
    ("base", "base", None),
    ("matched_prior002", "matched", 0.02),
    ("matched_joint_prior002", "matched_joint", 0.02),
    ("matched_prior0", "matched", 0.0),
    ("matched_joint_prior0", "matched_joint", 0.0),
)
DIRECTIONS = ("FR-I", "I-FR", "FR-ZH", "FR-DE", "FR-EN")


def conditions(regularized_prior):
    if regularized_prior <= 0 or not np.isfinite(regularized_prior):
        raise ValueError("Regularized prior must be finite and >0")
    return tuple(
        (name, supervision, regularized_prior if prior == 0.02 else prior)
        for name, supervision, prior in CONDITIONS
    )


def evaluate(fr, targets, ids):
    pairs = {
        "FR-I": (fr, targets["image"]),
        "I-FR": (targets["image"], fr),
        "FR-ZH": (fr, targets["zh"]),
        "FR-DE": (fr, targets["de"]),
        "FR-EN": (fr, targets["en"]),
    }
    return {name: pair_hits(q, t, ids, ids) for name, (q, t) in pairs.items()}


def compare_rows(seed, records, bootstrap):
    result = []
    comparisons = (
        ("matched_prior002", "base"),
        ("matched_joint_prior002", "matched_prior002"),
        ("matched_joint_prior002", "base"),
        ("matched_prior0", "matched_prior002"),
        ("matched_joint_prior0", "matched_joint_prior002"),
    )
    for direction in DIRECTIONS:
        for newer, older in comparisons:
            for recall in ("R@1", "R@5", "R@10"):
                delta = compare_hits(
                    records[newer][direction][recall],
                    records[older][direction][recall],
                    seed=seed + 1090,
                    repeats=bootstrap,
                )
                result.append({
                    "seed": seed,
                    "direction": direction,
                    "metric": recall,
                    "compared": newer,
                    "baseline": older,
                    **delta,
                })
    return result


def run(args):
    d, de, lock, _ = validate_sources(args.work, args.language_work, args.dim)
    fr, fr_path = load_french(args.language_work, d)
    base_protocol, base_path = validate_base(args, d, de, fr_path)
    target, pivot_data, pivot_pcas = build_projected(d, de, args.dim)

    # PCA is fitted only on French training features, once for all conditions.
    fr_pca = PCA(args.dim, 0).fit(np.vstack((fr["l_pair"], fr["l_pool"])))
    fr_pair = fr_pca.transform(fr["l_pair"])
    fr_test = fr_pca.transform(fr["e_test"])
    ids = d["e_test_ids"].astype(str)
    if not np.array_equal(ids, fr["e_test_ids"].astype(str)):
        raise ValueError("French evaluation IDs do not match English/image IDs")
    if not np.array_equal(ids, d["i_test_ids"].astype(str)):
        raise ValueError("Image evaluation IDs do not match French IDs")

    setting = {
        "name": "French visual-pivot transfer/anchor-prior ablation v1",
        "baseline_protocol_sha256": digest(base_path),
        "French_feature_sha256": digest(fr_path),
        "dim": args.dim,
        "seeds": args.seeds,
        "pivot_method": args.pivot_method,
        "image_pairs": args.pivot_image_pairs,
        "pivot_cross_weight": args.pivot_cross_weight,
        "pivot_joint_iterations": args.pivot_joint_iterations,
        "zh_budget": args.zh_budget,
        "de_budget": args.de_budget,
        "fr_pairs_per_path": args.fr_pairs,
        "cal_pairs_per_path": args.cal_pairs,
        "regularized_prior": args.regularized_prior,
        "condition_specs": [
            {"name": name, "supervision": supervision, "prior": prior}
            for name, supervision, prior in conditions(args.regularized_prior)
        ],
        "French_visual_training_pairs": 0,
        "French_OT_steps": 0,
        "fusion": "equal 0.5/0.5",
        "French_graph_consistency": 0,
        "evaluation": "fixed test, exploratory, no test-set hyperparameter tuning",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "protocol.json"
    if record.exists() and json.loads(record.read_text()) != setting:
        raise ValueError("OUT already contains a different protocol; use a new OUT")
    record.write_text(json.dumps(setting, indent=2, ensure_ascii=False))

    rows, comparisons, drift = [], [], []
    for seed in args.seeds:
        z_indices, d_indices = split_anchor_indices(
            len(d["l_pair"]), args.zh_budget, args.de_budget, seed
        )
        links = text_link_split(
            len(d["l_pair"]), np.r_[z_indices, d_indices],
            args.fr_pairs, args.cal_pairs, seed
        )
        zh_original, zh_file = load_pivot_ckpt(
            args.base_out, "zh", args.pivot_method, args.zh_budget,
            seed, z_indices, args.dim
        )
        de_original, de_file = load_pivot_ckpt(
            args.base_out, "de", args.pivot_method, args.de_budget,
            seed, d_indices, args.dim
        )
        # The same disjoint text links and original checkpoints apply to
        # all conditions; French is never fitted on image features.
        heldout_image = unit(target["i_test"] - target["image_mean"])
        by_condition = {}

        for name, supervision, prior in conditions(args.regularized_prior):
            args.pivot_condition = supervision
            args.pivot_prior = prior if prior is not None else args.regularized_prior

            zh, ger = anchored_pivots(
                args, d, lock, base_protocol, seed,
                zh_original, de_original, pivot_pcas, target
            )
            text_targets = {
                "zh": project(pivot_data["zh"]["pair"], zh),
                "de": project(pivot_data["de"]["pair"], ger),
            }
            maps = fit_independent(fr_pair, text_targets, links)
            fr_eval = fuse(fr_test, maps, np.array([0.5, 0.5]))
            targets = {
                "image": heldout_image,
                "zh": project(pivot_data["zh"]["test"], zh),
                "de": project(pivot_data["de"]["test"], ger),
                "en": unit(
                    target["e_test"] - 0.5 * (zh["mean_y"] + ger["mean_y"])
                ),
            }
            score = evaluate(fr_eval, targets, ids)
            by_condition[name] = score
            for direction, values in score.items():
                rows.append({
                    "seed": seed,
                    "condition": name,
                    "pivot_condition": supervision,
                    "image_prior": prior if prior is not None else "none",
                    "direction": direction,
                    "n": len(ids),
                    **{metric: float(hits.mean()) for metric, hits in values.items()},
                })
            drift.append({
                "seed": seed,
                "condition": name,
                "pivot_condition": supervision,
                "image_prior": prior if prior is not None else "none",
                "zh_pivot_drift": normalized_drift(zh_original["W"], zh["W"]),
                "de_pivot_drift": normalized_drift(de_original["W"], ger["W"]),
                "image_pairs_zh": args.pivot_image_pairs if supervision != "base" else 0,
                "image_pairs_de": args.pivot_image_pairs if supervision != "base" else 0,
                "French_image_pairs": 0,
                "fr_zh_fit_pairs": len(links["zh_fit"]),
                "fr_de_fit_pairs": len(links["de_fit"]),
                "FR_training_links_overlap": int(
                    bool(set(links["zh_fit"]) & set(links["de_fit"]))
                ),
                "FR_link_image_bank_overlap": int(
                    bool(
                        set(d["l_pair_ids"][np.concatenate(list(links.values()))])
                        & set(d["i_bank_ids"])
                    )
                ),
                "original_ZH_checkpoint_sha256": digest(zh_file),
                "original_DE_checkpoint_sha256": digest(de_file),
            })
            print(
                f"seed={seed}  {name:25s}  FR-I R@1={100*score['FR-I']['R@1'].mean():6.2f}%"
                f" R@10={100*score['FR-I']['R@10'].mean():6.2f}%"
                f"  FR-ZH R@1={100*score['FR-ZH']['R@1'].mean():6.2f}%"
                f" FR-DE R@1={100*score['FR-DE']['R@1'].mean():6.2f}%",
                flush=True
            )
            write_csv(args.out / "retrieval.csv", rows)
            write_csv(args.out / "pivot_drift.csv", drift)

        comparisons.extend(compare_rows(seed, by_condition, args.bootstrap))
        write_csv(args.out / "paired_differences.csv", comparisons)

    print("DONE:", args.out / "retrieval.csv", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "language-work", "base-out", "out", "data-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--pivot-method", default="joint",
                   choices=("joint", "text_only", "joint_caption", "pairs_only"))
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--zh-budget", type=int, default=50)
    p.add_argument("--de-budget", type=int, default=100)
    p.add_argument("--fr-pairs", type=int, default=50)
    p.add_argument("--cal-pairs", type=int, default=40)
    p.add_argument("--pivot-image-pairs", type=int, default=200)
    p.add_argument("--regularized-prior", type=float, default=0.02)
    p.add_argument("--pivot-cross-weight", type=float, default=0.1)
    p.add_argument("--pivot-joint-iterations", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--encode-batch", type=int, default=24)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
        or any(seed < 0 for seed in args.seeds)
        or min(args.dim, args.zh_budget, args.de_budget, args.fr_pairs,
               args.cal_pairs, args.pivot_image_pairs, args.pivot_joint_iterations,
               args.bootstrap, args.encode_batch) < 1
        or args.fr_pairs < 2 or args.cal_pairs < 2
        or not 2 <= args.pivot_image_pairs <= 500
        or not np.isfinite(args.regularized_prior)
        or args.regularized_prior <= 0
        or not np.isfinite(args.pivot_cross_weight)
        or args.pivot_cross_weight < 0):
        p.error("Invalid seed, budgets or image prior")
    for name in ("work", "language_work", "base_out", "out", "data_dir"):
        setattr(args, name, getattr(args, name).resolve())
    run(args)


if __name__ == "__main__":
    main()
