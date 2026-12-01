# French missing-visual ablation: image supervision and regularization

Five conditions with **identical** data, seed, disjoint FR-ZH/FR-DE text links, and frozen
initial Rosetta maps:

| Condition | ZH/DE visual supervision | Frozen-map prior |
|---|---|---:|
| `base` | No extra image *pairs*: pretrained unpaired visual Rosetta | — |
| `matched_prior002` | 200 correctly matched image IDs, independent updates | 0.02 |
| `matched_joint_prior002` | 200 matched image IDs, joint ZH/DE refinement | 0.02 |
| `matched_prior0` | Same correct image IDs, independent updates | 0 |
| `matched_joint_prior0` | Same correct image IDs, joint ZH/DE refinement | 0 |

**French has 0 image-paired training examples in all conditions.** Its two text-link
maps are fitted from the same (disjoint) French↔Chinese / French↔German
train-caption pairs in every condition, and fused with equal 0.5/0.5 weights.
There is no French OT, graph consistency, or reliability weighting in this ablation.
The ZH/DE visual maps are independently reconstructed for each condition.
The joint version still has `cross_weight=0.1`: `prior=0` only disables
the frozen-map anchor, **not** the cross-language joint objective or orthogonality.

Run on an existing RunPod with the completed 128D Flickr8K baseline:

```bash
cd /workspace/Multimodal_test_switch
git pull --ff-only origin experiment/vlm-unsupervised-a-b

SEEDS=0 PIVOT_IMAGE_PAIRS=200 \
OUT=/workspace/fr_visual_pivot_ablation_seed0 \
bash missing_visual_multipath/run_visual_ablation.sh
```

Use `BASE_OUT=...` or `CLIP_WORK=...` to override paths.
To use more seeds, **first fit those same seed-specific pivot checkpoints**
with `flickr8k_mt_joint/run.sh`. Each seed requires matching original
map cache and baseline protocol settings.

Outputs:

- `retrieval.csv`: FR→Image, Image→FR, FR→ZH, FR→DE, FR→EN, with R@1/5/10.
- `paired_differences.csv`: paired per-query bootstrap comparison for R@1/5/10.
- `pivot_drift.csv`: normalized Frobenius drift from original ZH/DE Rosetta maps,
  frozen checkpoint hashes, supervision/audit counts.
- `protocol.json`: complete experiment recipe, refuses incompatible reruns.

A preliminary decision rule: compare `matched_joint_prior002` vs `base`
for **visual supervision transfer**, and `matched_joint_prior0` vs
`matched_joint_prior002` for the **effect of dropping the pivot anchor**.
The `base` condition is **not** image-free: the pre-trained `joint` maps
already used *unpaired image feature distributions*, just no matched image IDs.

All five runs use the same held-out test; treat these as exploratory ablations,
not a fresh blind final test. No visual supervision for French is asserted
only at the *French training stage*, not for the pivot languages.
