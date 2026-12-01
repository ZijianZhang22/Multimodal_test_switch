# Wrong-image correspondence negative control

This experiment tests **whether correct image-text correspondence matters** for third-language French visual retrieval.

For each image budget (200 or 400), the *correct* ZH/DE visual anchor models reproduce the previous sweep. A **negative control** uses the exact same images, source ZH/DE texts, text anchors, 50/350/850 French text-link splits, initial models, `prior=0.02`, `cross_weight=0.1`, and held-out 1,000-image test set, but assigns every selected training description a **different, incorrect** image. One shared no-fixed-point permutation is applied to both ZH and DE image targets, preserving the true ZH-DE text correspondence and the joint cross-language term.

No direct FR-image pair is used for fitting. However, French bilingual links are constructed using common underlying image IDs; this is not complete freedom from indirect visual-associated metadata. All conclusions are exploratory and based on a fixed test set.

**Important controls:** The script FAILS if base, matched and matched_joint outputs disagree with the previous `fr_pair_budget_sweep_extended/retrieval.csv` for any metric (R@1/R@5/R@10), and audits all image permutations (zero correct assignments, identical image sets). Each image budget uses five independent deterministic wrong-permutation repetitions by default; no negative control is selected by test accuracy. Image pools are training-only.

```bash
cd /workspace/Multimodal_test_switch
git pull --ff-only origin experiment/vlm-unsupervised-a-b
SEEDS=0 FR_BUDGETS='50 350 850' IMAGE_BUDGETS='200 400' SHUFFLES=5 \
REFERENCE=/workspace/fr_pair_budget_sweep_extended/retrieval.csv \
OUT=/workspace/fr_wrong_image_control_v1 \
bash missing_visual_multipath/run_wrong_image.sh
```

Outputs:
- `retrieval.csv`: every condition, FR→Image R@1/5/10.
- `shuffle_summary.csv`: correct vs shuffled **mean/min/max** over repetitions.
- `paired_differences.csv`: paired query bootstrap comparisons.
- `split_and_drift_audit.csv`: image permutation hashes, no-fixed-point verification, pivot drifts.
- `protocol.json`: settings and SHA-256 of previous result file.

If correct and shuffled are similar, the gain may not depend on accurate image correspondence (e.g. regularization, marginal distribution, or text geometry). If correct consistently exceeds both shuffled and Base, it supports the claim that **genuine visual correspondence** is contributing useful information.
