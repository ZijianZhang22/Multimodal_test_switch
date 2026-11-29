# Confidence-weighted Visual Rosetta3 + Self-Learning

This is a **new, independent experiment** in `multilingual_rosetta/`. It does **not** modify existing `visual_anchor/rosetta3.py`, its previous checkpoints, the VQA pipeline, or any pretrained model parameters.

## Motivation and stages

The 50-pair Flickr8K-CN pilot reported Chinese L→E R@1 **31.4%** (Text-only) vs **34.5%** (Visual Joint), and German L→E **19.9%** vs **22.1%**, on the previously inspected 1,000-image test. Caption-bank control was **32.9%** in Chinese and **22.2%** in German. These are preliminary single-seed results, **not** the results of this new experiment. The aim is to determine if confidence filtering and refreshed pseudo-pair dictionaries outperform standard Visual Joint and its caption control.

1. **Original Joint baseline:** same original `WassersteinProcrustes3`, source→English CLIP 128D shared pivot, Hungarian matching, frozen source/English/image encoders, fixed `N` bilingual anchor IDs.
2. **Extra-steps Joint control:** start from the baseline map and do exactly `EXTRA_STEPS` more Hungarian/Procrustes updates with no confidence screening. Without this, any apparent improvement might only be additional iterations.
3. **Confidence-weighted Visual Joint:** same initialization/anchor/pools/additional steps as (2); accept only reciprocal-nearest Hungarian matches with a positive margin over the second best row **and** column competitor. Retain the strongest `CONF_FRACTIONS` fraction. Weight each by `margin / (temperature + margin)`. Contributions divide by the sampled batch size, **not by the weight sum**, so a tiny set of high-confidence pseudo-pairs cannot overwhelm the known paired anchor term.
4. **Self-Learning:** initialize from (3), mine mutual-nearest pairs from *entire train-only* source→English and source→image (or caption) pools. At each round, retain high-margin matches up to `MAX_PSEUDO`, recompute a Procrustes matrix from real anchors plus coverage-scaled pseudo-pairs, then refresh the pseudo dictionary for the next round. This is **iterative pseudo-dictionary self-learning**, not additional encoder training.

Two independent target-pool conditions run for (2)–(4): **visual** CLIP image features and **caption** English CLIP text features of exactly the same image bank. Text-only and the unchanged original Joint baselines are included. The image/text comparison is essential to test whether the improvement reflects visual structure instead of additional semantics.

## Data leakage / validation protocol

The original Flickr8K train pool contains 1,000 potential Chinese/English paired caption IDs. `VAL_SIZE=200` are sequestered as **train-derived validation pairs**, and excluded from source and target PCA **fit** and all supervised alignment labels. Only `BUDGETS=50` (or your specified budget) paired IDs among the 800 remaining are revealed as true anchor pairs. Unpaired X/Y/Z matching pools are separate image-ID groups. The original publicly inspected 1,000-image Flickr test is **never loaded for this parameter comparison**. Validation R@1 is measured over only the 200 validation candidates, so **do not numerically compare it to the historical 1,000-candidate test R@1**.

**Subtlety:** In the original Flickr split, unpaired source captions, unpaired English captions, and visual-bank images refer to *different* images. Even perfect mutual-nearest matches across these groups are not verified true identity pairs; they are **semantic pseudo-pairs**. Do not claim that selected pairs are ground truth or that high matching confidence means semantic correctness.

German is NLLB-translated from English using an independent monolingual embedding encoder. The experiment studies *small disclosed bilingual-pair supervision*, not genuine low-resource German-language pretraining.

## RunPod: quick pilot

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b

# Reuse existing original Flickr CLIP and German feature .npz files.
# Run a quick plumbing pilot (NOT for hyperparameter selection):
LANGUAGES='zh de' BUDGETS=50 SEEDS=0 \
CONF_FRACTIONS='0.35' INITIAL_STEPS=10 EXTRA_STEPS=3 SELF_ROUNDS=2 \
OUT=/workspace/rosetta_confident_smoke \
bash multilingual_rosetta/run_confident_ot.sh
```

Then use an **independent** output directory for the validation comparison:

```bash
LANGUAGES='zh de' BUDGETS='10 50 200' SEEDS='0 1 2' \
CONF_FRACTIONS='0.35 0.65' \
INITIAL_STEPS=20 EXTRA_STEPS=10 SELF_ROUNDS=3 \
OUT=/workspace/rosetta_confident_validation_v1 \
bash multilingual_rosetta/run_confident_ot.sh
```

This reuses the **frozen encoder feature caches**, but deliberately **refits all Rosetta matrices** because withholding 200 of the prior training anchor IDs changes the PCA, known-anchor identities, and fitting protocol. Do not reuse an original checkpoint fitted using those validation pairs. **No VLM loading and no retranslation**.

### Outputs

| File | Meaning |
|---|---|
| `protocol.json` | Immutable input protocol and file SHA256s; rerunning changed settings in the same OUT is forbidden |
| `validation_results.csv` | Per-language/budget/seed/method R@1, R@5, R@10 on *train-derived validation IDs* |
| `validation_summary.csv` | Macro mean across selected languages and seeds |
| `paired_differences.csv` | Paired bootstrap CI and repair/harm counts vs original Joint, Text-only, and extra-steps control |
| `match_diagnostics.json` | Accepted mutual/Hungarian matches, margins, confidence weights, per-step W change |
| `cross_language_validation.csv` | Chinese↔German (optional French) retrieval without direct cross-language pair training |
| `*_b*_seed*.npz` | Trained 128D maps, means, and disclosed train/validation row IDs |

**Primary comparison:** `confidence_visual_f0.35` vs `joint_visual` **and** `extra_steps_visual`; `selflearn_visual_f0.35` vs `confidence_visual_f0.35`, plus corresponding `caption` arms. Pick fractions/weights only on train-derived validation and freeze before testing on an *independent* human-curated multilingual dataset.

### Limitations / status

- Confidence uses cosine mutual-NN margins as a **heuristic**, not calibrated probability of true semantic correspondence.
- Extra-step and confidence updates **approximate** Rosetta's OT assignment by reweighted finite-batch Hungarian Procrustes; they are not an exact globally optimal OT solution, nor a guaranteed monotonic optimization procedure.
- Full-pool self-learning is vulnerable to hubness, false positives, and semantic drift. Diagnostics are saved for auditing.
- `VAL_SIZE=200` produces a smaller candidate retrieval pool, and a multi-configuration sweep can overfit validation. Reserve a new dataset for final claims.
- Python algorithm tests and syntax checks passed locally; **real RunPod feature/model integration has not yet been run**. First run smoke to identify any dataset or environment issues.

## CPU tests

```bash
python -m unittest discover -s multilingual_rosetta/tests -v
python -m py_compile multilingual_rosetta/confident_ot.py multilingual_rosetta/run_confident_ot.py
bash -n multilingual_rosetta/run_confident_ot.sh
```

## Code audit update: paired-budget learning curves (2026-11-28)

The original run selected anchors separately via `rng.choice(train_ids, budget)`. Different
budgets for the same seed **were not nested**. This confounded changes in supervision
count with changes in which images were selected.

The corrected `run_confident_ot.py` uses one fixed per-seed random permutation of
the non-validation candidate IDs, then prefixes of 10/25/50/100/200 IDs. It audits
nesting and disjointness and writes `anchor_sets.json` alongside a separately
versioned `protocol.json`. Prior run outputs are **not comparable** as a nested
learning curve and must remain in their old directories.

For an economical **baseline-only** pair-budget curve (no self-learning):
```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b
RUN_MODE=baseline LANGUAGES='zh de' BUDGETS='10 25 50 100 200' \
SEEDS='0 1 2' DIM=128 LAMBDA_Z=0.5 INITIAL_STEPS=20 \
OUT=/workspace/rosetta_nested_pairs_baselines_v2 \
bash multilingual_rosetta/run_confident_ot.sh
```

Then inspect `learning_curve.csv` separately for ZH/DE and
`paired_differences.csv` for per-seed paired Visual–Text/Caption differences.
The third-pool `joint_caption` control remains a key diagnostic.

Only after the baseline learning curve is established, use
`RUN_MODE=all MAX_W_CHANGE=0.15` and a **different OUT** to investigate
confidence/self-learning. The cap applies only to post-initialization extra
refinement and self-learning, not the original 20-step Rosetta fit; it preserves
orthogonality and limits each additional matrix update's Frobenius norm.

Testing: the nested-prefix invariant and bounded-update behavior were checked
on local synthetic arrays. GitHub tests cover nested subset/disjointness,
orthogonality, and capped confidence/self-learning steps. Full RunPod GPU and
real-data end-to-end revalidation remain outstanding.

**Still-open methodological caveats:** validation uses only 200 retrieval
candidates (not a fresh held-out publication-quality dataset); weak 10-pair
initialization in 128D remains a problem; high cosine margin is NOT calibrated
semantic correctness; and the post-initialization "extra steps" update uses a
related but not bit-for-bit identical update normalization to the original
Rosetta implementation. Report methods as distinct algorithms, and avoid
attributing every difference only to confidence screening.
