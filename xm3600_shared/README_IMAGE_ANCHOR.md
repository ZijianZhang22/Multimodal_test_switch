# XM3600: same-image anchors for Chinese↔German retrieval

## Research question

Can **paired image supervision** align independently pretrained Chinese and
German text embeddings through a shared frozen CLIP image space, when no
**direct Chinese↔German text loss** is used?

**Important label:** Using Chinese and German captions of **the same training
image** is **indirect Chinese–German supervision via image ID**. This is **not**
a fully unpaired multilingual alignment task. XM3600 captions describe common
images and are not necessarily exact sentence translations.

## Design

Builds upon the separate [same-dataset baseline](./README.md) in
`xm3600_shared/run.py`, which creates a deterministic split by image ID:

- 2,200 training image IDs, 400 validation, 1,000 unseen test.
- 300 Chinese–English text-anchor candidate images and a different 300
  German–English text-anchor candidate images.
- 400 Chinese OT pool, 400 German OT pool, 400 English OT pool.
- **400 disjoint visual-bank image IDs**, with paired Chinese + German captions
  available to this new experiment.

Chinese always has **50 ZH–EN paired image descriptions**; German has **50 or
100 DE–EN paired image descriptions** (nested within seed). These text-anchor
image IDs are **disjoint** from the image-supervision bank and evaluation IDs.

For image supervision we select the **same 50 or 100 visual-bank images** for
both languages. The two language encoders remain frozen, and each previously
learned orthogonal Rosetta3 map (`pairs_only`, `text_only`, `joint`,
`joint_caption`) receives a lightweight *train-only* refinement:

\[
W^*=\operatorname{polar}(\lambda W_{\text{base}}+X^\top I / n)
\]

where `X` are normalized, centered language features and `I` are the
corresponding centered CLIP image features; `lambda` is `PRIOR=0.02` by
default. This is **regularized orthogonal Procrustes**, *not* a claim that we
trained with CLIP contrastive loss. The mapping remains orthogonal; the
original source PCA, target PCA, and mean_x/mean_y are unchanged.

For **each** original method and budget, three conditions use identical
pretrained encoders and data:

1. `base`: unchanged Rosetta3 matrix; no supervised image-ID matching.
2. `matched`: add paired language→**correct image** Procrustes refinement.
3. `shuffled`: the **same number** of updates, but language→**wrong image**;
   Chinese and German have **different derangements** of image IDs.

A matched gain over `shuffled` as well as `base` is evidence in favor of
**actual paired image semantics**, not simply another fitting step.

## RunPod

```bash
cd /workspace/Multimodal_test_switch
git switch experiment/vlm-unsupervised-a-b
git pull --ff-only origin experiment/vlm-unsupervised-a-b

# Pilot: one seed, small validation candidate set (400 images)
BUDGETS='50 100' IMAGE_PAIRS='50 100' SEEDS=0 \
  EVAL_SPLIT=val OUT=/workspace/xm3600_image_anchor_pilot \
  bash xm3600_shared/run_image_anchor.sh

# Formal 3-seed validation (same method, same split)
BUDGETS='50 100' IMAGE_PAIRS='50 100' SEEDS='0 1 2' \
  EVAL_SPLIT=val OUT=/workspace/xm3600_image_anchor_val \
  bash xm3600_shared/run_image_anchor.sh

# Run once on the untouched 1000-image test, after model decisions are frozen.
# Same BASE_OUT is required to reuse TRAIN maps, not fit on the test set.
BUDGETS='50 100' IMAGE_PAIRS='50 100' SEEDS='0 1 2' \
  EVAL_SPLIT=test OUT=/workspace/xm3600_image_anchor_test \
  bash xm3600_shared/run_image_anchor.sh
```

`BASE_OUT` defaults to `/workspace/rosetta_xm3600_shared_baselines` and is
shared between runs; `OUT` is distinct for val and test. The launcher prepares
missing base maps and text/image feature caches with the existing XM3600
pipeline. On a fresh Pod, prepare the repository's
`visual_anchor/.venv-real` environment first.

For robust shell disconnects, launch with `nohup` and a log file, e.g.:

```bash
nohup env BUDGETS='50 100' IMAGE_PAIRS='50 100' SEEDS=0 \
  EVAL_SPLIT=val OUT=/workspace/xm3600_image_anchor_pilot \
  bash xm3600_shared/run_image_anchor.sh \
  > /workspace/xm3600_image_anchor.log 2>&1 < /dev/null &
echo $!
tail -f /workspace/xm3600_image_anchor.log
```

## Output

- `val_image_anchor_retrieval.csv`: paired ZH↔DE, ZH/DE→EN, ZH/DE→Image
  `R@1`, `R@5`, `R@10` for each seed/method/text budget/image budget/condition.
- `val_image_anchor_deltas.csv`: matched–base, matched–shuffled, and
  shuffled–base paired-bootstrap ΔR@1 (percentage points), 95% CI, repairs,
  harms (within-seed image bootstrap; multiple seeds should be summarized).
- `val_image_anchor_train_diagnostics.csv`: mean *training-pair* cosine before
  and after refinement (not test accuracy).
- `val_image_anchor_examples.csv`: qualitative held-out ZH→DE top matches.
- `protocol_image_anchor.json`: input base protocol hash and settings; refuses
  incompatible settings in the same output dir.

Substitute `test_...` for the held-out test run.

## Interpretation and caveats

- All English/text and visual feature geometry comes from *the same XM3600
  training distribution*, unlike the previous Flickr8K+Multi30K mixed pilot.
- Image-ID supervision reveals information relating the two languages through
  images; do not call it `zero direct or indirect ZH-DE pairs`.
- German and Chinese descriptions of one image can focus on different objects;
  success is defined by **same image ID**, not exact translation equivalence.
- The orthogonal refinement is a **new experiment**, not the original Rosetta3
  image-unpaired OT. Keep `joint` and `joint_caption` controls.
- `PRIOR` is a hyperparameter. Choose once using validation; do not tune it on
  the untouched test. No extra text anchor images or test image IDs enter the
  refinement.
- These results do not prove visual geometry yields beneficial unsupervised
  alignment; that is a distinct research question answered by the `joint`
  versus `joint_caption` / `text_only` baselines.

## Code verification

- Both source-to-image maps use **exactly the same selected visual-bank image IDs** in the matched condition.
- Image-negative control deranges image IDs *independently* for Chinese and German.
- Image, caption, and baseline-map feature caches are checked against training protocol hashes/model revisions before evaluation.
- Sanity tests check orthogonality, pair-budget nesting, derangement, and matched-train cosine monotonicity.
- These are static/mathematical checks. Full GPU dataset/model execution still needs to run on RunPod.
