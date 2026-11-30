# Same-dataset Multilingual Rosetta3: XM3600

## Why this experiment exists

The older pilot mixed a Chinese map fit on Flickr8K-CN with a German map
fit on Multi30K and evaluated ZH<->DE on XM3600. With 3,600 candidates,
the very low ZH->DE R@1 was confounded by dataset/source shift, candidate
count, independent natural descriptions, and errors in two maps.

This experiment trains and evaluates **both source maps using XM3600**, with
strict image-ID-level disjointness between training/validation/test sets.

Official dataset: https://google.github.io/crossmodal-3600/

**Important:** XM3600 is a scene-aligned multilingual caption dataset.
ZH, DE and EN are captions *about the same image*, generally human written.
They are not necessarily direct sentence translations. Training uses same-image
ZH–EN pairs and DE–EN pairs, not guaranteed word-for-word translations.

## Split and supervision

- 3,600 images (each has ZH, DE and EN descriptions)
- 2,200 **train** image IDs, 400 **validation**, 1,000 **test**.
- Train's internal disjoint image groups:
  - 300 candidate Chinese-English anchor image IDs
  - 300 candidate German-English anchor image IDs
  - 400 Chinese-only OT source image IDs
  - 400 German-only OT source image IDs
  - 400 English-only OT source image IDs
  - 400 English-caption / image visual bank IDs
- Chinese anchors: **50 for all comparisons**.
- German anchors: **50 versus 100**, nested by each random seed.
- Seeds: **0, 1, 2**. Methods: pairs_only, text_only, joint,
  joint_caption.
- ZH-English and DE-English anchor groups do **not** share image IDs:
  no direct ZH-DE parallel training examples are given to the optimizer.
- All PCA fit and image/text bank statistics use **train only**.
- Native CLIP English text and image encoders share model weights/version
  and a train-fitted PCA **projection**, but have separate modality means.
- No encoder fine-tuning. English and image CLIP source is
  `openai/clip-vit-base-patch32`, Chinese source is `text2vec-base-chinese`,
  German source is `deepset/gbert-base`.
- Model, preprocessing, source encoder and PCA are fixed across pair budgets.

## Run in RunPod

If the repository and Python environment are already present:

```bash
cd /workspace/Multimodal_test_switch
git switch experiment/vlm-unsupervised-a-b
git pull --ff-only origin experiment/vlm-unsupervised-a-b

# Recommended pilot: fit maps and inspect 400-image validation set
BUDGETS='50 100' SEEDS='0 1 2' EVAL_SPLIT=val \
OUT=/workspace/rosetta_xm3600_shared_v1 \
bash xm3600_shared/run_oneclick.sh

# Evaluate once on held-out test after protocol is frozen
BUDGETS='50 100' SEEDS='0 1 2' EVAL_SPLIT=test \
OUT=/workspace/rosetta_xm3600_shared_v1 \
bash xm3600_shared/run_oneclick.sh
```

A 1-seed smoke test:

```bash
BUDGETS='50 100' SEEDS=0 EVAL_SPLIT=val \
OUT=/workspace/rosetta_xm3600_smoke \
bash xm3600_shared/run_oneclick.sh
```

Initial setup downloads **captions.zip** and **images.tgz** from the official
XM3600 release. The image archive can be large; sufficient /workspace
storage and access to the official hosting are required. Downloaded files
and frozen embeddings cache under `xm3600_shared/data` and are reused.
Previously fitted `xm3600_shared/outputs` maps are reused when compatible.

RunPod users should keep the Pod **running**. A shell disconnect alone
can terminate a foreground run; for robust execution use, e.g.:

```bash
nohup env BUDGETS='50 100' SEEDS='0 1 2' EVAL_SPLIT=val \
  OUT=/workspace/rosetta_xm3600_shared_v1 \
  bash xm3600_shared/run_oneclick.sh \
  > /workspace/rosetta_xm3600_shared.log 2>&1 < /dev/null &
echo $!
tail -f /workspace/rosetta_xm3600_shared.log
```

## Interpretation

Compare **ZH-EN**, **DE-EN**, **ZH-DE** on the SAME 1,000 test
candidates. R@1 will not be directly comparable to historical Flickr8K-CN
even when candidate counts are the same because captions differ.

Also compare **ZH-I**, **DE-I**, **EN-I** to diagnose whether image
retrieval is bottlenecked by the CLIP PCA/centering (EN-I) or by learned
language mappings (ZH-I / DE-I).

Report the difference of `joint` and `text_only` alongside the matched
same-image `joint_caption` control. A Visual Joint advantage of a few
retrieval instances without CI support is only an exploratory observation.

Files:
- `val_retrieval.csv`, `test_retrieval.csv` (when evaluated)
- `val_paired_differences.csv`, `test_paired_differences.csv`
- `val_mined_examples.csv`, `test_mined_examples.csv`
- `split_manifest.json` and `protocol.json` (split audits)
- `maps/*.npz` reusable fitted maps

The previous Multi30K code remains unchanged for a future **cross-dataset
transfer** ablation. This new suite is a controlled same-dataset comparison.
