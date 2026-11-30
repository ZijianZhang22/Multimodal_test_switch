# Human-paired German–English Rosetta3 extension (Multi30K)

Research goal: Learn **German→English CLIP** maps with genuine published
German–English sentence pairs; hold the previously fitted **Chinese→English CLIP**
map fixed. Evaluate whether the composed ZH↔DE retrieval succeeds without
using **any direct Chinese–German training pair**, and whether visual-bank OT
outperforms text-only refinement.

## Data

- Training: official [Multi30K Task 1](https://github.com/multi30k/dataset),
  **train.en.gz** and **train.de.gz**, 29,000 row-aligned *human-translated*
  English–German captions. Source commit pinned to
  `a3d2e0d26b56f3846f66a952536ffed4e401d05a`.
- Evaluation: [Crossmodal-3600 / XM3600](https://google.github.io/crossmodal-3600/),
  **human-authored Chinese, German and English captions for 3,600 shared images**.
  By default sample 1,000 shared image IDs using a fixed seed. Only the *caption*
  ZIP is fetched; the huge image archive is unnecessary for text→text evaluation.
- Optional independent visual transfer: CIFAR-10 (official 10,000-image test),
  with no CIFAR-based training. Set `CIFAR_N=500` or `CIFAR_N=0` for all images.
- Frozen encoders: `deepset/gbert-base` attention-mask mean pooling,
  `shibing624/text2vec-base-chinese`, and `openai/clip-vit-base-patch32`.
  CLIP's exact model revision and original PCA must match existing Flickr8K work.

## Leakage control

- The 29,000 Multi30K train pairs are divided by fixed permutation:
  *18,000 anchor candidates* / *5,500 German-only OT pool* /
  *5,500 English-only OT pool*. These groups have disjoint rows.
- Anchors sampled as **nested prefixes** of one seed-specific permutation of
  the 18,000 candidates, for budgets 50, 200, 1,000 and 5,000.
- English/German *counterparts* in the disjoint OT pools are never used by
  alignment; their labels are hidden. These are still a potentially translatable
  corpus; unlike the synthetic NLLB pilot, the captions are human translations.
- The German PCA is fit once on the *entire training-side German corpus*, never
  on XM3600. English CLIP PCA and visual-bank features are inherited from
  original Flickr8K training assets and held fixed across budgets.
- Chinese map is **never retrained**; old 50-pair Chinese supervision remains.
- XM3600 captions and CIFAR data are never passed to the fit function.
- Existing Flickr8K Chinese maps may have seen Flickr-derived data, not XM3600;
  avoid claiming a strict no-pretraining-overlap guarantee across web corpora.

## Run on original RunPod repository checkout

```bash
cd /workspace/Multimodal_test_switch
git switch experiment/vlm-unsupervised-a-b
git pull --ff-only origin experiment/vlm-unsupervised-a-b

# Quick proof-of-plumbing: 2 German budgets, single mapping seed
BUDGETS='50 200' SEEDS=0 METHODS='pairs_only text_only joint' \
XM_COUNT=1000 OUT=/workspace/rosetta_multi30k_pilot \
bash multi30k_external/run_multi30k.sh

# Main comparison: German paired-data scaling, Chinese 50-pair map fixed
BUDGETS='50 200 1000 5000' SEEDS='0 1 2' \
XM_COUNT=0 OUT=/workspace/rosetta_multi30k_full \
bash multi30k_external/run_multi30k.sh

# Optional independent classification (uses CIFAR-10 images, not image-text pairs)
BUDGETS='50 200 1000 5000' SEEDS='0 1 2' CIFAR_N=500 XM_COUNT=1000 \
OUT=/workspace/rosetta_multi30k_classification \
bash multi30k_external/run_multi30k.sh
```

These are **fresh** experiment output directories. Running with different
configurations in the same `OUT` fails safely. Encoded frozen features are
cached under `multi30k_external/data/features/` across runs.

Optional: `METHODS='pairs_only text_only joint joint_caption'` requires a
matching original Chinese `joint_caption_0.npz`; the caption-bank third
modality control is strongly recommended before claiming visual-specific gains.

## Expected outputs

| Output | Meaning |
|---|---|
| `xm3600_retrieval.csv` | ZH↔DE, DE↔EN, ZH↔EN R@1/5/10 for every German budget, seed and method |
| `xm3600_paired_differences.csv` | paired image-ID bootstrap gains for visual vs text-only/caption control |
| `xm3600_mined_examples.csv` | selected **test-set diagnostics**, never pseudo-label training data |
| `cifar_classification.csv` | optional DE/ZH zero-shot accuracy, CLIP direct-language reference |
| `cifar_paired_differences.csv` | paired confidence intervals for classification |
| `maps/*.npz`, `protocol.json` | reusable German maps, anchor indices, source hashes & experimental config |

## Important interpretation

This experiment asks about **no direct ZH–DE training pairs**, **not**
fully unsupervised languages: both Chinese and German have some pairs with
English. XM3600 captions for the same image are *semantically related*, but
not necessarily literal translations; R@1 uses shared image ID relevance.

Both the Chinese and German maps aim at English CLIP coordinates; that
coordinate sharing makes compositional retrieval possible. No new
ZH→DE matrix needs to be *trained*. This pipeline instead compares
mapped ZH and DE caption embeddings in shared coordinates.

Multi30K does not supply a directly matched CLIP image bank that is disjoint
from all other fitting data; the visual regularizer uses the *original*
Flickr8K training visual bank and controls. If the full run succeeds,
an additional experiment with a Multi30K-specific image bank is possible
but requires auditing Flickr image overlap and image licensing.
