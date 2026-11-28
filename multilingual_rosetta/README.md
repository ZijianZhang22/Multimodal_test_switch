# Multilingual Rosetta Geometry — Chinese / English / German / French / Images

**Purpose:** Representation alignment and **optional embedding-space steering**, not PaliGemma2 activation steering, caption-augmented VQA, or any generative evaluation. Reuse the already fitted Flickr8K-CN and CLIP-native encoder features in `visual_anchor/real_work_clip_native/`. Independently encode Chinese and German/French captions and learn mappings into **one shared English CLIP text / image geometry** using the *existing pinned* `visual_anchor/rosetta3.py` implementation (which subclasses the original Wasserstein Procrustes code).

The **question** is: Does a third, disjoint **visual target pool** improve Chinese/German/French → English/image retrieval more than the same content conveyed as an English-caption pool, especially with few supervised bilingual anchors? Can we compose independent source→English maps to get Chinese↔German retrieval **without** training Chinese↔German pairs?

## What is genuinely original, and what is new?

- Original Rosetta paper: [Shared Geometry as a Rosetta Stone](https://arxiv.org/abs/2610.09411) and [official code](https://github.com/dominik-schnaus/unpaired-rosetta). No claim that the paper evaluates our multilingual triangle or this 3-pool objective.
- Existing repo `visual_anchor/rosetta3.py`: optional third target bank `Z`, Hungarian pseudomatches + polar Procrustes, with `lambda_z` and methods independent of the official paper. This experiment calls the existing implementation, not a new alignment algorithm.
- **ZH**: original `shibing624/text2vec-base-chinese` train features and Flickr8K-CN human-translated test captions, plus independent native Chinese image descriptions for image retrieval.
- **EN and images**: the SAME `openai/clip-vit-base-patch32` encoder checkpoint and train-fitted 128D shared-PCA projection from original `features.npz` (`E/I` share axes but have separate modality means). Frozen.
- **DE** (optional `FR`): independently pretrained German `deepset/gbert-base` or French `camembert-base` monolingual Transformer; last-token-layer **attention-masked mean pooling**, frozen. Their captions are **NLLB-200 machine translations** of English Flickr8K captions, with translation cache and audit TSV. Their source representations are *not* jointly pretrained with the English CLIP encoder. The translations themselves are synthetic parallel data; only the requested `N_pairs` **correspondences are supplied to the mapping optimizer**, so call this **masked-pair / few-anchor fitting**, not a real independently collected low-resource multilingual corpus.
- No training or modification of CLIP/text2vec/German/French encoder parameters. Only per-source 128×128 orthogonal W and training-only PCA are fitted. **The model weights never change.**

### Architecture

```
Chinese text2vec ── independent PCA ── W_ZH ──┐
                                              │
German GBERT ───── independent PCA ── W_DE ────┼── SAME English CLIP coordinates
                                              │    ↑ frozen English CLIP text embeddings
French CamemBERT ─ independent PCA ── W_FR ───┘    ↑ frozen CLIP image embeddings
```

No direct `ZH↔DE` training: retrieve each mapped language caption against the other, comparing held-out images/identities. English and image banks are **train-image-disjoint** from German/Chinese source captions used for OT; all evaluated images are held out. The `e_bank` English captions are matched with `i_bank` image *content* only for a fair third-pool control (not matched with the source pool).

## Conditions and controls

| Method | Known paired labels | Matching with unpaired English Y | Third target pool Z | Initialization |
|---|---:|---:|---|---|
| `pairs_only` | N | No | None | paired Procrustes |
| `text_only` | N | Yes | None | paired Procrustes |
| `joint` | N | Yes | CLIP image bank | paired Procrustes |
| `joint_caption` | N | Yes | Same-image **English caption** bank | paired Procrustes |
| `joint_noise` | N | Yes | Uninformative mean/variance-matched random vectors | paired Procrustes |
| `rosetta_zero` | **0** | Yes | None | official geometric Rosetta initialization |
| `rosetta_visual_zero` | **0** | Yes | CLIP image bank | official geometric Rosetta initialization + visual refinement |

`joint` vs `joint_caption` is particularly important: if both improve equally, the gain might come from more semantic text or a different target distribution, not genuinely visual information. `joint_noise` checks whether an arbitrary third bank can improve geometry. `rosetta_zero` is the expensive *zero-pair geometric initialization* and may fail on small/high-dimensional pools; do not silently treat failure as success.

## Run on the same RunPod

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b

# First smoke: ZH + German + English CLIP + images, 50 bilingual pairs
# 10 fit iterations just for plumbing. Use a SEPARATE output for the real run.
LANGUAGES='zh de' BUDGETS=50 SEEDS=0 ITERATIONS=10 \
  OUT=/workspace/rosetta_multilingual_smoke \
  bash multilingual_rosetta/run_oneclick.sh
```

**Default full experiment** uses the original 20 iterations, batch=256, and 20 clusters / 5 restarts (only the two zero-pair geometric methods need costly restarts):

```bash
LANGUAGES='zh de' BUDGETS='10 50 200' SEEDS='0 1 2' \
  OUT=/workspace/rosetta_multilingual_formal \
  bash multilingual_rosetta/run_oneclick.sh
```

Optional French (more time to translate and encode):

```bash
LANGUAGES='zh de fr' BUDGETS=50 SEEDS=0 \
  OUT=/workspace/rosetta_multilingual_fr \
  bash multilingual_rosetta/run_oneclick.sh
```

Optional **true zero exposed pairs** (uses geometry initialization):

```bash
LANGUAGES='zh de' BUDGETS=0 SEEDS=0 \
  METHODS='rosetta_zero rosetta_visual_zero' \
  OUT=/workspace/rosetta_multilingual_zero \
  bash multilingual_rosetta/run_oneclick.sh
```

The shell script reuses the original `visual_anchor/.venv-real`, `features.npz`, `model_revisions.json`, and original `text_only_0.npz`/`joint_0.npz` if the original 50-pair configuration matches. Other budgets/new languages fit new `W` matrices. It automatically downloads NLLB/monolingual encoder weights for DE/FR (large first run) and caches translations and features under `multilingual_rosetta/work/`. No PaliGemma2 license or VLM access needed. If original features are absent, it invokes the original CLIP-native preparation pipeline. The NLLB and new monolingual encoder models may each download significant weights on first use.

**Important:** When comparing the 10-iteration smoke vs the real 20-iteration run, the existing original ZH maps can be reused verbatim; new DE/FR maps use the supplied iterations. For a fair final comparison within each language, all arms of that language run with the same settings and seed. Do not use the smoke results for performance claims. If you want to force completely new ZH fitting rather than reuse earlier checkpoints, set `ORIGINAL_MAP_DIR=/workspace/new_empty_rosetta_reference_dir`, or run a different budget/seed. Use a distinct output directory for a new training protocol.

## Evaluation and outputs

`OUT/retrieval.csv`: every language, pair budget, seed, method, and L→E, E→L, L→I, I→L **R@1, R@5, R@10** on identical held-out Flickr8K image IDs with CSLS retrieval.

`OUT/cross_language.csv`: ZH→DE, DE→ZH (and optional FR pairings) retrieval in English pivot coordinates **without direct ZH/DE fitting**, plus paired linear CKA as a diagnostic (paired **test** IDs may only enter analysis, never fitting).

`OUT/paired_differences.csv`: image-ID paired **bootstrap differences**, with repairs/harm and CI for Joint–Text-only, Joint–Pairs-only, Joint–Caption, Joint–Noise and zero-pair visual–text comparisons when available.

`OUT/protocol.json`: immutable original CLIP feature SHA, language feature SHA, model IDs and experimental settings, plus each learned map in `{language}_{method}_b{budget}_seed{seed}.npz`.


## Post-OT embedding steering (anchor-only, no VLM)

Optional `evaluate_steering.py` uses the original frozen fitted matrices and **only the same disclosed 10/50/200 bilingual training anchors**. For each anchor in the mapped English CLIP space, the residual is `r_i = E_anchor_i - mapped_source_anchor_i`. A bounded correction is added **after** Rosetta3; neither encoders nor OT matrices are refitted.

- `global`: average all anchor residuals, a single translation-like correction vector.
- `local`: cosine-nearest mapped source anchor neighbors, weighted residual average (top-k, temperature).
- `local_shuffled`: randomly permute the target anchors when constructing the local residuals; broken-correspondence control. This is not an independent unimodal control.

For unit source embeddings, the correction is tangent-projected, scaled by alpha and capped in norm, then re-normalized. This is **embedding post-processing**, not decoder hidden-state steering. All given alphas are reported; no best-alpha selection on the held-out retrieval set. Per-arm baseline R@K is independently recomputed and verified exactly against the original `retrieval.csv`. `rosetta_zero` methods are skipped because they have **no permitted labeled anchors** for residual estimation.

**For the user's just-completed ZH/DE 50-pair smoke** (no maps or translations are refitted):

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b
RUN_ALIGNMENT=0 LANGUAGES='zh de' BUDGETS=50 SEEDS=0 \
  OUT=/workspace/rosetta_multilingual_smoke \
  bash multilingual_rosetta/run_oneclick.sh
```

Output additions: `steering_protocol.json`, `steering_retrieval.csv`, `steering_paired_differences.csv`, `steering_cross_language.csv`. **Do not choose an alpha based on smoke test results and then present the same test as independent evidence**; a fresh independent corpus is recommended for model selection.

For alignment-only runs set `RUN_STEERING=0`; to add steering later set `RUN_ALIGNMENT=0`. Default is to perform both when new maps are fitted. Environment variables: `STEERING_ALPHAS='0.15 0.30'`, `STEERING_STYLES='global local local_shuffled'`, `STEERING_CAP=0.20`, `STEERING_TEMP=0.10`, `STEERING_TOPK=5`.

## Interpretations and limitations

1. ZH **human-translated** and German/French **NLLB-translated** held-out captions are not exactly matched in translation quality. Cross-language retrieval is a diagnostic; a second external corpus with human/native-language test captions (e.g., Multi30K, XM3600) would be required to generalize.
2. The German/French test questions are **translations of the English originals**. This evaluates source-to-English semantic alignment, but does not demonstrate a low-pretraining-resource language benefit; German and French are relatively high-resource languages and NLLB uses extensive multilingual pretraining.
3. 50 bilingual-pair supervision here means **50 disclosed correspondences to W fitting**; translations were produced for more training items and used as *unpaired* source features. The number of underlying translated sentences is much larger than 50.
4. English CLIP text and CLIP image encoders are already aligned by CLIP pretraining; `joint` measures *incremental* use of a visual bank, not alignment from three independently trained encoders.
5. A 50-pair map does not make independent German/french monolingual encoders multilingual; repeated semantic content in the benchmark may inflate retrieval. Use a separate test domain for publishable generalization.
6. The zero-pair condition can be unstable; run multiple seeds and include failed seeds honestly. Avoid selecting the best seed on held-out evaluation.

### Tests

```bash
python -m unittest discover -s multilingual_rosetta/tests -v
python -m py_compile multilingual_rosetta/*.py
bash -n multilingual_rosetta/run_oneclick.sh
```

**Status:** CPU synthetic unit tests and syntax tests pass, real end-to-end German/French translation, Hugging Face loading and GPU fitting still need RunPod validation; **no new accuracy claims**.