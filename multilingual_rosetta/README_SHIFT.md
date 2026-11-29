# Native-vs-MT Chinese source pool × evaluation style (Flickr8K-CN)

**Hypothesis (H1 only):** The extra gain `R@1(Visual Joint) - R@1(Caption Joint)` may depend on whether the **unpaired Chinese training pool** is composed of independently written Chinese descriptions (`Native`) or Chinese machine translations of English captions (`MT`). This experiment does **not** manipulate the encoder: Chinese always uses frozen `shibing624/text2vec-base-chinese`, so it cannot identify encoder geometry as a cause (H2).

## The two-by-two experiment

All 2×2 combinations share exactly the same MT Chinese↔English anchor pairs, English+CLIP image banks, data split, image IDs, seed, `d=128`, `lambda_z=1.0` by default, 20 iterations, and 256 OT batch size:

| Unpaired train pool | Evaluate MT ZH | Evaluate Native ZH |
| --- | --- | --- |
| **Native ZH** | **A**: historical input regime / MT validation | **B**: same map / Native validation |
| **MT ZH** | **C**: MT validation | **D**: Native validation |

**Train only two maps per (budget, seed, method)** and evaluate each on both MT and Native queries. MT evaluation is **same-caption translation retrieval**; Native evaluation is **independently authored same-image description retrieval**. Absolute R@1 scores between evaluation columns should not be compared as though they measure the same task. For both styles, also evaluate L→I against the corresponding **200 anchor-candidate images**, extracted from raw Flickr JPEGs but NEVER used in PCA or fitting.

Methods: `text_only`, `joint_visual`, `joint_caption`; the paired MT anchor budget is nested for each seed (`25⊂50⊂100`) and the held-out validation IDs are fixed (`VAL_SIZE=200`, `VAL_SEED=20261128`). Only the evaluation query style changes within A/B or C/D; only the source training pool changes between A/C or B/D. For controls, the image bank and caption bank use the same **bank image IDs** but the objective never uses their paired ID correspondences.

### Source PCA selection versus legacy reproduction

These two constraints cannot both be satisfied literally: (i) fit source PCA jointly on the Native **and** MT unpaired pools, and (ii) reproduce A exactly against the earlier code, whose PCA used only the Native source pool and non-validation MT anchors.

**Primary** (`PCA_PROTOCOL=legacy`): fit source PCA using the original non-validation MT pair candidates and Native pool, and **freeze that same projection for both Native and MT pool conditions**. The script checks this reconstruction against the original `make_language_views()` inputs. This is the best choice for reproducing A and the old nested-budget results, **provided those old results used the same `lambda_z`, dimension, batch, seeds, anchor selection, iterations, and code revision**. Check `protocol.json` in your previous output: prior user commands included `LAMBDA_Z=0.5`, so do not assume the historical run used 1.0 merely because 1.0 is the Python default. The source PCA is Native-biased as a result; that is a limitation worth disclosing.

**Sensitivity** (`PCA_PROTOCOL=balanced`): additionally include `l_pool_mt` in fitting the shared source PCA. This does not put validation inputs into PCA, but it changes A, so **do not compare its absolute values against the old study**. Keep this experiment in a different `OUT`.

**English CLIP PCA:** do NOT change the historical `prepare_target()` logic, including its `e_bank` caption feature pool. This avoids moving the target axes. The labels of image↔caption pairings are never passed to OT. A separate strict no-caption/independent-pretraining ablation would be a separate study.

### One-time feature preparation

Original `features.npz` has `l_pair` (MT text for the 1000 anchor-candidate IDs) and `l_pool` (Native text for the unpaired training IDs). The following are newly encoded using the **exact revision locked** frozen Chinese text2vec and CLIP ViT-B/32 models:

- `pair_native`: Native Chinese descriptions for the 1000 anchor candidate IDs, including the 200 validation IDs. Only used for **evaluation** (never PCA or map fit).
- `pool_mt`: translated Chinese descriptions for the SAME image IDs as original `l_pool`, never mixed with validation IDs.
- `i_pair`: CLIP images of the SAME 1000 anchor candidate IDs. Used only as **evaluation targets** for L→I (never PCA or map fit).

The script checks shape, ID order, origin features checksum, raw Native/MT caption-file checksums, and locked encoder revisions. These checks also run when reusing an existing supplemental feature cache. Additional CLIP image extraction is necessary because the original `.npz` does not include images for the anchor-candidate group. It reuses raw original Flickr8K JPEGs and does not re-download datasets or train encoders.

### RunPod

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b

# Quick smoke: 2 pools x 3 methods x 1 budget x 1 seed = 6 fits
BUDGETS='50' SEEDS='0' LAMBDA_Z=1.0 \
OUT=/workspace/rosetta_zh_shift_smoke_v1 \
bash multilingual_rosetta/run_zh_shift.sh

# Full run: 2 pools x 3 methods x 3 budgets x 10 seeds = 180 fits
BUDGETS='25 50 100' SEEDS='0 1 2 3 4 5 6 7 8 9' \
LAMBDA_Z=1.0 PCA_PROTOCOL=legacy \
OUT=/workspace/rosetta_zh_shift_full_v1 \
bash multilingual_rosetta/run_zh_shift.sh

# Optional shared-PCA sensitivity analysis in a DIFFERENT output directory
BUDGETS='25 50 100' SEEDS='0 1 2 3 4 5 6 7 8 9' \
LAMBDA_Z=1.0 PCA_PROTOCOL=balanced \
OUT=/workspace/rosetta_zh_shift_balanced_v1 \
bash multilingual_rosetta/run_zh_shift.sh
```

Environment: reuse the existing `$ROOT/visual_anchor/.venv-real/bin/python` and model cache. `DEVICE=cuda` for one-time 1000-image/text encoding; alignment then uses frozen feature arrays and CPU/GPU libraries already installed by earlier `run_oneclick.sh`. If `.npz` for extra features exists, reruns validate its checksum and IDs and do not re-encode.

### Outputs

- `protocol.json`: exact settings (including clusters/restarts), feature hashes, warnings. It rejects incompatible reruns in an old output folder.
- `anchor_sets.json`: disclosed MT paired IDs and nested-prefix audits.
- `validation_results.csv`: per seed, method, pool, query style, direction, R@1/5/10.
- `query_hits.csv`: per-query `hit1/hit5/hit10`, necessary for **paired** comparisons.
- `paired_comparisons.csv`: within-column Visual−Caption / Visual−Text / Caption−Text, and **interaction** `[(V-C)NativePool - (V-C)MTPool]` by style and direction. Percentile intervals from two-layer paired bootstrap over seeds and shared query IDs: descriptive, not fully independent confirmatory inference.
- `summary.csv`: per-cell seed means and between-seed standard deviation.
- `*_b*_s*_*.npz`: cached per-map orthogonal W and centering means. Keep separate from earlier checkpoints.

### Predictions written before observing results

1. **NativePool consistently higher V−C than MTPool** within both MT and Native evaluation styles → supports the distribution-mismatch explanation, but not unambiguous causality (mean centering, source Pca bias, baseline floor/ceiling still matter).
2. **Similar V−C for both pools** → no evidence for the simple H1 intervention, *not* proof of an encoder-specific H2.
3. **V−C rises only on Native-query evaluation** → likely query-style/semantic-description effects; compare L→I, not L→E raw R@1 across styles.
4. **Text-only baseline shifts substantially between pools** → report baseline ceiling/floor; optionally compare approximately accuracy-matched budget points as sensitivity analysis, without re-selecting main hyperparameters on validation.

Check negative/positive paired individual examples and rerun on a fresh image-disjoint corpus before claiming generalizable effects. The `VAL_SIZE=200` set was already used for hyperparameter exploration, so these are exploratory results only.

### Post-implementation code review (2026-11-28)

The audit found and fixed two important reproducibility issues before publishing:

1. The run protocol previously omitted `clusters` and `restarts`, which could allow a parameter change to reload an old map without refitting. The protocol and checkpoint metadata now include both, plus batch, dimension, step count and visual weight. This is protocol version `zh_native_mt_source_shift_v2`; use a **new OUT** when migrating from any earlier unverified outputs.
2. Supplemental source features previously checked only `features.npz` and shape/order. A modified raw Native/MT caption file or encoder-revision lock might incorrectly reuse stale embeddings. Supplemental cache provenance now fingerprints the original features file, both caption files and the locked encoder revisions, and rejects mismatches.

Validation from the code-review environment: 7 lightweight tests passed, including an end-to-end synthetic pipeline with a **mocked OT fitter** and checkpoint reload, nested ID splits, shared PCA, query-hit interaction and change-detection tests. The real Hugging Face encoders, Flickr JPEG decoding and the actual `unpaired-rosetta` optimizer have **not** been run in this environment. RunPod smoke should validate those dependencies before interpreting results.

A primary Native→MT A-cell reproduction check requires reading the earlier `protocol.json`: if the old run used `LAMBDA_Z=0.5`, run this script with `LAMBDA_Z=0.5`, not its default 1.0. Even with matching settings, equal preprocessing alone does not prove numeric checkpoint identity until the original outputs are compared.