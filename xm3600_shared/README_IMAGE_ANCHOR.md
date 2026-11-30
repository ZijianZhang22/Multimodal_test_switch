# XM3600 image-ID supervised ZH–DE alignment and two-map audit

Use `xm3600_shared/run_image_anchor.sh`. Existing baselines are trained on
the same 2,200 XM3600 training image IDs; validation uses 400 and test 1,000
disjoint IDs. ZH–EN has 50 training pairs; DE–EN has 50 or 100 training pairs.

Five conditions:

- **base:** original Rosetta maps with no new image-ID supervision.
- **matched:** independently update each of the two orthogonal maps with the
  same correct image-ID paired captions.
- **shuffled:** independently wrong image assignments for both languages.
- **matched_joint:** *joint alternating orthogonal Procrustes*. Both maps
  minimize image-pair alignment error and directly maximize the cosine
  agreement between ZH and DE captions of matching training image IDs.
- **shuffled_joint:** wrong image IDs and shuffled cross-language row matches.

The `matched_joint` cross-language term is **indirect ZH-DE pair
supervision**. It is NOT a fully unsupervised method. The same-image captions
may be descriptions of different attributes of the same scene rather than
literal translations.

For row-vector centered feature matrices, the explicit composed map is
`W_zh @ W_de.T`. Check `*_image_anchor_matrix_audit.csv` for its
numerical equivalence and map orthogonality. Each source first needs its own
source PCA and `mean_x`; do not use the composed matrix directly on raw
embeddings.

The original `local` scoring compares the separately centered/normalized
map outputs. `common` is an *exploratory centering-offset heuristic* that
adds back each learned `mean_y` before comparing in a shared CLIP PCA frame.
Because mapped vectors are unit-normalized, adding back `mean_y` cannot
exactly invert the full centering-and-normalization transform. Do not
interpret changes as proof of a true coordinate recovery.

## Single dimension validation

```bash
cd /workspace/Multimodal_test_switch
git pull --ff-only origin experiment/vlm-unsupervised-a-b

BUDGETS='50 100' IMAGE_PAIRS='50 100 200' SEEDS=0 \
  EVAL_SPLIT=val PIVOT_FRAME=local \
  OUT=/workspace/xm3600_imgjoint_d128_pilot \
  bash xm3600_shared/run_image_anchor.sh
```

If output settings already differ in the chosen OUT directory, use a new one.

## Dimension and centering sensitivity

```bash
DIMS='32 64 128' IMAGE_PAIRS='50 100 200' \
  BUDGETS='50 100' SEEDS='0 1 2' \
  PIVOT_FRAMES='local common' EVAL_SPLIT=val \
  EXPERIMENT_ROOT=/workspace/xm3600_dim_image_sweep_v2 \
  bash xm3600_shared/run_dimension_sweep.sh
```

Features are cached and reused, but original maps must be re-fitted for each
dimension. The full sweep is computationally substantial. Select
hyperparameters exclusively using validation. Only then evaluate untouched
test image IDs.

Outputs: `val_image_anchor_retrieval.csv`,
`val_image_anchor_deltas.csv`,
`val_image_anchor_train_diagnostics.csv`,
`val_image_anchor_matrix_audit.csv`, and dimension-level summary CSVs.
Inspect ZH-DE and DE-ZH, alongside ZH-EN, DE-EN, ZH-I, and DE-I. 
Compare matched_joint against matched AND shuffled_joint, not base alone.

The script has math/unit and mocked pipeline tests; **no real XM3600 GPU
end-to-end execution was performed by the author**.
