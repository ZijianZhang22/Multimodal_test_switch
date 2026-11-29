## Visual OT hyperparameter tuning (no VLM / no Steering)

Use **training-anchor validation**, not the Flickr test set previously inspected for 1,000 images. From the **1,000 Flickr training image/caption candidate pairs**, reserve 200 bilingual pairs as a fixed validation set. The remaining candidate pairs may supply source/target features for fitting PCA and the map, but only `BUDGET` paired IDs are disclosed to the alignment optimizer. The train/test image-disjoint Flickr protocol is preserved. The candidate validation examples are withheld from PCA, map fitting, and pseudo-match pools (which already have disjoint image IDs).

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b
LANGUAGES='zh de' BUDGET=50 SEEDS='0 1' \
  VISUAL_LAMBDAS='0 0.25 0.5 1.0 2.0' \
  ITERATIONS_GRID='20' \
  OUT=/workspace/rosetta_visual_ot_tuning_v1 \
  bash multilingual_rosetta/run_tuning.sh
```

For a faster plumbing check, use `LANGUAGES=zh SEEDS=0 VISUAL_LAMBDAS='0 1' THIRD_POOLS=visual` and a *fresh* `OUT`. This script fits a newly estimated PCA and mapping for each language/seed/weight/iteration setting; it **does not reuse** the original 50-pair Rosetta checkpoints, because they were trained using a different split. It does reuse frozen encoder features.

- `lambda_visual=0`: text-only control, no third pool.
- `third_pool=visual`: visual Joint Rosetta3 with the specified weight.
- `third_pool=caption`: the SAME source-image bank as the visual condition, but English caption embeddings rather than image embeddings; a critical modality control.
- `validation_results.csv`: accuracy per setting, language, seed, R@1/5/10 against a **200-image validation candidate bank**.
- `grid_summary.csv`: mean R@1/R@5 over languages/seeds for every grid setting.
- `visual_vs_caption.csv`: same-weight matched visual-vs-caption validation differences.
- `selected_config.json`: the **single** shared best visual-or-text-only setting on validation macro R@1, without using the test set to select parameters.

**Important**: This selection routine does not automatically rerun or replace the former Flickr 1,000-image test evaluation. Treat that previously inspected test as exploratory. For publishable claims, freeze the selected setup and use a new independently held-out dataset, preferably human-curated multilingual captions. The validation set has 200 candidates vs 1,000 in the old test: compare settings **within** validation but not the absolute R@1 percentages between the two banks.

The first search holds `dim=128`, `batch=256`, `anchor_centering=source_pool`, and `lambda_text=1` fixed, searching visual weight first. Only after seeing the training-anchor validation curves should one run a second sweep of PCA dimension, batch and iterations; tune on the same fixed validation but disclose that this is iterative experimentation.

Current script uses the original frozen CLIP features, original `WassersteinProcrustes3`, and the same Hungarian/polar updates. No encoder fine-tuning, no VQA and no Steering. The CPU checks cover split construction and supervised anchor membership; the GPU optimization sweep has not been executed here.