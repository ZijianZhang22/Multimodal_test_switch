# Text-only baselines for French third-language image retrieval

This adds **two distinct text-only controls**, sharing the existing French text training splits, held-out 1,000-image retrieval evaluation, and 50/50 path fusion.

1. **strict_text_pairs** (strict downstream training-free-of-images): fit PCA for Chinese, German and English text using text embeddings only. Fit separate ZH→EN (50 anchors) and DE→EN (100 anchors) orthogonal Procrustes maps. Then fit FR→ZH/DE text-to-pivot maps with the exact same nested 50/350/850 text pairs as before. During training there is **no use of image embeddings**, image-bank means, unpaired image distributions, or correct/wrong visual pairs. At evaluation only, held-out image CLIP vectors are transformed with the fitted English-text PCA, then matched with French. Important: the pretrained CLIP text encoder itself has image–text pretraining, so this is strict *downstream alignment* text-only, not a from-scratch pure-text architecture. Also the common image/text modality gap may disadvantage this simple baseline; more powerful text-only alternatives should be tested separately.
2. **text_only_ot_shared_pca**: use the repository's existing `text_only` Rosetta checkpoints, if present, but correctly label them as **not strict**—the original English/image PCA was jointly fitted on both text and image features. Their Rosetta OT loss itself has no image term.

The results file also merges already completed `base` (joint unpaired visual distribution), `matched_joint_img200/400`, and averaged `wrong_joint_img200/400` from the prior negative-control CSV. These are read-only reused values, not retrained. Existing models and outputs remain unchanged.

Run:

```bash
cd /workspace/Multimodal_test_switch
git pull --ff-only origin experiment/vlm-unsupervised-a-b
SEEDS=0 FR_BUDGETS='50 350 850' IMAGE_BUDGETS='200 400' \
REFERENCE=/workspace/fr_wrong_image_control_v1/retrieval.csv \
OUT=/workspace/fr_text_only_baselines_v1 \
bash missing_visual_multipath/run_text_only_baselines.sh
```

Outputs:

- `comparison.csv`: FR→Image R@1/R@5/R@10, all comparable conditions in one file, and whether PCA fitting consumed images.
- `text_only_paired_differences.csv`: per-query paired bootstrap for the two new text-only baselines (when both are available).
- `protocol.json`: training/evaluation provenance, input file hashes, precise condition definitions.

**Caveats:** This is still the original fixed exploratory test. No independent validation split or multiple-seed confirmation has yet been completed. The new strict baseline and previous joint-visual baseline also have different PCA projections, so their difference includes the effect of image-influenced preprocessing; use the shared-PCA text-only Rosetta checkpoint for a more isolated comparison of adding the visual OT objective. French links are paired by common train-image identity (a supervision source), even though French never directly trains on image vectors.
