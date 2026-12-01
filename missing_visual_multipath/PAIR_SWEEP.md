# French text-pair scaling × visual pivot-image scaling

Tests whether 50 FR-ZH and 50 FR-DE text links were too few, while French
**never receives image-paired supervision**.

The experiment reuses identical CLIP/Flickr8K inputs and pretrained 128D
ZH/DE Rosetta maps. It fixes a single `prior=0.02`, `cross_weight=0.1`,
no FR OT/graph, equal path fusion 0.5/0.5.

Text budgets per FR language path: **50, 100, 200, 350, 500, 700, 850**.
The first 350 pairs per path are **bit-for-bit identical to the previous sweep**.
Within the original 1,000-caption `l_pair` training pool, the limit is
**385 per path** (after reserving 150 ZH/DE original anchors and
40 calibration captions per path). We now add a *separate, disjoint*
1,000-caption `l_pool` training-text collection. This raises the
maximum to **885 per path** under fixed calibration and split constraints.
The existing l_pool French/German features are already cached.

**Interpretation caveat:** after 385 links, extra text pairs come from
`l_pool`: the Chinese text there is native-written, whereas French and
German are NLLB translations of English captions. These texts are paired
through a common underlying image ID, not necessarily literal translations.
No French training image features or image loss are used, but construction
of bilingual TEXT links uses image identity. The learning curve beyond 385
therefore changes not only number of pairs but also training-caption domain.
Do not claim pure label-efficiency or absence of all image-related signals.

Pivot image-pair budgets: **200 and 400**. At every FR pair budget,
the conditions are `base`, `matched_img200`, `matched_joint_img200`,
`matched_img400`, `matched_joint_img400`. Image budgets are nested under
`chosen_image_indices` and no images from the evaluation split are used.

### RunPod

```bash
cd /workspace/Multimodal_test_switch
git pull --ff-only origin experiment/vlm-unsupervised-a-b

SEEDS=0 \
FR_BUDGETS='50 100 200 350 500 700 850' \
IMAGE_BUDGETS='200 400' \
OUT=/workspace/fr_pair_budget_sweep_v1 \
bash missing_visual_multipath/run_pair_sweep.sh
```

Outputs: `retrieval.csv` (FR-I/I-FR/FR-ZH/FR-DE/FR-EN R@1/R@5/R@10),
`paired_differences.csv` (paired bootstrap comparisons between image
supervision and nested budgets), `split_and_drift_audit.csv`, and
`protocol.json`. The code refuses to overwrite output from different
settings. It also runs the CPU-only test suite before execution.

### Interpreting results

- If FR-I improves as FR link pairs increase for both base and matched
  conditions, 50 pairs was an important text-link bottleneck.
- If matched_joint minus base also improves, better text-link mapping
  allows more visual knowledge to flow from the two pivot languages.
- If matched_joint remains flat while base improves, image supervision
  may be adding little for the third language.
- Do not choose hyperparameters based on fixed test performance and then
  present those test metrics as unbiased final generalization estimates.

**Important**: this is a synthetic French benchmark (NLLB translated
English captions), not independently authored French. Baseline `joint`
already used **unpaired** image feature distributions; `matched` and
`matched_joint` add correct same-image ID supervision.
