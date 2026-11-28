# Rosetta3 + PaliGemma2 steering: A and B

**Status:** First research implementation, CPU tests pass; **no RunPod GPU end-to-end scores have been obtained here**. This is a **two-stage lightweight training** experiment, **not** a differentiable end-to-end joint optimization of Rosetta and the VLM. Original CLIP-Rosetta3 mappings and pretrained PaliGemma2 weights remain frozen.

## Questions and two methods

- **A: Rosetta3 Retrieval + Steering.** Use the already fitted Chinese→English CLIP Rosetta3 `joint` or `text_only` map to select **English training captions of other images**. Add those texts as carefully marked **language hints**, and independently steer the last text token at PaliGemma2 decoder layer 13. Compare baseline, steering-only, retrieval-only, retrieval+steering and random-retrieval+steering. The *additional* steering vector is **trained** on the **same 50 bilingual Flickr8K-CN anchors** that fitted the CLIP Rosetta3 maps. At no point is CLIP's 128D W multiplied into PaliGemma2 hidden states.
- **B: Rosetta3-guided Dynamic Steering.** Compute three frozen features for every query: (1) highest semantic similarity to the English-caption bank, (2) top-1 minus top-2 retrieval margin, (3) cosine between Rosetta-mapped question and **that query's actual CLIP image embedding**. Train a **small one-feature binary threshold gate** on MMBench **Tune labels only**, to decide whether to use the original Chinese prompt **with or without** the previously fitted PaliGemma2 steering direction. Separate `text_only` and `joint` Rosetta gates are learned with identical training data and candidate thresholds. **This is trained supervised gating, not unsupervised cross-language VQA.**

Method B's `binary gate` is implemented by choosing between two **already generated deterministic predictions on the identical baseline prompt** (`baseline` and `steering_only`) for each held-out question. For binary decisions and deterministic decoding, this is computationally equivalent to running a conditional hook once; saving both candidate predictions allows full per-item audit. It does **not** approximate a continuous 0–1 interpolation. The gate does not inspect the held-out label at test time.

## Grounding and scientific honesty

- Reuse the original training code under `visual_anchor/`: `prepare_real.py`, `run_rosetta3.py`, `run_clip_native.sh`, `core.py`, `clip_encoders.py`. It is NOT refitted on MMBench.
- Reuse `vlm_semantic_bridge/run.py` for audited CLIP-native map loading, bank captions, and PCA; reuse `vlm_unsupervised_transfer/vlm.py` for PaliGemma2 hidden-state capture/generation. Do not mix vectors from incompatible models.
- Source language encoder: `shibing624/text2vec-base-chinese`; target/image: frozen `openai/clip-vit-base-patch32` from the same revision. Saved CLIP maps: `text_only_0.npz`, `joint_0.npz`, default 128-dimensional shared-PCA/50-pair protocol.
- Steering direction: **same 50 parallel Chinese (machine-translated Flickr8K) / English captions**, **same images**, each passed as a **caption prompt** to frozen PaliGemma2. At chosen decoder layer the average vector `mean(h_English − h_Chinese)` is normalized; inference adds `alpha * ||h|| * unit(direction)` on the last prompt text token, norm-capped. No PaliGemma parameters update.
- B has supervised MMBench Tune selection. Therefore no longer claim the **entire procedure** uses just 50 bilingual text pairs with no downstream supervision. Only **alignment fitting and direction extraction** use those pairs. The gate uses Tune **answer labels**.
- The published MMBench v1.0 Dev source is public. These are **local image-disjoint Tune/Test** splits, not official hidden Test / CircularEval.
- The previous conversation already inspected the first 100 rows of local Test. Default **TEST_OFFSET=100**, so the next 100 local Test rows have not been used in the earlier 100-question comparison. Do not use these new Test answers to revise gate/layer/alpha and still call that set held-out.
- The 30-question Tune and 100-question Test retrieval experiments were nonpositive. No benefit is claimed. The semantic-retrieval prompts contain captions from **other images**, so A can damage answers; `random_retrieval_steering` is a mandatory negative control.
- `joint` map has seen unpaired visual CLIP embeddings during fitting and original CLIP was pretrained on image-text pairs. The gate's image feature is based on **current query image**, not only bank captions.

## One-command RunPod

Uses the prior running Pod's cached Rosetta CLIP features and maps from `vlm_semantic_bridge`. If missing entirely, `AUTO_BOOTSTRAP=1` can recreate them using original Rosetta training (can be expensive). Also prepares the bilingual MMBench Dev locally if needed.

```bash
cd /workspace/Multimodal_test_switch
git fetch origin
git switch experiment/vlm-unsupervised-a-b
git pull origin experiment/vlm-unsupervised-a-b

# A + B, including 50-pair direction extraction + supervised binary gate fitting.
bash rosetta3_steering/run_oneclick.sh
```

**Default cost**: 50 bilingual Flickr paired training examples → 100 VLM forward passes for steering extraction; then 80 MMBench Tune questions × 8 conditions and 100 new local Test questions × 8 conditions = **1,440 VLM generations** (plus data preparation and CLIP embeddings). GPU with ample memory is recommended. Model is loaded once after preparation in `STAGE=all`.

Use a background process to survive terminal disconnection:

```bash
nohup bash rosetta3_steering/run_oneclick.sh > /workspace/rosetta3_steering.log 2>&1 < /dev/null &
tail -f /workspace/rosetta3_steering.log
```

Smaller **smoke test** with *separate output* (do not claim scientific improvement from this):

```bash
TUNE_LIMIT=20 TEST_LIMIT=20 OUT=/workspace/rosetta3_steering_smoke bash rosetta3_steering/run_oneclick.sh
```

Stages, useful for debugging/resuming (KEEP EXACT SAME configuration and `OUT`):

```bash
STAGE=prepare bash rosetta3_steering/run_oneclick.sh  # CLIP/text2vec query representations, prompts, image-aware features
STAGE=fit     bash rosetta3_steering/run_oneclick.sh  # PaliGemma bilingual anchor direction
STAGE=tune    bash rosetta3_steering/run_oneclick.sh  # A ablations on tune, fit B confidence gate
STAGE=test    bash rosetta3_steering/run_oneclick.sh  # held-out A and B comparison
```

Hyperparameters are **predeclared**: `LAYER=13`, `ALPHA=0.10`, `NORM_CAP=0.15`, `TOP_K=2`, `MAP_SEED=0`, `TUNE_LIMIT=80`, `TEST_OFFSET=100`, `TEST_LIMIT=100`. To try a different layer or alpha, use **different OUT** and avoid selecting it by test performance. Stage `test` refuses to start without fitted Tune gate.

## Comparison arms

| Arm | Retrieval into prompt | Steering |
|---|---|---|
| `baseline` | No | No |
| `steering_only` | No | Fixed PaliGemma2 vector |
| `text_retrieval` | CLIP Rosetta text-only | No |
| `visual_retrieval` | CLIP Rosetta text+visual (`joint`) | No |
| `random_retrieval` | Random English captions | No |
| `text_retrieval_steering` | Rosetta text-only | Fixed vector |
| `visual_retrieval_steering` | Rosetta joint | Fixed vector |
| `random_retrieval_steering` | Random captions | Fixed vector |
| `text_dynamic_steering` | No, just gate on Rosetta text-only features | Per-question binary gate trained on Tune |
| `visual_dynamic_steering` | No, just gate on visual Rosetta + current CLIP image | Per-question binary gate trained on Tune |

**A factorial interaction**: `(visual_retrieval_steering − visual_retrieval) − (steering_only − baseline)` on the exact same questions. Look also at visual vs text retrieval+steering and visual vs random retrieval+steering. **B**: `visual_dynamic_steering` vs `steering_only`, `baseline`, and `text_dynamic_steering`. Interpret per-image-cluster bootstrap 95% CI, repairs and harms, not point estimates alone.

## Files produced

```
rosetta3_steering/outputs/a_b_l13_a0.10_tune80_test100_100/
  config.json                 # immutable paths, maps, dataset fingerprints and IDs
  prepared_tune.jsonl         # all 8 prompt conditions + retrieved candidates and CLIP features
  prepared_test.jsonl
  steering_layer13.npz        # frozen VLM hidden-space language direction, same anchor IDs
  predictions/
     tune_{8 arms}.jsonl
     test_{8 arms}.jsonl
     test_text_dynamic_steering.jsonl
     test_visual_dynamic_steering.jsonl
  fitted_gates.json           # Tune-only chosen thresholds and provenance
  comparison.csv              # per-arm held-out accuracy
  test_results.json           # A interaction and paired image-cluster bootstrap stats
```

Output JSONL is append-only/resumable and checked against prompt, input image, configuration and steering vector fingerprints. The run never changes existing Rosetta map checkpoints. **No GPU end-to-end validation has yet been performed**; if initial RunPod logs reveal a compatibility issue, debug before using the reported figures.

CPU tests:

```bash
python -m unittest discover -s rosetta3_steering/tests -v
```