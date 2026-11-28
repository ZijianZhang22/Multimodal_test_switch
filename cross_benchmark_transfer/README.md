# CV-Bench / VSR / GQA — English-Chinese Rosetta3 + Steering A/B

**Research pilot (not yet GPU-end-to-end validated).** Integrates the *existing frozen* 50-pair CLIP Rosetta3 `text_only` and `joint` checkpoints with the **PaliGemma2 hidden-space steering vector** from `rosetta3_steering`. **A** adds retrieved English captions as language cues plus steering. **B** uses Rosetta confidence and the *current actual image* to fit a supervised single-threshold binary steering gate using **only local Tune gold answers**. No CLIP/VLM parameters are fine-tuned, no OT mapping is refitted on the benchmarks, and the 128D CLIP `W` is NEVER multiplied into VLM hidden states.

## Run on the current RunPod (after `rosetta3_steering_smoke`)

```bash
cd /workspace/Multimodal_test_switch
git pull origin experiment/vlm-unsupervised-a-b

# Small plumbing smoke, 8 tune + 12 test UNIQUE images per benchmark
TUNE=8 TEST=12 BENCHMARKS='cvbench vsr gqa' \
  bash cross_benchmark_transfer/run_oneclick.sh

# Later, separate outputs/data from the smoke test (no tuning on new Test)
TUNE=40 TEST=100 DATA_ROOT=/workspace/crossbench_data_v2 \
  OUT_ROOT=/workspace/crossbench_results_v2 \
  bash cross_benchmark_transfer/run_oneclick.sh
```

A single dataset first (best for debugging; most economical):

```bash
TUNE=8 TEST=12 BENCHMARKS=cvbench bash cross_benchmark_transfer/run_oneclick.sh
```

Run in background to survive disconnects:

```bash
nohup env TUNE=40 TEST=100 BENCHMARKS='cvbench vsr gqa' \
  DATA_ROOT=/workspace/crossbench_data_v2 OUT_ROOT=/workspace/crossbench_results_v2 \
  bash cross_benchmark_transfer/run_oneclick.sh > /workspace/crossbench.log 2>&1 < /dev/null &
tail -f /workspace/crossbench.log
```

If `/workspace/rosetta3_steering_smoke/steering_layer13.npz` exists, the launcher **automatically reuses it**. It verifies layer and **the exact same 50 Flickr bilingual anchor IDs**. Otherwise it extracts a new steering direction once from the original frozen PaliGemma2 and reuses that new direction in the next benchmark. You may explicitly set `VECTOR_FROM=/path/to/steering_layer13.npz`. The gated Google PaliGemma2 model requires your Hugging Face read token / terms acceptance.

The launcher uses the existing `visual_anchor/real_work_clip_native` 128D shared-PCA Rosetta3 maps, and regenerates the *original* `text_only` and `joint` 50-pair maps only if the map directory is completely absent. Never mixes PCA settings or overwrites partial maps. Uses existing `.venv-real` and installs `datasets`, `pyarrow` if needed.

## Sources and experimental validity

- **CV-Bench:** `nyu-visionx/CV-Bench`, public `test` split, four original categories `count`, `relation`, `depth`, `distance`, option-letter accuracy. The dataset has 2,638 examples; this script samples **one question per unique source image** for image-disjoint local Tune/Test. It is NOT an official CV-Bench leaderboard score or the official 2D/3D weighted aggregate.
- **VSR:** `cambridgeltl/vsr_zeroshot`, official `test` JSONL; caption + image true/false (A=True, B=False). Downloads *only sampled* original COCO2017 JPEGs via the official GCS bucket HTTPS endpoint, then the original COCO HTTPS host. If both fail, set `COCO_IMAGE_ROOT=/workspace/coco` to read existing `train2017/` and `val2017/` JPEG files. Certificate validation is never disabled. Stratified by neither relation nor label by default; report per-relation breakdown and be cautious with small categories.
- **GQA:** `Mineru/GQA`, `testdev_balanced` joined image/question/answer split (~650 MB download in HF, and **not** the full >30 GB GQA training data), **genuine open-ended short-answer evaluation**. Uses one question per unique source image **by hashing the original embedded image bytes** (the Mineru mirror lacks an `image_id` column). It explicitly does not use `question_id` as an image ID, preventing Tune/Test image leakage. Gold answers **remain English**; both prompts require a short English answer; no answer translation, no artificially constructed multiple-choice distractors. Case/punctuation/article-normalized exact match is an **explicit local metric**, not the official GQA evaluation protocol.
- All **new** EN→ZH question/option translations use `facebook/nllb-200-distilled-600M`, cached to `translation_cache.json`. This is unreviewed machine translation; `translation_audit.csv` contains the original and Chinese prompts for manual review. VSR translates the **statement**, not truth labels; GQA translates **questions only** (not reference answers). CV-Bench preserves numeric options without translation and preserves the original answer letter.
- Optional **your already-translated CV-Bench**: set `CV_CURATED_JSONL=/absolute/path/to/visual_eval.jsonl`. The file must contain `id,image,answer,questions.{en,zh}`; it is used *as is*, no new translation. Previously scored or inspected CV-Bench items should NOT be reported as fresh independent held-out results.
- Each benchmark's predeclared `DATA_SEED` selects **different image IDs for Tune and Test**. Repeated questions for the same source image do not cross the two splits. We also compare exact decoded-image hashes. These are **local research splits of publicly accessible test/testdev data**, not the benchmark's official held-out or submission set. Prior exposure to CV-Bench/bench questions from earlier work limits inferential claims.
- The steering vector and CLIP Rosetta maps only use the original Flickr8K 50 bilingual training anchors. B's gate fits **Tune labels**, therefore it is **not fully unsupervised downstream transfer**. For a genuinely new final held-out, freeze layer/alpha/prompt choices before preparing or viewing the test outputs.

## Output

Each dataset is written separately:

```text
cross_benchmark_transfer/data/{cvbench,vsr,gqa}/
  tune.jsonl
  test.jsonl
  manifest.json
  translation_cache.json
  translation_audit.csv
  images/...
cross_benchmark_transfer/outputs/{benchmark}_tune20_test60_seed20261128_layer13_alpha0.10/
  config.json
  prepared_tune.jsonl
  prepared_test.jsonl
  fitted_gates.json
  comparison.csv
  by_category.csv
  test_results.json
  predictions/tune_*.jsonl
  predictions/test_*.jsonl
```

**Arms**: `baseline_en`, `baseline_zh`, `steering_only`, `text_retrieval`, `visual_retrieval`, `random_retrieval`, `text_retrieval_steering`, `visual_retrieval_steering`, `random_retrieval_steering`, plus two B gates (`text_dynamic_steering`, `visual_dynamic_steering`). Each arm scores the *same image and question*, except for the explicit translation language / retrieved **other-image** text. The two B gates simply select the saved baseline or steering-only completion, so their scores correspond exactly to a deterministic on/off inference gate.

Outputs include paired differences with bootstrap CI, per-category accuracy, and the English-minus-Chinese baseline gap. Interpreting a positive interaction term as proof of synergy or an improvement from 20 examples is unwarranted.

## CPU tests

```bash
python -m unittest discover -s cross_benchmark_transfer/tests -v
python -m py_compile cross_benchmark_transfer/*.py
bash -n cross_benchmark_transfer/run_oneclick.sh
```

### Important limitations

1. **A** retrieves captions from **different** Flickr images, which may hurt VQA rather than convey useful vocabulary. A random-retrieval control is mandatory.
2. **B** is a **binary** gate, not continuous alpha learning or gradient-based joint optimization.
3. GQA text-exact scores are sensitive to synonyms. Analyze category-level and per-example responses; do not advertise as official GQA accuracy.
4. Chinese is relatively high-resource; the experiment isolates **few paired alignment samples**, not scarce Chinese content in the VLM's pretraining. A low-resource language would be needed for the stronger claim.
5. Verify all new translation outputs before making publication-quality claims; particularly VSR spatial predicates and CV-Bench negation/number choice.
6. Repeated measurements on these public benchmarks are exploratory if the team has already used them for hyperparameter search.

## VSR image mirror / local COCO fallback

If RunPod reports `CERTIFICATE_VERIFY_FAILED` for `images.cocodataset.org`, the downloader tries the COCO public GCS bucket `https://storage.googleapis.com/images.cocodataset.org/<split>/<filename>` first, and does not turn off SSL verification. The official COCO download documentation lists `gs://images.cocodataset.org/train2017` and `val2017`. This HTTPS endpoint is not guaranteed reachable on every network. If both secure hosts fail, provide COCO JPGs locally: `COCO_IMAGE_ROOT=/workspace/coco BENCHMARKS="vsr gqa" TUNE=40 TEST=100 DATA_ROOT=/workspace/crossbench_data_v2 OUT_ROOT=/workspace/crossbench_results_v2 bash cross_benchmark_transfer/run_oneclick.sh`. The partial VSR translation cache and valid downloaded JPEGs are reusable.