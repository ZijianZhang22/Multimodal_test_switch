# Rosetta3 C+D: Composable Multilingual Alignment and Zero-shot Visual Transfer

This experiment integrates with the existing Multimodal_test_switch repository on
the experiment/vlm-unsupervised-a-b branch. It does NOT fine-tune CLIP or any
language encoder.

## Research questions

C. Given ZH->English-CLIP and DE->English-CLIP maps trained independently using
a small number of English anchor pairs per language, can the composed map
W_ZH_DE = W_ZH @ W_DE.T retrieve German captions from Chinese captions without
direct ZH-DE training pairs? Does visual OT improve retrieval relative to
text-only OT and an equally sized caption-bank control?

D. Can the same frozen, few-anchor mappings support Chinese and German
zero-shot CIFAR-10 visual classification on a previously unseen image dataset?

## Run on RunPod

    cd /workspace/Multimodal_test_switch
    git switch experiment/vlm-unsupervised-a-b
    git pull origin experiment/vlm-unsupervised-a-b

    MODE=both FIT=1 LANGUAGES='zh de' BUDGET=50 MAP_SEED=0 NUM_IMAGES=500 \
      bash rosetta_cd_eval/run_cd.sh

FIT=1 uses multilingual_rosetta/run_oneclick.sh to prepare missing language
features and maps. Already-fitted maps can be reused with FIT=0, but keep the
same MAP_OUT, languages, methods, budget, and seed.

For a C-only run on existing maps (no CIFAR download):

    FIT=0 MODE=C REPORT_OUT=/workspace/rosetta_cd_C_only \
      bash rosetta_cd_eval/run_cd.sh

For a full official CIFAR-10 10,000-image evaluation AFTER locking the setup:

    FIT=0 MODE=D NUM_IMAGES=0 \
      REPORT_OUT=/workspace/rosetta_cd_full_cifar \
      bash rosetta_cd_eval/run_cd.sh

### Environment variables

- CLIP_WORK: original CLIP-native Flickr features, default
  visual_anchor/real_work_clip_native
- LANG_WORK: multilingual_rosetta/work with translated German features
- MAP_OUT: fitted multilingual Rosetta3 maps and protocol
- REPORT_OUT: output directory for the new evaluation
- LANGUAGES: defaults to 'zh de'
- METHODS: defaults to 'pairs_only text_only joint joint_caption'
- BUDGET=50, MAP_SEED=0, NUM_IMAGES=500, DEVICE=cuda
- MODE: C, D, or both

Choose a new REPORT_OUT when changing evaluation settings. No training on
held-out evaluation pairs or CIFAR labels is performed.

## Outputs

- C_cross_language.csv: ZH->DE and DE->ZH R@1/R@5/R@10
- C_mined_heldout_pairs.csv: top-ranked pseudo-pairs on EVALUATION captions;
  never recycle this file into training.
- C_composition_check.csv: numerical direct-vs-composed cosine agreement
- C_paired_bootstrap.csv: paired retrieval differences / confidence intervals
- D_cifar_classification.csv: zero-shot accuracy for Chinese, German and CLIP
- D_paired_bootstrap.csv: method differences and confidence intervals
- D_cifar_predictions.csv and D_cifar_per_class.csv: error analysis
- protocol.json: source feature and map checksums and evaluation settings

## Methodological cautions

- "No direct ZH-DE pairs" means each language still has its own disclosed
  pairing with English. It is NOT zero-supervision or unsupervised bilingual
  discovery in the absolute sense.
- German captions are synthetic translations made by NLLB from English.
  They are not a genuine low-resource, naturally authored German corpus.
- A shared image-ID is treated as semantic relevance for retrieval, not proof
  of sentence-level translation equivalence.
- English CLIP and CLIP vision were already trained jointly. Unpaired visual
  refinement does not create vision-language grounding from scratch.
- The existing Rosetta multilingual pipeline uses shared PCA axes for CLIP
  text and vision but distinct modality means. All evaluation branches use
  the matching training centering convention.
- The Flickr retrieval test has been inspected previously; use independent
  validation for hyperparameter selection and a fresh test set to claim
  generalization.
- A single map seed and 500 CIFAR images are a pilot, NOT evidence of stable
  statistically meaningful visual-transfer improvement.

## Unit tests

    python -m unittest discover -s rosetta_cd_eval/tests -v

All required encoder models, map code and data helpers are already defined in
multilingual_rosetta/, visual_anchor/ and low_resource_clip_transfer/.
