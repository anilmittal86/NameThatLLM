# Name That LLM: High-Precision Authorship Attribution for 18 Frontier Language Models

[![Kaggle Public Score](https://img.shields.io/badge/Kaggle%20Public%20Score-0.643%20(v92%20%C2%B7%205%20Models)-brightgreen)](https://www.kaggle.com/competitions/name-that-llm)
[![Codebase Architecture](https://img.shields.io/badge/Architecture-Modular%20PyPA%20Package-blue)](#)
[![Models](https://img.shields.io/badge/5--Paradigm%20Ensemble-Qwen3--14B--v2%20%7C%20Qwen3--8B%20%7C%20BGE--M3%20%7C%20DeBERTa--v3%20%7C%20LinearSVC-orange)](#)
[![In-House Checkpoint](https://img.shields.io/badge/In--House%2014B--v2-58.17%25%20Solo%20Sinkhorn-brightgreen)](https://www.kaggle.com/datasets/anilmittal/ntl-inhouse-qwen3-14b-v2-s1best-s2frozen)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-182%20Passed%20(100%25)-brightgreen)](#)
[![Training Guide](https://img.shields.io/badge/Guide-TRAINING.md-purple)](TRAINING.md)
[![Masterclass](https://img.shields.io/badge/Tutorial-TUTORIAL.md-blue)](TUTORIAL.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](#)

> *Given an anonymous text passage, can you identify which of 18 frontier LLMs wrote it?*

**Name That LLM** is a competition-grade machine learning system built for the [Kaggle "Name That LLM"](https://www.kaggle.com/competitions/name-that-llm) challenge. In **v92** (`Ref 59249310`), it achieves **0.643 Balanced Accuracy on the Kaggle public leaderboard** — matching our heavy multi-checkpoint / specialist stack (`0.643`) using **only 5 distinct-paradigm models** (**one** `Qwen3-14B-v2` checkpoint, `Qwen3-8B v5`, `BGE-M3-v2`, `DeBERTa-v3-Large`, and `4-View LinearSVC`), `centered_head` activated strictly on shared prompt clusters, and a single final **Damped Sinkhorn** pass (`61.39%` Locked Bench-1800, `61.28%` 5-fold GroupKFold OOF).

This README tells the story of *why* this problem is hard, *what* we discovered about how LLMs write, and *how* the pipeline evolved from a 10-checkpoint two-tier stack to a streamlined **5-paradigm 0.643 ensemble**.

---

## Table of Contents

1. [The Challenge: 18 Models, One Anonymous Passage](#1-the-challenge-18-models-one-anonymous-passage)
2. [Why This Problem Is Hard: The Latent Geometry](#2-why-this-problem-is-hard-the-latent-geometry)
3. [What We Discovered: Stylistic DNA & Distillation Lineages](#3-what-we-discovered-stylistic-dna--distillation-lineages)
4. [The Hardest Part: Sister Model Collisions](#4-the-hardest-part-sister-model-collisions)
5. [How We Solve It: The Pipeline](#5-how-we-solve-it-the-pipeline)
6. [V92 Production Ensemble (0.643 with 5 Models) & Pipeline Evolution](#6-v92-production-ensemble-0643-with-5-models--pipeline-evolution)
7. [Technical Architecture Deep Dive](#7-technical-architecture-deep-dive)
8. [Benchmark & Submission History](#8-benchmark--submission-history)
9. [Approved Clean Datasets Standard (Strict Requirement)](#9-approved-clean-datasets-standard-strict-requirement)
10. [Getting Started](#10-getting-started)
11. [Documentation & Learning Resources](#11-documentation--learning-resources)

---

## 1. The Challenge: 18 Models, One Anonymous Passage

You're given a text passage — an answer to a question, an essay, a creative piece — with no metadata, no timestamps, no usernames. Your job: identify which of **18 specific frontier LLMs** authored it. Not *which family* (that would be easier), but *which exact model*.

```
 Anthropic Claude (5):  claude-fable-5, claude-opus-4-6, claude-opus-4-8,
                        claude-opus-5, claude-sonnet-5

 OpenAI GPT (5):       gpt-5.5, gpt-5.6-luna, gpt-5.6-sol,
                        gpt-5.6-terra, gpt-6-astra

 Google Gemini (4):    gemini-3.1-pro-preview, gemini-3.6-flash,
                        gemini-3.7-flash, gemini-3.8-flash

 Zhipu GLM (2):        glm-5.3, glm-5.3-flash

 Solo Artists (2):     kimi-k3 (Moonshot), qwen3.8-max (Alibaba)
```

Random guessing yields $1/18 = 5.56\%$. Our 5-model production system (**v92**) reaches **64.3% on the Kaggle public leaderboard** — an $11.6\times$ lift over random chance. But getting there required understanding *why* some models are easy to tell apart while others are nearly impossible.

---

## 2. Why This Problem Is Hard: The Latent Geometry

To understand the challenge, we ran a controlled experiment: **1,800 unleaked text completions** (100 per model) were generated against **identical prompts** and passed through our frozen Qwen3-14B backbone to extract 40,960-dimensional stylistic hidden states. The result reveals a striking asymmetry in attribution difficulty:

<p align="center">
  <img src="assets/analysis_of_prompts_different_ai_models_infographic.jpg" alt="Analysis of Prompts from Different AI Models: t-SNE Manifold and Cosine Similarity Matrix" width="850"/>
</p>

**What you're seeing:**
- **Panel A (t-SNE Manifold):** Each dot is one text passage, colored by its authoring model family. Models that write similarly cluster together. Models that write differently drift apart.
- **Panel B (Cosine Similarity Matrix):** The pairwise angular similarity between all 18 model centroids. Red = similar writing styles. Blue = distinct styles.


### The Core Asymmetry

| Metric | **Inter-Family Pairs** (e.g. Claude ↔ Gemini) | **Intra-Family Pairs** (e.g. Gemini 3.7 ↔ 3.8) | Significance |
| :--- | :---: | :---: | :--- |
| **Mean Cosine Similarity** | $-0.162$ | $+0.495$ | Different families write in *orthogonal directions*; siblings write almost identically. |
| **Max Similarity** | $+0.748$ (claude-fable ↔ glm-5.3) | $+0.942$ (gemini-3.7 ↔ 3.8-flash) | Siblings share 94% of their latent trajectory. |
| **Separation Angle** | ≈ 99.3° (Wide) | **≈ 19.6°** (Razor-thin) | Fisher separability drops **18.6×** within families. |

Telling Claude from Gemini is easy — they live on opposite sides of the manifold. Telling `gemini-3.7-flash` from `gemini-3.8-flash` is the hard problem: their centroids differ by only 19.6°, and prompt-level noise easily overwhelms that tiny signal.

---

## 3. What We Discovered: Stylistic DNA & Distillation Lineages

Beyond the raw geometry, we measured **six concrete writing habits** across all 18 models and used hierarchical clustering to reconstruct their stylistic family tree:

<p align="center">
  <img src="assets/llm_stylistic_fingerprints_infographic.jpg" alt="LLM Stylistic DNA Radar Chart and Phylogenetic Distillation Tree" width="850"/>
</p>

**How to read this:**
- **Panel A (Radar Chart):** Each colored shape is one model's "writing DNA" across six measurable axes — straight quote ratio, punctuation cadence, sentence length, contraction density, formality, and word diversity. Models with similar shapes write similarly.
- **Panel B (Dendrogram):** A family tree reconstructed from the stylistic measurements. Models that merge at the bottom are stylistic twins; those that merge only at the top are stylistically distant.

### Three Headline Discoveries

**1. The Straight Quote Divide — A Near-Perfect Family Separator**

Every LLM has a preference for ASCII straight quotes (`"`, `'`) versus typographic curly quotes (`"`, `"`). This single feature separates families remarkably well:
- **GLM & Chinese Frontier** models (GLM, Kimi, Claude-Fable) emit 70–88% straight quotes.
- **GPT Family** strictly favors curly quotes — only 20–26% straight.
- **Gemini** sits exactly in the middle at 46–48%, a near-perfect 50/50 split.

**2. Gemini's "Zero-Cadence" Writing Style**

Across all four Gemini models, em-dash (`—`) and semicolon (`;`) frequency is near zero (1.4–1.6 per 1,000 words). In contrast, GLM and Kimi emit 10× more (15.7–17.0 per 1,000 words). Gemini writes in clean, minimalist bullet-point prose with almost no rhetorical punctuation.

**3. GLM ↔ Claude: Hidden Distillation Footprint**

The dendrogram reveals that GLM models branch directly into the Claude subtree at a very low distance ($d \approx 0.28$), while Gemini branches off at the very top ($d \approx 0.95$). Combined with the $+0.75$ cosine similarity from our latent analysis, this provides strong evidence that GLM's post-training alignment incorporates substantial Claude-distilled synthetic data. Similarly, `qwen3.8-max` branches adjacent to `gpt-5.5`, sharing typographic quote conventions and punctuation cadence.

---

## 4. The Hardest Part: Sister Model Collisions

The real battleground is **within** families — separating models that share the same pretraining backbone but differ only in fine-tuning or scale. We zoomed into the Gemini family and mapped every model's per-class accuracy shift:

<p align="center">
  <img src="assets/sister_decoupling_and_confusion_geometry.jpg" alt="Gemini Sister Sub-Space Geometry and 18-Model Accuracy Shift Dumbbell Chart" width="850"/>
</p>

**How to read this:**
- **Panel A (Gemini PCA Sub-Space):** Each dot is one Gemini text passage projected into its family's principal component space. The shaded ellipses show 1-standard-deviation confidence regions. Where ellipses overlap, the classifier cannot reliably distinguish between those models.
- **Panel B (Dumbbell Chart):** For each model, the grey circle shows baseline accuracy (plain head alone) and the colored diamond shows accuracy after the full Gated + Sinkhorn pipeline. The connecting line shows how much the pipeline helps (green = rescue) or hurts (red = drop).

### Why Sisters Collide — And How We Fix It

The angular margin between `gemini-3.7-flash` and `gemini-3.8-flash` is only 19.6°. In 40,960-dimensional space, the Euclidean distance between their normalized centroids is:

$$d(\mathbf{\mu}_A, \mathbf{\mu}_B) = \sqrt{2(1 - \cos \theta)} \approx 0.341$$

Compare this to an inter-family pair like Gemini ↔ Claude with $d \approx 1.470$. The margin is **4.3× narrower**, and the Fisher separability drops by **18.6×**. Prompt-level topic noise easily drowns out the true author signal.

**The solution:** Instead of training a single high-capacity LoRA adapter (which overfits prompt noise on small data), we train a $L_2$-regularized Ridge classifier on **16,720 balanced samples** across thousands of diverse prompts. The massive volume cancels out prompt variance ($\mathbb{E}[\epsilon_{\text{prompt}}] \to 0$), letting the linear boundary find the true 19.6° separating hyperplane.

### Biggest Accuracy Rescues from the Pipeline

| Model | Baseline → Gated+Sinkhorn | Lift |
| :--- | :---: | :---: |
| `claude-opus-5` | 80% → 93% | **+13%** |
| `gpt-6-astra` | 83% → 91% | **+8%** |
| `claude-sonnet-5` | 74% → 80% | **+6%** |
| `claude-fable-5` | 28% → 34% | **+6%** |
| `gemini-3.7-flash` | 34% → 39% | **+5%** |

The stubborn bottlenecks remain `glm-5.3` and `glm-5.3-flash`, which lose accuracy when uniform Sinkhorn mass balancing is enforced — they need a dedicated 1-vs-1 tie-breaker gate.

---

## 5. How We Solve It: The Pipeline

In **v92** (`configs/production_ensemble.json` `v3.0.0`), the production pipeline distills our earlier 10-checkpoint two-tier architecture down to a fast, clean **5-paradigm calibrated log-linear ensemble** (`Qwen3-14B-v2` + `Qwen3-8B v5` + `BGE-M3-v2` + `DeBERTa-v3-Large` + `4-View LinearSVC`), activating prompt-centered `centered_head` only on shared prompt clusters and finishing with **one Damped Sinkhorn pass (`alpha = 0.50`)** at the very end. Because all five models come from distinct architectures and training paradigms, v92 hits **0.643 on the Kaggle public leaderboard** — matching our heavy multi-checkpoint / specialist stack using a **single 14B trunk** (`qwen3_14b_inhouse_v2`).

> *Historical architectural diagram from our heavy two-tier stack (v44–v80):*

<p align="center">
  <img src="assets/inference_pipeline_architecture.jpg" alt="Inference Pipeline Architecture" width="750"/>
</p>

---

## 6. V92 Production Ensemble (0.643 with 5 Models) & Pipeline Evolution

### V92 Calibrated 5-Paradigm Ensemble (`configs/production_ensemble.json` `v3.0.0`)

Fit via 5-fold `GroupKFold` (`lambda_reg = 0.20`) on **1,800 strictly unseen Bench-1800 holdout prompts** (`mean_T_global = 0.7837`, `mean_gw = 0.0`, single `damped_sinkhorn(alpha = 0.50)` pass):

| Paradigm | Model / Checkpoint Key | Solo Bench-1800 (Raw → Sinkhorn) | Final Weight | Temperature (`T_m`) | Role in V92 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **14B Causal LLM (V2 Frozen Stage-2)** | `Qwen3-14B-v2` (`qwen3_14b_inhouse_v2`) | 56.56% → **58.17%** | **31.28%** | `0.9534` | `stage1_best` (27 layers, `clean_master_pool_v3`) + frozen-backbone Stage-2 `centered_head` (`twin_ratio = 0.15` on shared prompt clusters only; singletons stay plain) |
| **8B Causal LLM (6-Fold Averaged)** | `qwen3_8b_v5` | 53.67% → **53.89%** | **29.11%** | `1.4794` | Independent 8B causal representation averaged across 6 fold LoRA adapters |
| **Bi-Encoder + Ridge** | `BGE-M3-v2` (`bge_m3`) | 50.50% → **50.94%** | **20.45%** | `1.2747` | Drop-`<s>` 8-layer mean pool + baked `0.35` neural / `0.65` ridge classification head |
| **Surface & N-Gram Stylometry** | `LinearSVC (4-View)` (`svc_4view`) | 40.72% → **41.11%** | **10.63%** | `0.2495` | 4-view TF-IDF LinearSVC (`char`, `word`, `shape`, `function + punctuation`) |
| **Masked-LM Encoder** | `DeBERTa-v3-Large` (`deberta_p2`) | 45.56% → **47.44%** | **8.53%** | `1.9496` | Bidirectional 24-layer FP32 encoder providing orthogonal syntax/cadence calibration |

| Metric (`Bench-1800` & Kaggle LB) | Old 6-Model Baseline (`v2.2.0`) | All-15 Backward Pruned (`8` Active Models) | **V92 5-Paradigm Ensemble (`v3.0.0`)** |
| :--- | :---: | :---: | :---: |
| **5-Fold OOF Raw BAcc (NLL)** | 59.72% (`1.1230`) | 60.67% (`1.1049`) | **60.00%** (`1.1200`) |
| **5-Fold OOF Damped Sinkhorn** | 59.94% | 61.50% | **61.28%** |
| **Locked Damped Sinkhorn (`NLL`)** | 59.89% (`1.0905`) | 61.22% (`1.0637`) | **61.39%** (`1.0705`) |
| **Kaggle Public Leaderboard** | 0.637 (`58917607`) | — | **0.643** (`59249310` · only 5 models) |

> **Why 5 distinct paradigms beat running all 15 candidates blindly:** Fitting L-BFGS / backward pruning over all 15 non-v1 candidates assigns ~70% combined weight to overlapping Qwen checkpoints and zeroes out `DeBERTa-v3-Large` (`0.0`), dropping Locked Bench-1800 from **61.39%** to **61.22%**. Enforcing one strong model per paradigm keeps orthogonal signal alive and matches our heavy `0.643` Kaggle LB benchmark with a single 14B trunk and zero specialist gates.

### Historical Step-by-Step Accuracy Lift (Early Stack: Random 5.56% → 0.622 in v44)

| Step | Component Added | What It Does | Lift ($\Delta$ BAcc) | Cumulative |
| :---: | :--- | :--- | :---: | :---: |
| **—** | **Random Guess** | Uniform selection across 18 classes ($1/18$) | — | **5.56%** |
| **1** | **Primary Causal Trunk** (`Qwen3-14B`) | 8-layer pooled hidden states ($D = 40,960$) with LayerNorm classification head | +46.38% | **51.94%** |
| **2** | **Surface Stylometry** (4-View LinearSVC) | Char, word, shape, and function-word n-grams capture punctuation habits and uppercase frequency | +4.45% | **56.39%** |
| **3** | **Subword Lexical Ensemble** (5-View BPE + SGD) | Complementary Byte-Pair Encoding subword features with style twin centering | +0.28% | **56.67%** |
| **4** | **Secondary Trunks** (Qwen2.5-14B + DeBERTa-v3) | Distinct pretraining representations with Ledoit-Wolf covariance floors | +0.90% | **57.57%** |
| **5** | **Multi-Resolution Twins** ($W_c, b_c$) | Prompt-centroid subtraction strips topic semantics, isolating pure style signal | +1.20% | **58.77%** |
| **6** | **384D Joint Spectral Bank** | Top-64 unsupervised PCA eigenvectors across 3 trunks with Ridge meta-classifier (CV OOF = 0.6441) | +1.50% | **60.27%** |
| **7** | **Exact $2^{18}$ Bitmask DP Solver** | Dynamic programming over 262,144 author configurations enforcing 1 author per prompt | +1.25% | **61.52%** |
| **8** | **Orthographic Shield** | Bayesian log-penalties on typographic curly quotes (rules out Claude/GLM) | +0.35% | **61.87%** |
| **9** | **Sinkhorn-Knopp Balancing** | 300-step multiplicative row-column scaling equalizing class marginals to $N/18$ | +0.30% | **≈ 62.2%** |

### Model Lineage & Dataset Provenance

<p align="center">
  <img src="assets/model_lineage_and_provenance.jpg" alt="Model Lineage & Dataset Provenance Map" width="750"/>
</p>

---

## 7. Technical Architecture Deep Dive

The codebase lives in `src/namethatllm/` as a modular PyPA package with five decoupled modules:

### Module 1: Subprocess Multi-Pool Lexical Engine (`lexical_engine.py`)
- **Memory Isolation**: Runs in a subprocess before GPU loading, freeing all host RAM before CUDA initialization.
- **Multi-Pool Discovery**: Aggregates all available pool parquets (78,000+ unique training passages).
- **Output 1 (`log_p_svc_main`)**: 4-view `LinearSVC(C=0.50)` over char n-grams (3,5), word n-grams (1,3), shape patterns (2,6), and function words + punctuation syntax (1,3).
- **Output 2 (`p_lex_comp`)**: 5-view BPE subwords (75k features) + SGDClassifier + prompt-centered style twin + 4 within-family specialist refiners.
- **Continuous Handwriting Model**: 26 rhythm, punctuation, and contraction density features with StandardScaler-normalized LogisticRegression.
- **Discrete Rule Extraction**: Strips fenced code blocks and returns structural `rule_flags_test (N, 4)`.

### Module 2: Multi-Trunk Neural Extractors (`neural_extractor.py`)
- **4 Active Production Checkpoints in V92** (`1` per neural paradigm):
  - Trunk 1 (`Qwen3-14B`): `qwen3_14b_inhouse_v2` (`stage1_best` + frozen-backbone Stage-2 `centered_head`, 27 layers, `D = 40,960`)
  - Trunk 3 (`Qwen3-8B`): `qwen3_8b_v5` (6-fold averaged LoRA adapters across folds `0..4` + full)
  - Trunk 4 (`DeBERTa-v3-large`): `deberta_p2` (24-layer FP32 encoder)
  - Trunk 8 (`BGE-M3`): `bge_m3` (`BGE-M3-v2` multi-layer drop-`<s>` pooling + fused neural/ridge head)
- **Live Accuracy Gating & Verification**: Each candidate head is validated against canonical 18-class order (`Auto-align` where legacy checkpoints used alphabetical labels; `In-House` v2 checkpoints use canonical labels directly).
- **Dynamic bfloat16 Overflow Rescue**: Detects activation blowup (> 65,504) in deep layers and selectively recomputes affected rows in `bfloat16`.
- **Reversible LoRA**: In-place GPU merge ($W_{\text{eff}} = W_0 + \frac{\alpha}{r} BA$) with bit-exact CPU snapshot restoration to prevent cumulative FP16 drift.

### Module 3: wPCA, $2^{18}$ DP & Spectral Bank (`wpca_gaussian.py`, `spectral_bank.py`)
- *(Used in earlier v40–v80 heavy stacks; bypassed automatically in **v92** via `models` gating to cut inference runtime and complexity.)*
- **Within-Prompt Covariance (wPCA)**: Fits on 1,620 balanced rows (90 prompts × 18 classes). Prompt-mean subtraction isolates authorial style from topic semantics.
- **Exact Author Posterior**: Forward-backward bitmask DP over all $2^{18} = 262,144$ author configurations, enforcing exactly one author per prompt.
- **384-Dim Joint Spectral Bank**: Top-64 PCA components from 3 neural trunks with Ridge meta-classifier (0.6441 OOF BAcc).

### Module 4: Calibrated Log-Linear Fusion & Postprocessing (`ablation.py`, `postprocess.py`)
- **L2-Regularized Temperature-Scaled Log-Linear Pooling (`configs/production_ensemble.json`)**: Learns per-model temperatures $T_m$, simplex weights $w_m$, and global temperature $T_{\text{global}}$ via 5-fold `GroupKFold` L-BFGS optimization.
- **Shared-Group-Only `centered_head`**: For `Qwen3-14B-v2`, blends multi-resolution prompt-centered logits (`0.50 / 0.30 / 0.20` over hybrid clusters at `0.85 / 0.72 / 0.60`, `twin_ratio = 0.15`) strictly on multi-sample prompt clusters; singletons remain 100% plain.
- **Typographic Curly-Quote Shield**: $-1.0$ log-penalty on Claude & GLM when curly quotes are detected (no Claude specialist gate required in **v92**: `claude_specialist_weight = 0.0`).
- **Final Damped Sinkhorn (`alpha = 0.50`, `iters = 100`)**: Single iterative row/column marginal balancing pass applied at the very end.

### Module 5: Two-Stage LoRA Training (`trainer.py`, `modal_trainer.py`)
- **Cloud Training on Modal A100-80GB / H100**: Qwen3-14B-Base (truncated to 27 layers) with FlashAttention-2 and Logit Adjustment (`tau = 1.0`).
- **V2 Frozen-Backbone Stage 2 (`modal_stage2_frozen`)**: Resumes from `stage1_best`, freezes LoRA backbone + LayerNorms + `plain_head` bit-for-bit, trains regularized `centered_head` (`weight_decay = 0.05`, SWA) on prompt-centered groups, fits `wPCA_bank.npz`, and exports `adapter/`, `heads.safetensors`, `meta.json`, and GroupKFold OOF reports.
- **Hard-Class Upweighting** ($1.40\times$) and **Sibling Margin Penalty Boosts** (`family_margin = 0.40`).

---

## 8. Benchmark & Submission History

| Version | Ref | Public Score | Key Advancement |
| :---: | :---: | :---: | :--- |
| **v92** | `59249310` | **0.643** | **Streamlined 5-Paradigm Ensemble**: achieves **0.643** with **only 5 models** (`Qwen3-14B-v2` `s1best_s2frozen` + `qwen3_8b_v5` + `BGE-M3-v2` + `LinearSVC` + `DeBERTa-v3-Large`), group-only `centered_head`, zero specialist gates, single Damped Sinkhorn (`alpha=0.50`) |
| **—** | `58917607` | **0.637** | Old 6-model calibrated ensemble baseline (`qwen3_14b_inhouse` + `p2` + `ts` + `qwen3_8b_v5` + `BGE-M3-v2` + `LinearSVC`) |
| **V57 recheck** | `58462014` | **0.643** | Heavy multi-checkpoint + specialist stack verification |
| **v80** | `58271433` | **0.600** | In-House 14B Plain Head + 4 specialist gates + Soft Sinkhorn |
| **v58** | `57935764` | **0.644** | 4-family spectral gates + cavity repulsion + soft sinkhorn + typobayes + deberta twin |
| **v57** | `57915394` | **0.646** | Heavy 6-fold averaging + multi-trunk stack + 0.7905 spectral OOF (peak prior multi-trunk score) |
| **v55** | `57902758` | **0.645** | Multi-scale marginal lift + smooth NLL tie-breaker + v5 set |
| **v48** | `57795094` | **0.621** | In-House LoRA24 activated (73.19% validation), 0.6441 Joint Spectral Bank OOF |
| **v46** | `57774506` | **0.620** | Live accuracy gate, `heads.pt` auto-discovery |
| **v45** | `57740226` | **0.621** | Unified Handwriting & Orthographic Rules, CPU snapshot isolation |
| **v44** | `57725771` | **0.622** | Zero-RAM in-place unmerge, multi-resolution twins, 384-dim Spectral Bank |
| **v42** | `57722364` | **0.613** | Two-tier convex fusion (85/15 blend) |
| **v40** | `57707605` | **0.612** | Dynamic bfloat16 overflow rescue, full-rank wPCA covariance |
| **v30** | `57696915` | **0.604** | Crash-proof cluster splitting, pre-Sinkhorn orthographic shield |
| **v26** | `57664232` | **0.605** | Memory-isolated subprocess lexical engine |
| **v19** | `57628730` | **0.551** | Multi-trunk neural extraction with within-prompt Gaussian covariance |
| **v15** | `57595711` | **0.491** | Attention-sink zeroed pooling, soft adaptive prompt centering |

---

## 9. Approved Clean Datasets Standard (Strict Requirement)

> [!IMPORTANT]
> **STRICT DATASET POLICY**: Only the following two files are approved and verified for project use. **Do not consider, mix, or train on any other datasets.**

| Dataset File | Role | Samples | Quality & Decontamination Guarantees |
| :--- | :--- | :---: | :--- |
| [`local_data/clean_master_pool_v2.parquet`](local_data/clean_master_pool_v2.parquet) | **In-House Model Training** (LoRA backbones & specialists) | **166,346** | **100% Decontaminated V2**. Repaired `\n` formatting, purged corrupt proxy-misrouted rows, added `prompt_canon` and `source_fidelity`, and verified 0% overlap with `train.csv` and `clean_benchmark_1800_rows.parquet`. Strictly mapped to the 18 canonical competition classes. |
| [`local_data/clean_benchmark_1800_rows.parquet`](local_data/clean_benchmark_1800_rows.parquet) | **Local Offline Evaluation & CV Scoring** | **1,800** | **Strictly Unseen & Unleaked**. Perfectly balanced across all 18 canonical models (100 rows per class). Has **0.00% leakage** / overlap with `clean_master_pool.parquet`, providing an authentic offline benchmark signal. |

> [!WARNING]
> **Blacklisted / Quarantined Data**: All other legacy files (such as raw `pool_120k.parquet` or uncurated community proxy pools) contain corrupt fallback-routed Gemini 3.7 synthetic rows and overlap with the evaluation benchmark. They are quarantined under `local_data/quarantine/` and must **NEVER** be used for model training or evaluation.

---

## 10. Getting Started

### Repository Layout

```
NameThatLLM/
├── pyproject.toml                       # Package build metadata and dependencies
├── README.md                            # This file
├── TRAINING.md                          # In-depth training guide & mathematical formulations
├── TUTORIAL.md                          # Technical masterclass & mathematical foundations
├── local_data/                          # Clean data directory (STRICTLY these two files)
│   ├── clean_master_pool_v2.parquet     # Approved 166k V2 clean training pool
│   ├── clean_benchmark_1800_rows.parquet# Approved 1,800 unseen holdout benchmark
│   └── quarantine/                      # Purged corrupt Gemini 3.7 records (DO NOT USE)
├── configs/
│   ├── production_ensemble.json         # Declarative weights, floors, and thresholds
│   ├── train_qwen.json                  # Canonical Two-Stage Qwen3-14B config (Modal & Kaggle profiles)
│   ├── train_bge.json                   # BGE-M3 encoder LoRA config
│   ├── train_deberta.json               # DeBERTa-v3-Large specialist suite config
│   ├── phase3_gates.json                # Family MLP/Ridge gate configs
│   ├── phase3_specialists.json          # Per-family specialist training suite
│   └── export_embeddings.json           # Multi-layer embedding extraction config
├── kernels/
│   ├── submission/                      # Compiled Kaggle submission notebook
│   └── training/                        # Compiled Kaggle training notebook
├── scripts/
│   ├── compile_notebook.py              # Single-source AST compiler
│   ├── data_preparation.py             # Master dataset preparation and decontamination pipeline
│   ├── evaluate_local.py                # Local benchmark holdout scoring
│   ├── modal_trainer.py                 # Modal GPU serverless cloud training orchestrator
│   ├── benchmark_feature_manager.py     # Benchmark Z matrices manager and Kaggle indexer
│   └── push_submission.py               # Automated test, compile, and push runner
├── src/namethatllm/                     # Production Python package
│   ├── config.py                        # Labels, families, path resolvers
│   ├── lexical_engine.py                # Multi-pool lexical classifiers
│   ├── neural_extractor.py              # 4-trunk LoRA extraction
│   ├── wpca_gaussian.py                 # wPCA, cluster splitting, exact DP
│   ├── spectral_bank.py                 # Joint Spectral Bank
│   ├── postprocess.py                   # Fusion, gates, shield, Sinkhorn
│   ├── trainer.py                       # Two-stage LoRA training engine
│   ├── ablation.py                      # Zero-leakage holdout benchmarks
│   └── pipeline.py                      # Top-level orchestrator
└── tests/                               # 182 unit & integration tests (100% pass)
```

### Installation

```bash
pip install -e . --no-deps
```

### Running Tests

```bash
pytest -q
```

### Calibrating & Locking Ensemble Weights Locally

```bash
python scripts/evaluate_local.py --mode calibrate --cache-file kaggle_out_v88/local_eval_cache.npz --bge-preds reports/bge_v2_stage1_preds.npz --v2-preds local_data/qwen3_14b_v2_s1best_s2frozen_bench1800_preds.npz --v2-twin-ratio 0.15 --lam 0.20 --models "Qwen3-14B-v2" "qwen3_8b_v5" "BGE-M3-v2" "LinearSVC (4-View)" "DeBERTa-v3-Large" --lock-config
```

### Compiling Notebooks & Pushing to Kaggle

```bash
# Compile all (submission + training)
python scripts/compile_notebook.py --target all

# Test, compile, and push submission kernel to Kaggle
python scripts/push_submission.py
```

### Cloud Training on Modal (A100-80GB / H100)

```bash
# 1. Sync data to cloud volume
python scripts/modal_trainer.py sync

# 2. Smoke test (2 minutes on A100)
python scripts/modal_trainer.py smoke

# 3. Full V2 Stage-1 training (detached) & frozen-backbone Stage-2 calibration
python scripts/modal_trainer.py run --config configs/train_qwen.json --profile modal_160k --spawn
python scripts/modal_trainer.py run --config configs/train_qwen.json --profile modal_stage2_frozen

# 4. Pull trained checkpoint locally
modal volume get ntl-checkpoints export_inhouse_qwen3_14b_v2_160k_s1best_s2frozen ./checkpoints/
```

---

## 11. Documentation & Learning Resources

- [**TRAINING.md**](TRAINING.md): Deep-dive into Two-Stage LoRA training, multi-layer interior pooling, prompt-mean centering, Modal A100 benchmarks, and family specialists.
- [**TUTORIAL.md**](TUTORIAL.md): Comprehensive technical masterclass on wPCA, exact $2^{18}$ dynamic programming, Sinkhorn-Knopp mass balancing, and pairwise error mitigation.
