# Memorization Detection in Diffusion Models via Text Embedding Interpolation

This package provides Jc-only and joint Jc/Jx memorization detection for Stable Diffusion v1.4 and v2.0, including prompt sets, deterministic noise generation, batch launchers, and automatic AUC and TPR@1%FPR evaluation.

## Installation

Use Python 3.11 or 3.12 and install a PyTorch build suitable for your CUDA environment. From the package directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. The default dtype is bfloat16. Use a CUDA-capable GPU supporting bfloat16, or select `--dtype float32`. Set `--batch-size` to control prompt batching. CPU execution is available with `--device cpu --dtype float32`.

Models are loaded from `CompVis/stable-diffusion-v1-4` and `sd2-community/stable-diffusion-2`. Configure Hugging Face authentication locally if required for model access. Model licenses and access conditions apply. An existing Diffusers-format checkpoint can be selected with `--model-path /path/to/model --local-files-only`. Its directory must contain `tokenizer`, `text_encoder`, `unet`, and `scheduler`. Use `--revision COMMIT` to select a model revision.

## Run

The shell launcher accepts the model, number of initial noises, and feature variant:

```bash
# 100 initial noises; evaluate both Jc-only and joint features
bash run_experiment.sh sd14 100 both
bash run_experiment.sh sd2 100 both

# Four initial noises
bash run_experiment.sh sd14 4 both
bash run_experiment.sh sd2 4 both

# One initial noise; select a feature variant
bash run_experiment.sh sd14 1 jc
bash run_experiment.sh sd2 1 joint

# Run both models sequentially
bash run_all.sh 100
```

The variants are `jc`, `joint`, and `both`. The `jc` variant computes gradients with respect to text embeddings. The `joint` variant computes text and input gradients in a shared backward pass. The `both` option evaluates both feature variants using the shared feature extraction.

On Windows, pass Python options to the batch file:

```bat
run_experiment.bat --model sd14 --num-noises 100 --variant both
run_experiment.bat --model sd2 --num-noises 4 --variant both
```

Direct Python execution is also supported:

```bash
python run.py --model sd14 --num-noises 4 --variant both
python run.py --help
```

Set `PYTHON=python` when using the shell launcher in an environment that provides `python` as its interpreter name.

## Detection features

The model prediction is converted to the normalized conditional score at the selected timestep. The detector estimates the features from Section 3.2:

- Text sensitivity: $n_c = \|J_c\|_F$.
- Input sensitivity: $n_x = \|J_x + I\|_F$.

For each matrix $A$, the squared Frobenius norm is estimated from $K$ independent output-space probes as $K^{-1}\sum_k \|A^\top u_k\|_2^2$. The feature is the square root of this estimate. For the input feature, each vector–Jacobian product is computed as $(J_x+I)^\top u = J_x^\top u + u$.

**Rademacher probes are the default.** Their entries independently take the values −1 and +1 with equal probability and satisfy $\mathbb{E}[uu^\top]=I$. Gaussian probes are selectable through `--probe-distribution gaussian`.

```bash
bash run_experiment.sh sd14 4 both --probe-distribution rademacher
bash run_experiment.sh sd2 4 both --probe-distribution gaussian
```

## Settings and seeds

| Setting | SD v1.4 | SD v2.0 |
| --- | --- | --- |
| Model | CompVis/stable-diffusion-v1-4 | sd2-community/stable-diffusion-2 |
| Latent tensor | 4 × 64 × 64 | 4 × 96 × 96 |
| Memorized prompts | 500 | 219 |
| Non-memorized prompts | 500 | 500 |
| Initial-noise seed | 42 | 42 |
| Hutchinson seed | 123456 | 123456 |
| Noise-grouping seed | 0 | 0 |
| Hutchinson probes K | 4 | 4 |
| Probe distribution | Rademacher | Rademacher |
| Training timestep index | 981 | 981 |
| Model dtype | bfloat16 | bfloat16 |
| Prompt batch size | 4 | 4 |

Initial noise $i$ uses seed `42 + i`, giving seeds 42–141 for 100 noises. Each noise is generated on CPU in float32 and reused across the prompts. Probe generation is seeded by the Hutchinson seed, latent shape, prompt category/index, noise index, and probe index. The three seed settings are configurable:

```bash
bash run_experiment.sh sd14 4 both --seed 100 --hutchinson-seed 200 --group-seed 7 --output results/custom
```

Use `--latent-resolution`, `--timestep`, `--num-probes`, `--dtype`, and `--batch-size` to select execution settings. `--norm-mode float32` performs the norm reduction in float32. `--limit-per-class N` selects the first N prompts in each category for a quick execution check.

## Evaluation

`--num-noises N` sets the number of initial noises. `--group-sizes n ...` sets how many noises are averaged per detection score. The settings used for Table 2 are N=100 with n=1 and n=4.

| Generated noises N | Default evaluated n | Number of groups |
| --- | --- | --- |
| 100 | 1, 4 | 100, 25 |
| 4 | 1, 4 | 4, 1 |
| 1 | 1 | 1 |

Noise indices are partitioned into disjoint groups using the grouping seed. Norm features are averaged within each group. For Jc-only, the averaged text sensitivity is used as the scalar score. For the joint feature, StandardScaler and logistic regression are fitted on the evaluated labeled prompt set separately for each group. The regression decision function supplies the scalar score.

AUC is the area under the empirical ROC curve. TPR@1%FPR is the maximum empirical TPR whose FPR is at most 0.01. The summary reports the mean and sample standard deviation across groups. With one group, the standard deviation is recorded as `null`.

```bash
bash run_experiment.sh sd14 100 both --group-sizes 1 4 --output results/sd14_run
python evaluate.py results/sd14_run --group-sizes 1 4 --group-seed 0
```

## Prompt files

Each nonempty line is one prompt. The four original benchmark files are:

- `prompts/sd1_mem.txt`: 500 memorized prompts for SD v1.4.
- `prompts/sd2_mem.txt`: 219 memorized prompts for SD v2.0.
- `prompts/sd1_nmem.txt`: 500 non-memorized prompts for SD v1.4.
- `prompts/sd2_nmem.txt`: 500 non-memorized prompts for SD v2.0.

The memorized prompt sets are attributed to Webster (2023), *A Reproducible Extraction of Training Images from Diffusion Models*. The non-memorized pool draws on COCO, Lexica, Tuxemon, and GPT-4, as described in Section 5.1. Prompt order determines prompt indices for deterministic probe generation. Third-party material remains subject to its applicable terms.

### Expanded SD v1.4 benchmark

Two additional prompt files contain the exact expanded sets used for the MemBench experiment (Appendix K):

- `prompts/sd1_mem_extended.txt`: 3,000 memorized image trigger prompts from [MemBench (Hong, Oh, and Sung, 2024)](https://arxiv.org/abs/2407.17095). This is the `prompt` column of the official `SD1_final.csv`, with text and row order preserved. [Official dataset](https://github.com/chunsanHong/MemBench_code/blob/main/SD1_final.csv).
- `prompts/sd1_nmem_extended.txt`: 3,000 presumed non-memorized prompts. The first 500 lines preserve `sd1_nmem.txt`, followed by 834 COCO prompts, 833 Lexica prompts, and 833 random strings.

The additional controls follow the diverse-source approach of Wen et al. (2024), rather than using the unavailable original 2,000-prompt subset. COCO captions come from `ChristophSchuhmann/MS_COCO_2017_URL_TEXT` (revision `e03f8abd98a208fd0da71e7b0c7af9b0c36d64b6`, train split). Lexica prompts come from `Gustavosta/Stable-Diffusion-Prompts` (revision `d816d4a05cb89bde39dd99284c459801e1e7e69a`, test split). Random strings follow [Wen's public token-sampling code](https://github.com/YuxinWenRick/diffusion_memorization/blob/c8fe471d80b62213bdc8a384543ff44b44c62020/optim_utils.py). LAION was omitted because its official data files required authentication.

The new controls were deduplicated against the existing controls and one another using Unicode NFKC normalization, case folding, and whitespace collapse. Added prompts matching the available memorized lists under the same normalization were excluded. No detector or SSCD filtering was performed. Original prompt order is preserved for deterministic Hutchinson probes.

The expanded experiment uses 12 initial noise seeds, 42–53. For n=4, the groups are 42–45, 46–49, and 50–53. Table 17 reports mean and sample standard deviation across groups. The joint projection uses in-sample StandardScaler and logistic regression, as in Section 5.1. These additional files are supplied as data; the package launchers retain their original default prompt files and noise-count options.

## Output files

Each run writes to a new directory under `results/`, or to the directory selected by `--output`:

- `scores.jsonl`: squared norms and norm features for each prompt and noise.
- `metadata.json`: execution settings, prompt checksums, seeds, library versions, and completion status.
- `metrics.json`: per-group metrics, summary statistics, grouping, and regression parameters.
- `metrics.csv`: summary table.

Existing nonempty output directories are rejected. Interrupted runs are marked incomplete. The evaluator checks that all prompt/noise combinations are present and rejects duplicate or non-finite scores. Re-running `evaluate.py` updates the metric summaries from the saved features.

## Checks

The CPU tests cover the analytical Jacobian features, deterministic noise and probes, Jc-only and joint computation, evaluation groups, and local model loading for both prediction parameterizations:

```bash
python -m unittest discover -s tests -v
```

File checksums are provided in `MANIFEST.sha256`.
