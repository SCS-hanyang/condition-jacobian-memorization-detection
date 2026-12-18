# Memorization Detection in Diffusion Models via Text Embedding Interpolation

[Changsu Shin](https://github.com/SCS-hanyang), Jinseong Park, Sungyoon Lee<br>
Department of Artificial Intelligence, Hanyang University<br>
ICLR 2027

[Project page](https://scs-hanyang.github.io/condition-jacobian-memorization-detection/) | [Paper](https://openreview.net/forum?id=kz4LsXfdX1)

Text-to-image diffusion models sometimes reproduce a training image for certain prompts. We analyse how the conditional score changes along the path from the unconditional embedding to the prompt embedding, and derive a detector from it. This repository contains the code of the detector. It measures the **condition Jacobian** at the prompt embedding at the first denoising step.

## Summary

**The score difference is a line integral over text embedding space.** A widely used detection signal is the difference between the conditional and unconditional scores. Along the linear interpolation `c_λ = (1 − λ) c_∅ + λ c` this difference is the integral of the derivative `∂_λ s_θ(x_t, t, c_λ)`. For memorized prompts the size of this derivative stays within the non-memorized range over most of the path and rises sharply in a narrow interval near the prompt embedding.

![Score variation along the interpolation at t = T](assets/figures/fig1_score_variation.png)

*Figure 1 of the paper. Left: first-order variation of the score along λ on a log scale. Right: normalized second-order variation. Both are measured by finite differences over 100 memorized and 100 non-memorized prompts. Lines show the mean over prompts and shaded regions the variance.*

**The generated image switches to the training image across the same interval.** Below the transition, memorized and non-memorized prompts both give images that follow the prompt. At the transition the rate of change `r_λ` peaks, the perceptual distance between neighbouring images spikes, and the image switches to the memorized training image. The transition sits farther from the prompt embedding for local memorization than for global memorization.

![Rate of change, LPIPS and CLIP score along the interpolation, with generated images](assets/figures/fig2_transition.png)

*Figure 2 of the paper. Left column: `r_λ`, LPIPS between neighbouring images and prompt-image CLIP score along λ for a non-memorized prompt (a), a globally memorized prompt (c) and a locally memorized prompt (e). Right column: images generated at λ = 0.6, 0.8 and 1.0 for the same prompts.*

**The detector measures the condition Jacobian at the prompt embedding.** By the chain rule `∂_λ s_θ = J_c (c − c_∅)`, where `J_c = ∂s_θ / ∂c`. We use its Frobenius norm at the first denoising step as the detection feature, and add an input-noise term as a complementary feature:

```
n_c = || J_c(x_T, T, c) ||_F          n_x = || J_x(x_T, T, c) + I ||_F
```

Both squared norms are estimated with Hutchinson probes from one shared backward pass, so the full Jacobians are never formed. The joint detector classifies the pair `(n_x, n_c)` with a linear rule.

## Results

Table 2 of the paper. Detection on SD v1.4 (500 memorized and 500 non-memorized prompts) and SD v2.0 (219 memorized and 500 non-memorized prompts) with 100 initial noises. For n = 1 each noise gives one detection score. For n = 4 the scores of four noises are averaged. Values are mean ± standard deviation over the resulting scores. TPR is the true positive rate at 1% false positive rate. Best results are in bold.

<table>
  <thead>
    <tr><th rowspan="2" align="left">Method</th><th colspan="2">SD v1.4</th><th colspan="2">SD v2.0</th></tr>
    <tr><th>AUC&nbsp;↑</th><th>TPR@1%FPR&nbsp;↑</th><th>AUC&nbsp;↑</th><th>TPR@1%FPR&nbsp;↑</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="5" align="center"><em>n = 1</em></td></tr>
    <tr><td>Ren&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.899&nbsp;±&nbsp;0.018</td><td align="center">0.263&nbsp;±&nbsp;0.056</td><td align="center">0.869&nbsp;±&nbsp;0.011</td><td align="center">0.000&nbsp;±&nbsp;0.001</td></tr>
    <tr><td>Wen&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.947&nbsp;±&nbsp;0.032</td><td align="center">0.746&nbsp;±&nbsp;0.133</td><td align="center">0.941&nbsp;±&nbsp;0.034</td><td align="center">0.576&nbsp;±&nbsp;0.270</td></tr>
    <tr><td>Hintersdorf&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.782&nbsp;±&nbsp;0.013</td><td align="center">0.363&nbsp;±&nbsp;0.025</td><td align="center">0.915&nbsp;±&nbsp;0.011</td><td align="center">0.488&nbsp;±&nbsp;0.069</td></tr>
    <tr><td>Jeon&nbsp;et&nbsp;al.&nbsp;(2025)</td><td align="center">0.966&nbsp;±&nbsp;0.032</td><td align="center">0.824&nbsp;±&nbsp;0.111</td><td align="center">0.923&nbsp;±&nbsp;0.078</td><td align="center">0.552&nbsp;±&nbsp;0.273</td></tr>
    <tr><td>Asthana&nbsp;&amp;&nbsp;Belagiannis&nbsp;(2026)</td><td align="center">0.947&nbsp;±&nbsp;0.032</td><td align="center">0.748&nbsp;±&nbsp;0.134</td><td align="center">0.946&nbsp;±&nbsp;0.033</td><td align="center">0.600&nbsp;±&nbsp;0.271</td></tr>
    <tr><td>Ours&nbsp;(J<sub>c</sub>&nbsp;only)</td><td align="center">0.994&nbsp;±&nbsp;0.003</td><td align="center">0.959&nbsp;±&nbsp;0.028</td><td align="center">0.989&nbsp;±&nbsp;0.006</td><td align="center">0.874&nbsp;±&nbsp;0.137</td></tr>
    <tr><td>Ours&nbsp;(joint)</td><td align="center"><b>0.998&nbsp;±&nbsp;0.001</b></td><td align="center"><b>0.980&nbsp;±&nbsp;0.012</b></td><td align="center"><b>0.997&nbsp;±&nbsp;0.003</b></td><td align="center"><b>0.971&nbsp;±&nbsp;0.028</b></td></tr>
    <tr><td colspan="5" align="center"><em>n = 4</em></td></tr>
    <tr><td>Ren&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.903&nbsp;±&nbsp;0.007</td><td align="center">0.248&nbsp;±&nbsp;0.030</td><td align="center">0.870&nbsp;±&nbsp;0.006</td><td align="center">0.000&nbsp;±&nbsp;0.000</td></tr>
    <tr><td>Wen&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.986&nbsp;±&nbsp;0.006</td><td align="center">0.889&nbsp;±&nbsp;0.055</td><td align="center">0.976&nbsp;±&nbsp;0.008</td><td align="center">0.828&nbsp;±&nbsp;0.070</td></tr>
    <tr><td>Hintersdorf&nbsp;et&nbsp;al.&nbsp;(2024)</td><td align="center">0.934&nbsp;±&nbsp;0.004</td><td align="center">0.523&nbsp;±&nbsp;0.012</td><td align="center">0.985&nbsp;±&nbsp;0.001</td><td align="center">0.873&nbsp;±&nbsp;0.007</td></tr>
    <tr><td>Jeon&nbsp;et&nbsp;al.&nbsp;(2025)</td><td align="center">0.994&nbsp;±&nbsp;0.005</td><td align="center">0.965&nbsp;±&nbsp;0.019</td><td align="center">0.975&nbsp;±&nbsp;0.013</td><td align="center">0.812&nbsp;±&nbsp;0.044</td></tr>
    <tr><td>Asthana&nbsp;&amp;&nbsp;Belagiannis&nbsp;(2026)</td><td align="center">0.985&nbsp;±&nbsp;0.008</td><td align="center">0.896&nbsp;±&nbsp;0.039</td><td align="center">0.977&nbsp;±&nbsp;0.006</td><td align="center">0.848&nbsp;±&nbsp;0.055</td></tr>
    <tr><td>Ours&nbsp;(J<sub>c</sub>&nbsp;only)</td><td align="center">0.999&nbsp;±&nbsp;0.001</td><td align="center">0.992&nbsp;±&nbsp;0.005</td><td align="center">0.996&nbsp;±&nbsp;0.002</td><td align="center">0.976&nbsp;±&nbsp;0.008</td></tr>
    <tr><td>Ours&nbsp;(joint)</td><td align="center"><b>1.000&nbsp;±&nbsp;0.000</b></td><td align="center"><b>0.995&nbsp;±&nbsp;0.002</b></td><td align="center"><b>1.000&nbsp;±&nbsp;0.000</b></td><td align="center"><b>0.995&nbsp;±&nbsp;0.004</b></td></tr>
  </tbody>
</table>

The detector also stays accurate at reduced latent resolutions, which lowers time and memory. On SD v2.0, reducing the latent side from 96 to 16 lowers detection time from 1.346 s to 0.268 s per prompt and peak memory from 3.393 GiB to 1.734 GiB per batch of four, with a TPR at 1% FPR of 0.969 (Table 3 and Appendix J of the paper).

## Repository layout

| Folder | Contents |
|---|---|
| [`detection/`](detection/) | The detector (J_c only and joint) for SD v1.4 and SD v2.0, with prompt sets, deterministic noise and probes, launchers, evaluation and tests. This is the code submitted with the paper. |
| [`assets/`](assets/) | Figures used in this README. |
| [`docs/`](docs/) | Source of the project page. |

This repository contains the code of the method. The baselines in the table above are not implemented here.

## Quick start

```bash
cd detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# quick check on a few prompts
python run.py --model sd14 --num-noises 4 --variant both --limit-per-class 8

# the Table 2 setting: 100 initial noises, n = 1 and n = 4
bash run_experiment.sh sd14 100 both
bash run_experiment.sh sd2 100 both
```

Each run writes `scores.jsonl`, `metadata.json`, `metrics.json` and `metrics.csv` to a new folder under `results/`. See [`detection/README.md`](detection/README.md) for all settings, seeds and the evaluation protocol. Install a PyTorch build that matches your CUDA version first. The default precision is bfloat16.

## Responsible use

The memorized prompt lists in this repository are captions that make the listed models reproduce training images. They are provided for auditing and research on memorization. This repository does not contain training images. Figure 2 shows two generated reproductions as they appear in the paper. Please take care when sharing reproduced images.

## Citation

```bibtex
@inproceedings{shin2027memorization,
  title   = {Memorization Detection in Diffusion Models via Text Embedding Interpolation},
  author  = {Shin, Changsu and Park, Jinseong and Lee, Sungyoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2027},
  url     = {https://openreview.net/forum?id=kz4LsXfdX1}
}
```

## License and third-party material

No separate license has been attached to the authors' own code yet. The models and prompt sets used here have their own terms, which are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
