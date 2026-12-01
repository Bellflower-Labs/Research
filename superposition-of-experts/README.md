# Superposition of Experts: Training Overlapping Neuron Masks for Faster Decode

**Breeana Bellflower** · December 2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24729989.svg)](https://doi.org/10.5281/zenodo.24729989)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/superposition_of_experts.pdf)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-BellflowerLabs%2Fsuperposition--of--experts-ffcc00.svg)](https://huggingface.co/BellflowerLabs/superposition-of-experts)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

---

## Abstract

Conventional Mixture-of-Experts (MoE) models route each token to specialized feed-forward blocks (MLPs), but giving every expert a separate MLP multiplies memory and duplicates shared skills across experts. We test saving space and better organizing a network by coercing a **Superposition of Experts (SoE)** inside **one** shared MLP: 16 overlapping binary neuron masks per layer, with a small FP32 router activating the Boolean union of two masks per token—speeding up generation along the way by skipping unselected neurons.

Across a 130M-parameter dense baseline and four matched SoE models trained from scratch on 1.082B tokens of FineWeb-Edu, every SoE model stays within **1.3%** of dense held-out error and clears pre-set science QA guardrails using only **+0.076%** extra weights (98,304 FP32 router parameters) and **192 KiB** of bit-packed masks—with zero load-balancing or sparsity losses. Overlapping masks sort neurons across unused, specialist, and heavily reused hub tiers (2.67× more ≥10-expert hubs in Learned 25% vs. Static 25%, hubs up to 15/16 experts, and up to 7.99% unused MLP weights safe to delete losslessly). A frozen-mask control (**Static 25%**) slightly beats learned masks on NLL and pooled QA, while a route-shuffling check (+21%–68% NLL) confirms routing carries real information. A custom Triton GPU decoder turns **42%–72%** skipped MLP neurons into **23.5%–36.7%** lower single-user decode latency (**1.31×–1.58×** throughput at 512 tokens).

![Superposition of Experts layer architecture](paper/figures/fig1_architecture.png)

## Headline Results

All five models share identical initial weights (`seed 171`), data stream (1,082,130,432 tokens, 16,512 updates), and optimization hyperparameters. Quality is evaluated on **49,354,172** held-out FineWeb-Edu tokens and all **4,048** official test items across ARC-Challenge (1,172), ARC-Easy (2,376), and OpenBookQA (500). Decode speed is measured on an RTX 3080 Laptop GPU (batch size 1, 512-token prompt, alternating `dense, sparse, sparse, dense` in one process):

| Model | Neurons / expert | Active MLP union | Held-out NLL (vs. dense) | Perplexity | ARC-C (/1,172) | ARC-E (/2,376) | OBQA (/500) | 512-tok decode (dense → SoE) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 8,192 | 100% | 3.4309 | 30.90 | 273 (23.29%) | 951 (40.03%) | 130 (26.00%) | — | 1.00× |
| Learned 15% | 1,229 | 27.6% | 3.4754 (+1.30%) | 32.31 | 273 (23.29%) | 923 (38.85%) | 139 (27.80%) | 0.9999 → 0.6334 ms (−36.7%) | 1.58× |
| Learned 25% | 2,048 | 43.6% | 3.4535 (+0.66%) | 31.61 | 268 (22.87%) | 951 (40.03%) | 136 (27.20%) | 1.0034 → 0.6806 ms (−32.2%) | 1.47× |
| Static 25% | 2,048 | 43.8% | 3.4505 (+0.57%) | 31.52 | 274 (23.38%) | 950 (39.98%) | 141 (28.20%) | 1.0842 → 0.7392 ms (−31.8%) | 1.47× |
| Learned 35% | 2,867 | 57.6% | 3.4446 (+0.40%) | 31.33 | 273 (23.29%) | 920 (38.72%) | 140 (28.00%) | 1.0092 → 0.7723 ms (−23.5%) | 1.31× |

![Quality versus decode speed frontier at 512 tokens](paper/figures/fig2_quality_speed_frontier.png)

## Repository Contents

- [`paper/`](paper/): Publication-ready paper ([`superposition_of_experts.pdf`](paper/superposition_of_experts.pdf), [`superposition_of_experts.md`](paper/superposition_of_experts.md), [`superposition_of_experts.tex`](paper/superposition_of_experts.tex), [`references.bib`](paper/references.bib)), high-resolution figures (`figures/`), and figure generation script (`scripts/generate_figures.py`).
- [`code/`](code/): Clean `nanochat`-derived SoE training, evaluation, export, and Triton sparse decode implementation (`nanochat/`, `scripts/`, `pyproject.toml`, `uv.lock`).
- [`results/`](results/): Machine-readable JSON/CSV evaluation receipts backing every table and figure in the paper, including paired speed benchmarks, neuron-membership distributions, model cards, and the exploratory `K2-Horizon-3.7B` frozen-retrofit report (`k2-retrofit/experiment-results.md`).
- **Pretrained weights (Hugging Face):** All five `bellflower-soe-v1` Safetensors packages (`dense/`, `learned15/`, `learned25/`, `learned35/`, `static25/`) are hosted at [**`BellflowerLabs/superposition-of-experts`**](https://huggingface.co/BellflowerLabs/superposition-of-experts) under the MIT License.

## Quickstart

### 1. Run inference on a released checkpoint

```bash
hf download BellflowerLabs/superposition-of-experts --include "learned25/*" --local-dir ./soe-models
cd soe-models/learned25
```

```python
import torch
from nanochat.soe_release import load_release

bundle = load_release(".", device="cuda")
tokens = bundle.tokenizer.encode("The meaning of life is", prepend_bos=True)

with torch.inference_mode():
    logits = bundle.model(torch.tensor([tokens], device="cuda"))

decoder = bundle.decoder(sparse=True)  # Triton batch-one sparse decode
```

### 2. Set up the training & evaluation environment

```bash
cd superposition-of-experts/code
uv sync --locked --extra gpu --python 3.10
```

See Appendix A.3 of [`paper/superposition_of_experts.md`](paper/superposition_of_experts.md) for the full training, evaluation, and paired-speed benchmark commands.

## Citation

```bibtex
@misc{bellflower2026soe,
  author    = {Breeana Bellflower},
  title     = {Superposition of Experts: Training Overlapping Neuron Masks for Faster Decode},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24729989},
  url       = {https://doi.org/10.5281/zenodo.24729989},
  note      = {Code: \url{https://github.com/Bellflower-Labs/Research/tree/main/superposition-of-experts}; Model checkpoints: \url{https://huggingface.co/BellflowerLabs/superposition-of-experts}}
}
```

## License & Data Attribution

- **Paper, original SoE code, and reference model weights:** [MIT License](../LICENSE) (Copyright © 2026 Breeana Bellflower / Bellflower Labs).
- **Upstream `nanochat` code:** MIT License (Copyright © 2025 Andrej Karpathy; [`code/LICENSE`](code/LICENSE)).
- **Training data:** FineWeb-Edu (ODC-By 1.0, subject to Common Crawl's Terms of Use).
