# Wide SoE learned 15%

This is an inference-only release of the update-16,512 model from the matched Wide SoE experiment.
Each layer has 16 frozen expert filters with 1229 of 8192 channels per filter. The FP32 router selects two filters per token and activates their Boolean union.

## Contents

- `model.safetensors`: BF16 backbone weights, FP32 routers, and portable bit-packed filters.
- `config.json`: architecture, filter semantics, and final evaluation summary.
- `tokenizer.tiktoken` and `tokenizer_config.json`: safe tokenizer representation without pickle.
- `nanochat/`: reference model and the measured Triton batch-one decode provider.

Training optimizer state and trainable mask scores are deliberately excluded.

## Load

```python
import torch

from nanochat.soe_release import load_release

bundle = load_release(".", device="cuda")
tokens = bundle.tokenizer.encode("The meaning of life is", prepend_bos=True)
with torch.inference_mode():
    logits = bundle.model(torch.tensor([tokens], device="cuda"))
```

`bundle.model` is the portable dense reference. `bundle.decoder(sparse=True)` activates the selective provider on supported Triton devices.

## Results

Mean held-out NLL: 3.475428. Perplexity: 32.312.
Normalized QA accuracy: {"ARC-Challenge": 0.23293515358361774, "ARC-Easy": 0.38846801346801346, "OpenBookQA": 0.278}.
Measured sparse-over-dense decode ratios were 128: 0.621x, 512: 0.633x, 1024: 0.648x on NVIDIA GeForce RTX 3080 Laptop GPU.

The speed measurements cover batch-one autoregressive decode. Multi-token expert prefill uses dense masked projections. The current Triton provider is specialized for this architecture. Other serving systems should treat the masks and router semantics as the portable model contract and derive their own physical layout.

## Training data and license

The model was trained on the pinned FineWeb-Edu replay documented by the project. FineWeb-Edu is released under ODC-By 1.0 and is also subject to Common Crawl's Terms of Use. The included nanochat-derived code is MIT licensed. See `LICENSE` and `NOTICE`.
