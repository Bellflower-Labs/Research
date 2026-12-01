# Wide dense baseline

This is an inference-only release of the update-16,512 model from the matched Wide SoE experiment.
This is the matched dense baseline and contains no expert filters.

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

`bundle.model` is the portable dense reference. `bundle.decoder()` provides the same cached dense execution path used by the paired speed tests.

## Results

Mean held-out NLL: 3.430889. Perplexity: 30.904.
Normalized QA accuracy: {"ARC-Challenge": 0.23293515358361774, "ARC-Easy": 0.40025252525252525, "OpenBookQA": 0.26}.
Decode speed is the dense reference for the matched SoE releases.

The speed measurements cover batch-one autoregressive decode. Multi-token expert prefill uses dense masked projections. The current Triton provider is specialized for this architecture. Other serving systems should treat the masks and router semantics as the portable model contract and derive their own physical layout.

## Training data and license

The model was trained on the pinned FineWeb-Edu replay documented by the project. FineWeb-Edu is released under ODC-By 1.0 and is also subject to Common Crawl's Terms of Use. The included nanochat-derived code is MIT licensed. See `LICENSE` and `NOTICE`.
