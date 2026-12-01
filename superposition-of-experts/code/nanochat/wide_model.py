import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F


WIDTH = 512
HIDDEN = 8192
LAYERS = 12
HEADS = 8
HEAD_DIM = 64
VOCAB_SIZE = 32768
CONTEXT = 2048
EXPERTS = 16
EXPERT_WIDTH = 2048


@dataclass(frozen=True)
class WideModelConfig:
    variant: str
    expert: bool
    expert_width: int | None
    density: float
    static_masks: bool
    backbone_seed: int = 171
    overlay_seed: int = 172


ARM_CONFIGS = {
    "dense": WideModelConfig("dense", False, None, 1.0, False),
    "looped": WideModelConfig("looped", False, None, 1.0, False),
    "looped-mlp12288": WideModelConfig("looped-mlp12288", False, None, 1.0, False),
    "looped-h16-mlp16384": WideModelConfig("looped-h16-mlp16384", False, None, 1.0, False),
    "looped-static25": WideModelConfig("looped-static25", True, EXPERT_WIDTH, 0.25, True),
    "soe": WideModelConfig("soe", True, 2048, 0.25, False),
    "soe15": WideModelConfig("soe15", True, 1229, 0.15, False),
    "soe35": WideModelConfig("soe35", True, 2867, 0.35, False),
    "static25": WideModelConfig("static25", True, 2048, 0.25, True),
}


def wide_model_config(variant: str) -> WideModelConfig:
    try:
        return ARM_CONFIGS[variant]
    except KeyError as error:
        raise ValueError(f"Unknown wide-model variant {variant!r}") from error


class WideLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class AffineRMSNorm(nn.RMSNorm):
    def forward(self, x):
        weight = None if self.weight is None else self.weight.to(dtype=x.dtype)
        return F.rms_norm(x, self.normalized_shape, weight, self.eps)


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class WideBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = WideLinear(WIDTH, 3 * WIDTH, bias=False)
        self.o = WideLinear(WIDTH, WIDTH, bias=False)
        self.up = WideLinear(WIDTH, HIDDEN, bias=False)
        self.down = WideLinear(HIDDEN, WIDTH, bias=False)
        self.an = AffineRMSNorm(WIDTH, eps=1e-5)
        self.fn = AffineRMSNorm(WIDTH, eps=1e-5)
        self.last_pairs = None
        self._mask_cache = None

    def enable_experts(self, expert_width=EXPERT_WIDTH, static_masks=False):
        self.expert_width = expert_width
        self.static_masks = static_masks
        self.router = nn.Linear(WIDTH, EXPERTS, bias=False)
        self.scores = nn.Parameter(torch.empty(EXPERTS, HIDDEN), requires_grad=not static_masks)
        nn.init.normal_(self.scores, std=0.1)
        self.register_buffer(
            "pairs",
            torch.combinations(torch.arange(EXPERTS), r=2),
            persistent=False,
        )

    @property
    def heads(self):
        return self.qkv.out_features // (3 * HEAD_DIM)

    @property
    def expert(self):
        return hasattr(self, "router")

    def _hard_masks_and_cutoff(self):
        version = self.scores._version
        device = self.scores.device
        if self._mask_cache is not None:
            cached_version, cached_device, masks, cutoff = self._mask_cache
            if cached_version == version and cached_device == device:
                return masks, cutoff
        order = torch.argsort(self.scores.detach(), dim=-1, descending=True, stable=True)
        selected = order[:, :self.expert_width]
        masks = torch.zeros_like(self.scores, dtype=torch.bool)
        masks.scatter_(1, selected, True)
        cutoff = self.scores.detach().gather(1, selected[:, -1:])
        self._mask_cache = (version, device, masks, cutoff)
        return masks, cutoff

    def hard_masks(self):
        return self._hard_masks_and_cutoff()[0]

    def invalidate_mask_cache(self):
        self._mask_cache = None

    def _router_logits(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.router.weight.float())

    @staticmethod
    def _top_two(logits):
        remaining = logits.detach().clone()
        first = remaining.argmax(dim=-1)
        remaining.scatter_(-1, first.unsqueeze(-1), -torch.inf)
        second = remaining.argmax(dim=-1)
        return torch.stack((first, second), dim=-1).sort(dim=-1).values

    def _mlp(self, x, forced_pairs):
        z = self.fn(x)
        activations = F.relu(self.up(z))
        if not self.expert:
            return self.down(activations)

        masks, cutoff = self._hard_masks_and_cutoff()
        if forced_pairs is None:
            logits = self._router_logits(z)
            selected_pairs = self._top_two(logits)
        else:
            selected_pairs = forced_pairs.to(device=x.device, dtype=torch.long).sort(dim=-1).values
            logits = None
        self.last_pairs = selected_pairs.detach()
        hard_union = masks[selected_pairs[..., 0]] | masks[selected_pairs[..., 1]]

        if not self.training:
            return self.down(activations * hard_union.to(dtype=activations.dtype))

        relaxed = torch.sigmoid(self.scores - cutoff)
        straight_masks = masks.to(dtype=relaxed.dtype) + (relaxed - relaxed.detach())
        left = straight_masks[self.pairs[:, 0]]
        right = straight_masks[self.pairs[:, 1]]
        unions = left + right - left * right
        pair_logits = logits[..., self.pairs[:, 0]] + logits[..., self.pairs[:, 1]]
        probabilities = pair_logits.softmax(dim=-1)
        soft_union = probabilities.to(torch.bfloat16) @ unions.to(torch.bfloat16)
        soft_union = soft_union.to(dtype=activations.dtype)
        gate = hard_union.to(dtype=activations.dtype) + (soft_union - soft_union.detach())
        return self.down(activations * gate)

    def forward(self, x, cos, sin, forced_pairs=None):
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.an(x)).view(batch, length, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        cos = cos[:length].view(1, 1, length, HEAD_DIM // 2).to(dtype=q.dtype)
        sin = sin[:length].view(1, 1, length, HEAD_DIM // 2).to(dtype=q.dtype)
        attention = F.scaled_dot_product_attention(
            rotary(q, cos, sin),
            rotary(k, cos, sin),
            v,
            is_causal=True,
        )
        x = x + self.o(attention.transpose(1, 2).flatten(2))
        return x + self._mlp(x, forced_pairs)


class WideModel(nn.Module):
    def __init__(self, expert: bool | str):
        super().__init__()
        config = wide_model_config(expert if isinstance(expert, str) else "soe" if expert else "dense")
        self.variant = config.variant
        self.expert = config.expert
        self.expert_width = config.expert_width
        self.density = config.density
        self.static_masks = config.static_masks
        self.config = config
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.backbone_seed)
            self.emb = nn.Embedding(VOCAB_SIZE, WIDTH)
            block_count = 1 if config.variant.startswith("looped") else LAYERS
            self.blocks = nn.ModuleList(WideBlock() for _ in range(block_count))
            self.norm = AffineRMSNorm(WIDTH, eps=1e-5)
            nn.init.normal_(self.emb.weight, std=0.02)
            residual_std = 0.02 / math.sqrt(2 * LAYERS)
            for block in self.blocks:
                nn.init.normal_(block.o.weight, std=residual_std)
                nn.init.normal_(block.down.weight, std=residual_std)
            mlp_width = {"looped-mlp12288": 12_288, "looped-h16-mlp16384": 16_384}.get(config.variant)
            if mlp_width is not None:
                block = self.blocks[0]
                up = WideLinear(WIDTH, mlp_width, bias=False)
                down = WideLinear(mlp_width, WIDTH, bias=False)
                nn.init.normal_(down.weight, std=residual_std)
                # Preserve the original initialization for the channels shared by both arms.
                with torch.no_grad():
                    up.weight[:HIDDEN].copy_(block.up.weight)
                    down.weight[:, :HIDDEN].copy_(block.down.weight)
                block.up, block.down = up, down
            if config.variant == "looped-h16-mlp16384":
                block = self.blocks[0]
                attention_width = 16 * HEAD_DIM
                qkv = WideLinear(WIDTH, 3 * attention_width, bias=False)
                output = WideLinear(attention_width, WIDTH, bias=False)
                nn.init.normal_(output.weight, std=residual_std)
                with torch.no_grad():
                    qkv.weight.view(3, attention_width, WIDTH)[:, :WIDTH].copy_(
                        block.qkv.weight.view(3, WIDTH, WIDTH)
                    )
                    output.weight[:, :WIDTH].copy_(block.o.weight)
                block.qkv, block.o = qkv, output
            if self.expert:
                torch.random.default_generator.manual_seed(config.overlay_seed)
                for block in self.blocks:
                    block.enable_experts(config.expert_width, config.static_masks)

        angles = torch.outer(
            torch.arange(CONTEXT, dtype=torch.float32),
            10000 ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM),
        )
        self.register_buffer("c", angles.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("s", angles.sin().to(torch.bfloat16), persistent=False)
        self.last_pairs = None
        if torch.cuda.is_available():
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                torch.backends.cuda.matmul.fp32_precision = "ieee"
            else:
                torch.backends.cuda.matmul.allow_tf32 = False

    def blocks_at_depth(self):
        return tuple(self.blocks) * (LAYERS // len(self.blocks))

    @staticmethod
    def _layer_overrides(forced_pairs):
        if forced_pairs is None:
            return [None] * LAYERS
        if isinstance(forced_pairs, torch.Tensor):
            if forced_pairs.ndim != 4 or forced_pairs.shape[0] != LAYERS or forced_pairs.shape[-1] != 2:
                raise ValueError("forced_pairs must have shape [12, batch, time, 2]")
            return forced_pairs.unbind(0)
        if not isinstance(forced_pairs, Sequence) or len(forced_pairs) != LAYERS:
            raise ValueError("forced_pairs must provide one tensor per layer")
        return forced_pairs

    def _hidden(self, ids, forced_pairs):
        if ids.ndim != 2 or ids.shape[1] > CONTEXT:
            raise ValueError("ids must have shape [batch, time] with time at most 2048")
        if forced_pairs is not None and (not self.expert or self.training):
            raise ValueError("forced_pairs is available only for an eval-mode expert model")
        overrides = self._layer_overrides(forced_pairs)
        x = self.emb(ids).to(torch.bfloat16)
        pairs = []
        for block, override in zip(self.blocks_at_depth(), overrides):
            x = block(x, self.c, self.s, override)
            if self.expert:
                pairs.append(block.last_pairs)
        self.last_pairs = torch.stack(pairs) if pairs else None
        return self.norm(x)

    def hidden(self, ids, *, forced_pairs=None):
        return self._hidden(ids, forced_pairs)

    def logits_from_hidden(self, hidden):
        return F.linear(hidden, self.emb.weight.to(dtype=hidden.dtype))

    def invalidate_mask_caches(self):
        if self.expert:
            for block in self.blocks:
                block.invalidate_mask_cache()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.invalidate_mask_caches()
        return result

    def forward(self, ids, *, forced_pairs=None):
        hidden = self._hidden(ids, forced_pairs)
        return self.logits_from_hidden(hidden)

    def checkpoint_config(self):
        return asdict(self.config)


def make_wide_model(variant: str) -> WideModel:
    return WideModel(variant)
