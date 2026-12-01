# Superposition of Experts: Training Overlapping Neuron Masks for Faster Decode

**Breeana Bellflower**  
November 2026

---

## Abstract

Conventional Mixture-of-Experts (MoE) models route each word piece (token) to specialized feed-forward blocks (multi-layer perceptrons, or MLPs), but giving every expert a separate MLP multiplies memory and duplicates shared skills across experts. We test saving space and better organizing a network by coercing a **Superposition of Experts (SoE)** inside **one** shared MLP: 16 overlapping binary neuron lists (masks), with a small router activating two masks per token—speeding up generation along the way by skipping unselected neurons. Across a 130M-parameter dense baseline and four matched SoE models trained from scratch on 1.08B tokens, every SoE model stays within 1.3% of dense error and passes pre-set science question-answering (QA) guardrails using only 0.076% extra weights and 192 KiB of masks. Overlapping masks sort neurons across unused, lightly shared, and heavily reused tiers—with learned masks modestly widening the tails beyond random assignment (yielding 2.67× more $\ge 10$-expert hubs in Learned 25% vs. Static 25%, hubs up to 15/16 experts, and up to 7.99% unused MLP weights safe to delete). Out of curiosity, we also trained a frozen-mask control (Static 25%); even though fixed masks may still duplicate some neuron roles across subsets, Static 25% slightly beat learned masks on error and pooled QA, while a route-shuffling check (+21%–68% error) confirmed routing works. A custom GPU decoder turns 42%–72% skipped MLP neurons into 23.5%–36.7% lower single-user decode latency (1.31×–1.58× throughput).

---

## 1. Introduction

Mixture-of-Experts (MoE) language models do something compelling: instead of running one monolithic feed-forward block—a multi-layer perceptron (MLP)—on every word piece (token) in a Transformer (Vaswani et al., 2017), they route different tokens to specialized expert MLPs (Shazeer et al., 2017; Fedus et al., 2022). Yet giving every expert its own separate MLP carries two linked costs. It multiplies the VRAM (the GPU's onboard memory) required to hold the model—a barrier on single GPUs, laptops, and edge hardware—and it almost certainly forces separate experts to duplicate the same basic language skills, syntax, and recurring patterns across many copies.

Our starting hypothesis is that we can **save space and better organize a neural network** by coercing a superposition of experts inside a **single** shared MLP—letting experts overlap on shared neurons while specializing on others. Along the way, this organization delivers a major practical payoff: during single-user text generation, the GPU spends most of each token step copying MLP weights (77.4% of our model's parameters) out of VRAM. With the rectified linear unit (ReLU) activation—which sets negative values to zero—standard matrix multiplication still loads every weight; skipping neurons outside a token's chosen experts directly speeds up generation.

> **Superposition of Experts (SoE).** Each layer stores **one** shared MLP. Each of 16 experts is a persistent binary list (mask) of that MLP's neurons. Any physical neuron—and its incoming and outgoing weights—can belong to zero, one, or many experts. For each token, a tiny router picks two experts, and the layer runs only the neurons on either list: a simple on/off (Boolean) union where a neuron on both lists runs once, with no extra weighting.

"Superposition" here means overlapping expert membership on one shared weight matrix, distinct from mechanistic interpretability's *feature superposition*, where a network packs more concepts than dimensions into shared, multi-meaning (polysemantic) neuron activations (Elhage et al., 2022; Chaudhari et al., 2025). The two ideas bridge in Section 5, where learned masks sort neurons into hub, specialist, and unused tiers for interpretability tools to study.

Our training setup grew out of an exploratory negative result. Out of curiosity, we first tried bolting overlapping masks and routers onto an already-trained, frozen 5.06B-parameter model (`K2-Horizon-3.7B`; Institute of Foundation Models (IFM), MBZUAI, 2026) without changing its weights (Appendix A.2). Decoding got 16.8% faster, but small per-layer errors snowballed across 36 frozen layers: whole-response negative log-likelihood (NLL, our measure of next-token prediction error; lower is better) jumped 46.9%, and science question-answering (QA) accuracy collapsed (ARC-Easy 68.9% to 29.7%, ARC-Challenge 43.5% to 23.9%, OpenBookQA 34.0% to 24.6%). That failure showed the network's weights must be trained and organized *with* overlapping experts from initialization, using hard masks from step one.

This approach builds on prior work exploring overlapping shared-weight subnetworks and learned per-expert masks—most closely **Mixture-of-Masks** (Liu et al., 2025b) and **COMET** (Shaier et al., 2025). Section 8 compares SoE in detail with these methods and the broader sparse-inference literature.

**Contributions.** Across a dense control and four matched 130M-parameter SoE models trained on 1.082B tokens:
1. **Quality preserved in one shared MLP with zero extra losses:** staying within +0.40%–+1.30% of dense NLL and passing all pre-set guardrails with only +0.076% extra weights and 192 KiB of masks—no load-balancing or sparsity losses.
2. **Neuron sharing tiers and lossless pruning:** overlapping masks span unused, specialist, and heavily reused hub tiers—with learned masks modestly widening the tails beyond random assignment (2.67× more $\ge 10$-expert hubs in Learned 25% vs. Static 25%, hubs up to 15/16 experts, and up to 7.99% unused MLP weights / 15.34 MiB in 16-bit BF16 weights safe to delete losslessly).
3. **Strong static-mask control (and routing check):** out of curiosity, we also trained a frozen-mask arm (Static 25%); even though fixed masks may still duplicate some responsibilities across subsets like conventional MoE, Static 25% slightly beat learned masks on NLL and pooled QA (and route shuffling, +21.1%–+67.9% NLL, verified routing carries real information).
4. **Substantial decode speedups along the way:** skipping 42%–72% of MLP neurons with a custom GPU decoder cuts single-user (batch-one) decode latency by 22.1%–37.9% across 128–1,024 tokens (23.5%–36.7%, or 1.31×–1.58× throughput, at 512 tokens).
5. **Open releases and a practical playbook** for replicating and pruning SoE.

---

## 2. How Superposition of Experts Works

### 2.1 Dense baseline

Our baseline is a 12-layer decoder-only Transformer with token vector width $D = 512$, 8 attention heads (width 64), rotary position embeddings (**RoPE**, base 10,000; Su et al., 2024), zero biases, and zero dropout. Before each MLP, root-mean-square normalization (**RMSNorm**; Zhang & Sennrich, 2019; $\varepsilon = 10^{-5}$) rescales the token vector $x$, and the dense MLP computes

$$z = \mathrm{RMSNorm}(x), \qquad a = \mathrm{ReLU}(W_{\mathrm{up}}\, z), \qquad \mathrm{MLP}(z) = W_{\mathrm{down}}\, a,$$

where $W_{\mathrm{up}}$ ($8{,}192 \times 512$) expands $z$ into $H = 8{,}192$ hidden neurons, ReLU zeroes negative entries, and $W_{\mathrm{down}}$ ($512 \times 8{,}192$) maps back to width 512. Each hidden neuron $h$ owns one row of $W_{\mathrm{up}}$ and one column of $W_{\mathrm{down}}$ (1,024 weights).

### 2.2 The SoE layer

![Schematic of one Superposition of Experts layer for Learned 25%.](figures/fig1_architecture.png)
*Figure 1: One SoE layer during single-user decode (Learned 25%, $D = 512$, $H = 8{,}192$). A 32-bit router selects two of 16 experts; their bit-packed masks combine into a simple on/off Boolean union (43.6% of neurons active; overlap runs once with no weighting). Custom GPU kernels load only selected rows of the single shared $W_{\mathrm{up}}$, apply ReLU, and load rows of $W_{\mathrm{down}}^{\top}$ only for selected neurons with nonzero output. Zero expert weights are duplicated.*

An SoE layer keeps the exact same single MLP $(W_{\mathrm{up}}, W_{\mathrm{down}})$ and adds two small arrays per layer (Figure 1): a bias-free router $W_{\mathrm{router}}$ ($16 \times 512$) and a training-only score matrix $S$ ($16 \times 8{,}192$). Most model math runs in **BF16** (16-bit brain floating point), while the router runs in strict **FP32** (standard 32-bit floating point, with reduced-precision TF32 shortcuts off) so top-two choices stay numerically consistent.

- **Binary masks.** Expert $e \in \{0,\dots,15\}$ owns the $k \in \{1{,}229,\; 2{,}048,\; 2{,}867\}$ neurons (15%, 25%, or 35% of 8,192) with the largest scores in row $S_{e,:}$ (ties favor lower indices). Its mask is $M_{e,h} = 1$ for those top $k$ neurons and $0$ otherwise, with detached cutoff $\tau_e = \mathrm{sg}(S_{e,\pi_e(k)})$, where $\pi_e(k)$ is the $k$-th largest index and $\mathrm{sg}(\cdot)$ stops gradients.
- **Top-two routing and on/off union.** The router scores all 16 experts via $r = W_{\mathrm{router}}\, z \in \mathbb{R}^{16}$, picks the two highest distinct experts $(i, j)$, and forms the Boolean union $A = M_i \lor M_j \in \{0,1\}^H$:

$$\mathrm{MLP}_{\mathrm{SoE}}(z) = W_{\mathrm{down}}\!\left[\mathrm{ReLU}(W_{\mathrm{up}}\, z) \odot A\right].$$

Any neuron in both masks runs **once** using its normal learned BF16 weights (the mask is simply an on/off gate)—no router-probability scaling and no duplicated weights.

**Per-expert mask size vs. active union.** The labels 15%, 25%, and 35% give the size of **one** expert's mask, not per-token activity. Because every token runs the union of **two** masks, active width is larger: for independent random masks of size $k$ from $H$ neurons, expected union size is $2k - k^2/H$. Over held-out traffic ($H = 8{,}192$), **Learned 15%** runs **27.6%** of MLP neurons (skipping 72.4%), **Learned 25%** runs **43.6%** (skipping 56.4%), **Static 25%** runs **43.8%** (skipping 56.2%), and **Learned 35%** runs **57.6%** (skipping 42.4%). We therefore say "25% per expert" or "43.6% union," never calling it "25% active."

### 2.3 Straight-through training and the Static 25% control

Picking the top-two experts and each expert's top-$k$ neurons are hard yes/no switches. Because a flat switch has zero slope almost everywhere, standard backpropagation cannot nudge the router or mask scores directly. We solve this with **straight-through estimation** (Bengio et al., 2013): the **forward pass** always runs the exact hard 0/1 union $A$ from step 1—so the model never trains on a soft approximation—while the **backward pass** borrows gradients from a smooth, unit-temperature version of the same three steps:

1. **Smooth per-expert masks.** Around expert $e$'s cutoff score $\tau_e$, we turn each mask score $S_{e,h}$ into a smooth 0-to-1 value using a standard sigmoid curve, $\tilde{m}_{e,h} = \sigma(S_{e,h} - \tau_e)$. We then pass the hard mask forward while keeping the smooth gradient via the stop-gradient trick $\hat{m}_{e,h} = M_{e,h} + (\tilde{m}_{e,h} - \mathrm{sg}(\tilde{m}_{e,h}))$, where $\mathrm{sg}(\cdot)$ blocks gradients on its argument so the subtracted term cancels in the forward pass. Neurons closest to the cutoff get the strongest push to enter or leave an expert.
2. **Smooth pair unions.** For each of the $\binom{16}{2} = 120$ expert pairs $(a,b)$, we combine their masks as $U_{(a,b),h} = \hat{m}_{a,h} + \hat{m}_{b,h} - \hat{m}_{a,h}\hat{m}_{b,h}$—the smooth version of "at least one expert includes neuron $h$." Intuitively, if partner $b$ already includes neuron $h$ ($M_{b,h} = 1$), expert $a$ gets no gradient for $h$ in that pair because adding $h$ to $a$ would not change their union.
3. **Smooth router probabilities and hard forward gate.** We turn the 120 summed pair scores $(r_a + r_b)$ into softmax probabilities $p_{(a,b)}$ and compute their weighted average $\bar{u}_h = \sum_{(a,b)} p_{(a,b)}\, U_{(a,b),h}$ in BF16. Applying the same stop-gradient trick, $g = A + (\bar{u} - \mathrm{sg}(\bar{u}))$, keeps the forward gate bit-for-bit equal to $A$ while passing smooth gradients back to both the router and the mask scores.

Training minimizes next-token prediction loss alone—no load-balancing, capacity, or sparsity loss. During training the MLP still evaluates all 8,192 neurons before multiplying by $g$, so sparsity accelerates decoding, not training.

All five models share identical initial backbone weights (`seed 171`), and all four routed models share identical initial routers and score tables (`seed 172`), making initial masks nested ($15\% \subset 25\% \subset 35\%$). Suspecting frozen masks might force MoE-like duplication, we still trained a curiosity control, **Static 25%**, which freezes $S$ at step 0 while training its router and shared weights identically—testing whether mask learning helps beyond routing and weights.

---

## 3. Experimental Setup

**Architecture and storage.** Table 1 details our custom MLP-heavy backbone ($H = 16D$). For reproducibility, we reuse the tokenizer, data loader, and exact 1.082B-token FineWeb-Edu replay from Karpathy's `nanochat` depth-12 recipe (Karpathy, 2026), where "depth 12" means 12 layers. Export drops training scores and stores each layer's 16 binary masks as packed bits (`uint8`, 16 KiB/layer = 192 KiB total), adding only 98,304 numeric weights (+0.076%) and <0.6 MiB on disk.

**Table 1:** *Model architecture, parameter counts, and release sizes.*

| Property | Value |
|---|---|
| Layers / vector width ($D$) / MLP neurons ($H$) | 12 / 512 / 8,192 ($16\times D$, plain ReLU) |
| Attention / positional encoding | 8 heads (width 64) / RoPE base 10,000 |
| Vocabulary / maximum context | 32,768 (tied input/output) / 2,048 tokens |
| Normalization / biases / dropout | Affine (learned-scale) RMSNorm ($\varepsilon = 10^{-5}$) / none / none |
| Dense parameters (MLP share) | 130,036,224 (MLP: 100,663,296 = 77.4%) |
| Deployed SoE overlay | +98,304 FP32 router weights (+0.076%) + 192 KiB packed masks |
| Training-only mask scores (dropped at export) | +1,572,864 (frozen in Static 25%) |
| Packaged Safetensors file size | 248.03 MiB dense; 248.60 MiB each SoE model |

**Data and training.** Every arm consumes the identical ordered stream of **1,082,130,432** tokens (8.32 per dense parameter) from **FineWeb-Edu**, an educationally filtered web dataset (Penedo et al., 2024; Karpathy, 2025). All runs train for 16,512 updates at 32 sequences $\times$ 2,048 tokens (65,536 tokens/update) using AdamW (Loshchilov & Hutter, 2019; $\beta = (0.9, 0.95)$, weight decay 0.01), gradient clipping 1.0, 330-step linear warmup to $3\times 10^{-4}$, cosine decay to $3\times 10^{-5}$, and BF16 math with FP32 master weights. Dense ran locally on an RTX 3080 Laptop GPU; routed models used cloud A100 GPUs for half or all of training at the same 32-sequence batch, costing $43.51 total in cloud spend (Appendix A.3).

**Evaluation and guardrails.**
- **Prediction error (NLL and perplexity):** NLL averages $-\log p(\text{true next token})$ across **49,354,172** tokens from 47,975 held-out documents; perplexity is $e^{\mathrm{NLL}}$ (the effective number of equally likely next tokens).
- **Question answering (QA):** All **4,048** official test items from **ARC-Challenge (ARC-C)** (1,172), **ARC-Easy (ARC-E)** (2,376) (Clark et al., 2018; Allen Institute for AI, 2018a), and **OpenBookQA (OBQA)** (500) (Mihaylov et al., 2018; Allen Institute for AI, 2018b), scored without task-specific training (zero-shot) by picking the choice with the highest average log-probability per character.
- **Pre-set quality guardrails (noninferiority):** Passing requires a one-sided 95% upper bound on SoE/dense NLL ratio **< 1.05** (within 5% error) *and* a one-sided 95% lower bound **> −5.0 percentage points (pp)** on *every* QA task (10,000 paired bootstrap resamples of the evaluation items).
- **Two backends:** Held-out NLL and primary QA use a direct full-sequence masked reference backend; speed tests and a verification QA pass use the exact sparse GPU decoder.
- **Paired speed benchmark:** One RTX 3080 Laptop GPU, batch size 1, 16 held-out prompts at 128, 512, and 1,024 tokens (128 generated tokens each), alternating (`dense, sparse, sparse, dense`) inside one process so GPU heating cancels in every ratio.

---

## 4. Quality Results

**Table 2:** *Main results: held-out quality (reference backend, 49.35M tokens and 4,048 QA items), actual active MLP share, and single-user decode speed at 512 tokens.*

| Model | Neurons / expert | Active MLP union | Held-out NLL (vs. dense) | Perplexity | ARC-C (/1,172) | ARC-E (/2,376) | OBQA (/500) | 512-tok decode, dense → SoE | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 8,192 | 100% | 3.4309 | 30.90 | 273 | 951 | 130 | — | 1.00× |
| Learned 15% | 1,229 | 27.6% | 3.4754 (+1.30%) | 32.31 | 273 | 923 | 139 | 0.9999 → 0.6334 ms (−36.7%) | 1.58× |
| Learned 25% | 2,048 | 43.6% | 3.4535 (+0.66%) | 31.61 | 268 | 951 | 136 | 1.0034 → 0.6806 ms (−32.2%) | 1.47× |
| Static 25% | 2,048 | 43.8% | 3.4505 (+0.57%) | 31.52 | 274 | 950 | 141 | 1.0842 → 0.7392 ms (−31.8%) | 1.47× |
| Learned 35% | 2,867 | 57.6% | 3.4446 (+0.40%) | 31.33 | 273 | 920 | 140 | 1.0092 → 0.7723 ms (−23.5%) | 1.31× |

*Each sparse arm is timed alternating with Dense in the same process to cancel laptop heating—explaining Static 25%'s 1.0842 ms paired dense baseline—so relative latency cuts and speedups are directly comparable.*

![Quality versus decode speed at a 512-token prompt: (a) language-modeling NLL and (b) ARC-Easy science QA accuracy.](figures/fig2_quality_speed_frontier.png)
*Figure 2: Quality–speed tradeoff at 512 tokens (up and right is better in both panels; throughput multiplier on top axes). **(a)** Held-out prediction error vs. dense (vertical axis inverted so 0.0% dense sits at top): all four SoE models cut latency by 23.5%–36.7% while staying within +0.40%–+1.30% of dense—far inside the +5.0% guardrail—with Static 25% sitting above Learned 25% (−0.09 pp). Callouts list both per-expert mask size and actual top-two union share. **(b)** ARC-Easy science QA accuracy (2,376 items; higher is naturally better) with downward paired one-sided 95% lower-bound whiskers: all four arms clear the dashed −5 pp guardrail (35.03%), and both 25% models match dense accuracy (951 and 950 vs. 951) while decoding ~32% faster.*

Every SoE model stays close to dense (Table 2, Figure 2a). Held-out NLL rises modestly as more neurons are skipped—from +0.40% (Learned 35%) to +1.30% (Learned 15%)—and all four models pass every guardrail easily: the worst 95% upper bound on NLL ratio is 1.0131 (limit 1.05) and the worst per-task QA lower bound is −2.48 points (limit −5.0; Appendix Table A1). These bounds reflect evaluation-sample variation for one trained seed per arm.

Because 130M models score modestly on science QA, we report each benchmark separately. A question-removal check confirms that only **ARC-Easy** shows strong question-dependent accuracy above chance in Dense (+15.43 points above chance, +9.09 above prompts without the question; Appendix A.1), and every SoE arm preserves that signal (+13.96 to +15.64 above chance). Learned 25% matches Dense identically on ARC-Easy (951/2,376) and Static 25% is within one item (950; Figure 2b).

**Static 25% beats Learned 25%.** At the same 25% mask size and nearly equal union width (43.8% vs. 43.6%), frozen random masks achieve lower NLL (3.4505 vs. 3.4535; paired ratio 0.99913, upper 95% bound 0.99918) and 10 more correct QA answers overall (1,365 vs. 1,355: +6 ARC-Challenge, −1 ARC-Easy, +5 OpenBookQA). Static 25% also led at both earlier checkpoints (ratios 0.99831 at 12.5% and 0.99941 at 50% of training).

**Sparse decoder matches the reference.** Re-scoring all 4,048 QA items on the sparse GPU decoder flipped only 30–37 per-character answer choices per model (0.74%–0.91%; 67–75 including raw unnormalized choices), shifting pooled totals by at most 3 items due to tiny BF16 rounding differences on near-ties (Appendix Table A1).

---

## 5. Emergent Neuron Groups, Pruning, and Routing

### 5.1 Neuron sharing tiers: unused channels, specialists, and hubs

We primarily trained learned masks to see how neurons organize across experts when they can freely overlap. Across all 98,304 MLP neurons in each model, overlapping masks produce a clear sharing spectrum (Figure 3a, Table 3): **zero-expert unused neurons** (reaching 7,854, or 7.99% of MLP neurons, in Learned 15%), **lightly shared specialists** in 1–2 experts, an active middle tier, and **heavily reused hubs** shared by 10–15 of 16 experts (including 2,762 hubs in Learned 35% and one neuron shared by **15 of 16 experts** in layer 12 of Learned 15%).

In overall histogram shape, learned masks remain broadly similar to independent random masks—we do not claim a dramatic global departure from chance. Rather, mask learning **modestly widens the tails** (variance 1.074×–1.124× the random binomial baseline, vs. 1.006× for Static 25%), concentrating extra neurons at both extremes: compared with Static 25%, Learned 25% produces **2.67× more heavily shared hubs** ($\ge 10$ experts: 436 vs. 163), 752 more neurons in $\ge 8$ experts, and 1,160 more lightly shared neurons ($\le 2$ experts). All three learned arms hit both their widest tail spread and highest unused-neuron count in **layer 2** (e.g., Learned 15%: 1.345× random variance and 964 unused neurons = 11.8% of the layer), coinciding with a sharp layer-2 ReLU bottleneck (only 12.8–25.6 positive neurons per token, vs. 416–784 in layer 12). High sharing alone does not prove semantic generality, but these hub, specialist, and unused tiers give interpretability tools a concrete map to probe.

![Observed neuron sharing tiers across experts and lossless zero-expert pruning opportunity.](figures/fig4_membership_distribution.png)
*Figure 3: **(a)** Observed neuron sharing across all 98,304 MLP neurons per model, highlighting zero-expert unused channels (hatched), the 1–9-expert active body, and heavily shared hubs ($\ge 10$ experts, shaded). Overall shapes stay broadly close to random masks, while learned masks modestly thicken the extreme tails (e.g., Learned 25% produces 436 $\ge 10$-expert hubs, 2.67× Static 25%'s 163; max 15/16 in Learned 15%). **(b)** Exact lossless pruning opportunity from zero-expert neurons, calculated from final masks (distinct from measured unpruned VRAM in Table 4).*

**Table 3:** *Neuron sharing across all 98,304 MLP neurons and lossless deletion opportunity from zero-expert neurons (calculated from final masks; not yet timed in a compacted runtime).*

| Model | Max experts / neuron | Variance vs. random | Unused neurons (random exp.) | Unused MLP weights | Analytical BF16 saved | Share of dense params |
|---|---:|---:|---:|---:|---:|---:|
| Learned 15% | 15 | 1.124× | 7,854 = 7.99% (7.42%) | 8,042,496 | 15.34 MiB | 6.18% |
| Learned 25% | 14 | 1.102× | 1,086 = 1.10% (1.00%) | 1,112,064 | 2.12 MiB | 0.86% |
| Static 25% | 13 | 1.006× | 1,052 = 1.07% (1.00%) | 1,077,248 | 2.05 MiB | 0.83% |
| Learned 35% | 14 | 1.074× | 112 = 0.11% (0.10%) | 114,688 | 0.22 MiB | 0.09% |

**Lossless deletion of unused neurons.** Any zero-expert neuron can never run on any input; deleting it removes 1,024 weights (2,048 bytes in BF16) with zero output change once index tables are renumbered. In Learned 15%, 15%-per-expert masking leaves **7,854 zero-expert neurons—8.04M weights, or 15.34 MiB in BF16 (6.18% of the model)**. Table 3 is an **exact calculation from the final masks**, not yet timed in a compacted checkpoint (unrouted dev experts idle 8–25 extra channels in Static 25% and Learned 35%, Section 5.2, but only zero-expert channels are provably safe to delete on all inputs). Sorting surviving neurons by sharing count also yields hot/warm/cold tiers suited to hybrid GPU/CPU offloading systems like PowerInfer, which keep frequently active "hot" neurons on the GPU and rarely active "cold" ones on the CPU (Song et al., 2024).

### 5.2 Verifying that token-dependent routing drives quality

As a verification check that token-dependent routing inside one shared MLP carries real information—rather than acting like random dropout—we ran a **route-shuffling test** on all 5,272 unique development documents (5,333,618 tokens per layer). For each token and layer, we swapped its chosen expert pair with the pair picked at the same token position in another (donor) document (one donor across all 12 layers). This keeps every layer's exact pair-usage frequencies and active-neuron widths unchanged while breaking the link between each token and its route.

![Route-shuffling causal test across all four SoE models.](figures/fig5_route_shuffle.png)
*Figure 4: Route-shuffling test on 5.33M development tokens. Replacing each token's expert pair with a donor document's pair at the same position—keeping exact pair and active-width distributions while changing 91.0%–95.6% of routes—raises NLL by +21.1% to +67.9%. Dashed line marks final dense NLL (3.431).*

Shuffling changed 91.0%–95.6% of routes and increased NLL by **+21.1%** (Learned 35%) to **+67.9%** (Learned 15%) (Figure 4). Positive ReLU outputs also dropped 12.1%–19.2%, showing that learned routes steer tokens toward neurons that actually respond to them. Notably, **Static 25% took a bigger hit (+43.2%) than Learned 25% (+38.0%)**, confirming that freezing masks did not weaken conditional routing.

Routing also stayed balanced with **zero balancing loss**: 113–118 of 120 pairs carried traffic per layer on average. Across 192 layer-experts (16 per layer), Learned 15% and Learned 25% had **zero dead experts** on the dev split; Static 25% had 1 (layer 11) and Learned 35% had 2 (layers 9 and 11).

---

## 6. Decode Speed and Systems Results

### 6.1 Sparse Triton decoder and combined attribution

During single-user generation, copying MLP weights out of VRAM dominates each token step, so skipping unselected neurons translates directly into faster decoding once GPU kernels avoid reading them. We build the selective decoder in **Triton** (a Python-based language for custom GPU kernels; Tillet et al., 2019; Triton Developers, 2025) on PyTorch 2.9.1 (Ansel et al., 2024). At load time, it precomputes sorted active neuron lists for all 120 expert pairs per layer as 16-bit integers (`int16`: 6.77–15.75 MiB across 12 layers) alongside the single copy of $W_{\mathrm{up}}$ and $W_{\mathrm{down}}^{\top}$. Each batch-one decode step runs three kernels per layer: an FP32 **router kernel** picks the pair on GPU; an **active-up kernel** loads only selected rows of $W_{\mathrm{up}}$ and applies ReLU; and an **active-down kernel** loads a row of $W_{\mathrm{down}}^{\top}$ only if that neuron is selected **and** its ReLU output is nonzero, accumulating in FP32.

Because the dense baseline uses standard dense matrix multiplication while active-down skips both out-of-expert channels and zero ReLU outputs (only 5.6%–6.9% of active-union neurons are positive), our speedups reflect the **combined serving design**: expert masking, ReLU-zero skipping, kernel differences, and routing/indexing overhead. Both dense and sparse share identical **CUDA graphs** (recorded GPU launch sequences replayed each step), preallocated **KV caches** (stored attention keys and values), and custom decode attention.

### 6.2 Latency, scaling, prefill, and VRAM

![Decode latency breakdown at 512 tokens and scaling from 128 to 1,024 tokens.](figures/fig3_speed_breakdown.png)
*Figure 5: Single-user decode speed on an RTX 3080 Laptop GPU. **(a)** At 512 tokens, paired dense (D) and sparse (S) ms/token split into 12 MLPs (+ routing in S) vs. shared overhead; same-process pairing cancels laptop heating (Static 25%'s 1.08 ms dense bar). **(b)** Latency reduction across 128, 512, and 1,024 tokens: 22.1%–35.2% remains at 1,024.*

**Table 4:** *Systems results (RTX 3080 Laptop): 12-MLP time at 512 tokens, latency cut across prompt lengths, prompt-processing (prefill) cost, and measured unpruned steady VRAM (batch 1, 2,048-token KV cache).*

| Model | 12 MLPs at 512, dense → SoE | MLP cut | Latency cut at 128 / 512 / 1,024 | Extra prefill at 512 | Unpruned steady VRAM (dense: 316.1 MiB) |
|---|---:|---:|---:|---:|---:|
| Learned 15% | 0.611 → 0.247 ms | 59.5% | 37.9% / 36.7% / 35.2% | +2.06 ms | 341.8 MiB (+25.7) |
| Learned 25% | 0.610 → 0.294 ms | 51.8% | 32.6% / 32.2% / 31.2% | +1.45 ms | 346.3 MiB (+30.2) |
| Static 25% | 0.660 → 0.306 ms | 53.7% | 32.6% / 31.8% / 29.9% | +2.31 ms | 346.3 MiB (+30.2) |
| Learned 35% | 0.617 → 0.374 ms | 39.4% | 24.4% / 23.5% / 22.1% | +1.61 ms | 350.9 MiB (+34.8) |

At 512 tokens, 12-MLP time drops **39.4%–59.5%** (Table 4, Figure 5a). Because dense MLPs take ~61% of decode time, full-token latency drops **23.5%–36.7%** (Table 2; all 95% upper bounds on latency ratio $\le 0.766$). Longer prompts increase KV-cache attention work, yet **22.1%–35.2%** speedup persists at 1,024 tokens (Figure 5b). Prompt processing (**prefill**) uses dense masked multiplies and adds **+1.45 to +2.31 ms** at 512 tokens—repaid within **5–7 generated tokens**, cutting total 128-token reply latency by **20.8%–32.2%**.

Unpruned SoE models stay in dense's memory class: **341.8–350.9 MiB** vs. **316.1 MiB** steady (394–400 vs. 366 MiB reserved; 546.7 vs. 540.3 MiB peak). Moreover, **18.75 MiB** of that +25.7 to +34.8 MiB overhead is leftover training-compatible tensors (6.00 MiB FP32 scores + 12.75 MiB Boolean masks) never read by Triton. Dropping them leaves an analytical serving-tensor overhead of just **+7.14 to +16.13 MiB** (0.375 MiB router + 6.77–15.75 MiB index table; measured steady deltas minus 18.75 MiB are +6.95 to +16.05 MiB, within 0.2 MiB from allocator rounding). Also deleting Learned 15%'s 15.34 MiB of dead neurons yields an analytical weight-plus-index footprint **8.20 MiB smaller than dense** (calculated, not yet timed). Two engineering controls verified this serving design (Appendix A.3): giving both models the same fused-RoPE decode attention kernel that splits the KV cache across GPU blocks (following Flash-Decoding; Dao et al., 2023) exposed our 32.2% speedup over generic PyTorch attention's 16.5%, while pre-copying contiguous per-pair weights ran 24.0% slower at 10.57 GB and was rejected.

---

## 7. Discussion, Practical Guide, and Limitations

### 7.1 Revisiting our hypothesis: organization, redundancy, and why frozen masks won

Coercing 16 overlapping experts inside one shared MLP confirmed our core bet: we avoided MoE weight duplication (+0.076% deployed weights), stayed within +0.40%–+1.30% of dense NLL, gained 23.5%–36.7% faster decoding along the way, and mapped how overlapping masks span unused, specialist, and heavily reused hub tiers—with learned masks modestly thickening the extreme tails beyond random masks (2.67× more $\ge 10$-expert hubs in Learned 25% vs. Static 25%, hubs up to 15/16 experts, and up to 7.99% prunable MLP weights), while route shuffling (+21.1%–+67.9% NLL) verified routing carries real information.

Even so, Static 25% turned out better than we expected. Freezing random masks may still leave the shared MLP duplicating some responsibilities across subsets the way separate MoE experts do, and Static 25% still slightly outperformed Learned 25% on both NLL and pooled QA—the two are not mutually exclusive. Looking at the numbers, a few practical reasons stand out. Sixteen random 25% masks already define 120 overlapping subnetworks covering 98.9% of the MLP, giving the router plenty of distinct combinations to work with. Freezing those masks also gives the shared weights a steady target throughout training, whereas Learned 25% swapped roughly 226 neurons (about 452 bit flips) per expert while weights were still adapting, and its slightly wider tails left a few fewer active neurons per token (3,567.9 vs. 3,584.2). Static 25% also took a larger hit under route shuffling (+43.2% vs. +38.0%), confirming that the shared weights and router can organize effectively around fixed masks on their own. If speed and accuracy are all you care about, fixed masks are hard to beat; learned masks mainly earn their keep when you want to study how sharing concentrates in the tails or prune unused neurons afterward.

### 7.2 Practitioner's playbook: replicating and pruning SoE

**1. Pick mask type and density.**
- *Default for speed-per-loss:* **Static overlapping masks.** Drops 1.57M+ score parameters and optimizer states while matching or beating learned masks at identical decode speed.
- *When to learn masks:* Choose **Learned SoE** for post-training dead-neuron compaction (~8% prunable MLP at 15%/expert) or hub/specialist interpretability.
- *Size masks via target union share $u = 2p - p^2$ from per-expert fraction $p$ ($p = 1 - \sqrt{1 - u}$):* $p = 0.25$ (~44% union) is a balanced default (+0.57%–+0.66% NLL, ~32% faster); $p = 0.15$ (~28%) maximizes speed (+1.30%, ~37% faster); $p = 0.35$ (~58%) minimizes loss (+0.40%, ~23.5% faster).

**2. Strip and compact before deployment.**
1. Export masks as packed bits and drop FP32 scores plus Boolean mask copies immediately after building index tables (−18.75 MiB here).
2. Delete every zero-expert neuron's row in $W_{\mathrm{up}}$ (and the gate projection $W_{\mathrm{gate}}$ in modern gated SwiGLU MLPs) and column in $W_{\mathrm{down}}$, renumber the index table, and verify bit-for-bit parity (maximum absolute difference `max_abs = 0.0`) against the unpruned sparse pass.
3. Optionally sort surviving neurons from most- to least-shared so hubs sit contiguously for GPU L2 caching and hybrid GPU/CPU tiering (Song et al., 2024).

### 7.3 Limitations

1. **Scale and seeds:** 130M models, 1.082B tokens (8.3 tokens/param), and one seed (`171`/`172`); multi-seed and billion-parameter runs are needed to test whether Static SoE stays ahead at scale.
2. **Decode only:** Training and multi-token prefill still run dense MLP projections.
3. **Combined attribution & analytical pruning:** Speedups combine expert masking with ReLU-zero down skipping, and dead-neuron compaction is calculated rather than timed in a compacted checkpoint.
4. **One GPU family:** Benchmarks used one Ampere RTX 3080 Laptop GPU (BF16 + Triton 3.5.1 require compute capability $\ge 8.0$); data-center and older GPUs need separate tuning.

---

## 8. Related Work

**Learned masks and overlapping shared-weight experts.** The closest prior work is **Mixture-of-Masks (MoM; Liu et al., 2025b)**, which also applies learned per-expert binary masks over one shared feed-forward block. MoM gradually sparsifies a pretrained SwiGLU language model using a penalty that pushes mask entries toward zero ($L_0$ regularization), surfacing shared, token-specific, and inactive neurons while keeping up to 97% accuracy at 50% active parameters. SoE extends this line in four ways: (1) we train a plain ReLU backbone, masks, and router jointly from initialization with hard unions from step one and fixed mask sizes (no sparsity penalty); (2) we add a matched frozen-mask control, finding it outperforms learned masks at 25% per expert; (3) we build and profile a custom sparse GPU decoder with memory and packing controls rather than counting active parameters alone; and (4) we measure depth-wise sharing spread and exact dead-neuron compaction ceilings.

**COMET (Shaier et al., 2025)** introduced conditionally overlapping shared-weight experts using fixed random projections instead of a trained router, so each input induces its own implicit mask from an astronomical space of subnetworks. SoE chooses the converse: 16 persistent binary masks (120 possible pairs) selected by a learned router. Static 25% is COMET's mirror image—COMET fixes routing and varies membership per input, while Static 25% fixes membership and learns routing. A small catalog of 120 pairs enables compact precomputed lookup tables for fast GPU decoding. In vision, **Berisha et al. (2025)** extract overlapping experts post-training from Vision Transformer MLPs via activation clustering.

**Conventional MoE and dense-to-MoE conversion.** Sparsely gated MoE (Shazeer et al., 2017) routes tokens to separate expert networks using auxiliary load-balancing losses; **Switch Transformers** (Fedus et al., 2022) simplified this to top-one routing, and **OpenMoE** (Xue et al., 2024) analyzed routing lock-in and dropped tokens. **DeepSeekMoE** (Dai et al., 2024) adds always-on shared experts alongside fine-grained routed experts to curb redundancy, but its shared and routed experts still occupy separate weight blocks. SoE keeps one weight matrix, drops no tokens, needs no balancing loss, and backpropagates through hard choices via straight-through estimation (Bengio et al., 2013). Post-training converters such as **MoEfication** (Zhang et al., 2022) and **D2DMoE** (Szatkowski et al., 2024) partition pretrained MLPs into disjoint experts (D2DMoE adding sparsity regularization, dynamic expert counts, and sparse kernels). SoE instead trains overlapping masks from scratch, avoiding frozen-retrofit error buildup.

**Inference-time activation sparsity.** Parallel work accelerates unmodified dense models by skipping near-zero activations: **Deja Vu** (Liu et al., 2023) trains small runtime predictors; **PowerInfer** (Song et al., 2024) pins frequently active "hot" neurons on the GPU and offloads "cold" ones to CPU; **TEAL** (Liu et al., 2025a) thresholds small activations without training (1.53×–1.80× speedups); and **Haziza et al. (2025)** pair squared-ReLU activations with 2:4 hardware sparsity (two zeros in every four values). SoE complements these systems: its mask catalog skips rows in the first MLP projection before computing activations, and its second projection also skips zero ReLU outputs (Section 6).

---

## References

Allen Institute for AI (2018a). *AI2 Reasoning Challenge (ARC) Dataset Snapshot*. Hugging Face dataset snapshot, revision `210d026`. https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453

Allen Institute for AI (2018b). *OpenBookQA Dataset Snapshot*. Hugging Face dataset snapshot, revision `388097e`. https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454

Ansel, J., Yang, E., He, H., Gimelshein, N., Jain, A., Voznesensky, M., Bao, B., Bell, P., Berard, D., Burovski, E., Chauhan, G., Chourdia, A., Constable, W., Desmaison, A., DeVito, Z., Ellison, E., Feng, W., Gong, J., Gschwind, M., Hirsh, B., Huang, S., Kalambarkar, K., Kirsch, L., Lazos, M., Lezcano, M., Liang, Y., Liang, J., Lu, Y., Luk, C. K., Maher, B., Pan, Y., Puhrsch, C., Reso, M., Saroufim, M., Siraichi, M. Y., Suk, H., Zhang, S., Suo, M., Tillet, P., Zhao, X., Wang, E., Zhou, K., Zou, R., Wang, X., Mathews, A., Wen, W., Chanan, G., Wu, P., & Chintala, S. (2024). PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. https://doi.org/10.1145/3620665.3640366

Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation. *arXiv preprint arXiv:1308.3432*. https://arxiv.org/abs/1308.3432

Berisha, U., Mehnert, J., & Condurache, A. P. (2025). Efficient Data Driven Mixture-of-Expert Extraction from Trained Networks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 20082–20091. https://openaccess.thecvf.com/content/CVPR2025/html/Berisha_Efficient_Data_Driven_Mixture-of-Expert_Extraction_from_Trained_Networks_CVPR_2025_paper.html

Chaudhari, M., Nuer, J., & Thorstenson, R. (2025). Sparsity and Superposition in Mixture of Experts. *arXiv preprint arXiv:2510.23671*. https://arxiv.org/abs/2510.23671

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv preprint arXiv:1803.05457*. https://arxiv.org/abs/1803.05457

Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., Li, J., Zeng, W., Yu, X., Wu, Y., Xie, Z., Li, Y. K., Huang, P., Luo, F., Ruan, C., Sui, Z., & Liang, W. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 1280–1297. https://doi.org/10.18653/v1/2024.acl-long.70

Dao, T., Haziza, D., Massa, F., & Sizov, G. (2023). Flash-Decoding for Long-Context Inference. *PyTorch Blog*, October 2023. https://pytorch.org/blog/flash-decoding/

Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). Toy Models of Superposition. *Transformer Circuits Thread*, September 2022. https://transformer-circuits.pub/2022/toy_model/index.html

Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research*, 23(120), 1–39. https://jmlr.org/papers/v23/21-0998.html

Guha, E., Marten, R., Keh, S., Raoof, N., Smyrnis, G., Bansal, H., Nezhurina, M., Mercat, J., Vu, T., Sprague, Z., Suvarna, A., Feuer, B., Chen, L., Khan, Z., Frankel, E., Grover, S., Choi, C., Muennighoff, N., Su, S., Zhao, W., Yang, J., Pimpalgaonkar, S., Sharma, K., Ji, C. C.-J., Deng, Y., Pratt, S., Ramanujan, V., Saad-Falcon, J., Li, J., Dave, A., Albalak, A., Arora, K., Wulfe, B., Hegde, C., Durrett, G., Oh, S., Bansal, M., Gabriel, S., Grover, A., Chang, K.-W., Shankar, V., Gokaslan, A., Merrill, M. A., Hashimoto, T., Choi, Y., Jitsev, J., Heckel, R., Sathiamoorthy, M., Dimakis, A. G., & Schmidt, L. (2025). OpenThoughts: Data Recipes for Reasoning Models. *NeurIPS 2025 Workshop on Foundations of Reasoning in Language Models (FoRLM)*. https://arxiv.org/abs/2506.04178

Haziza, D., Chou, T., Choudhary, D., Wehrstedt, L., Massa, F., Yu, J., Jeong, G., Rao, S., Labatut, P., & Cai, J. (2025). Accelerating Transformer Inference and Training with 2:4 Activation Sparsity. *ICLR 2025 Workshop on Sparsity in LLMs (SLLM)*. https://arxiv.org/abs/2503.16672

Institute of Foundation Models (IFM), MBZUAI (2026). *K2-Horizon-3.7B Released Model*. Hugging Face model snapshot, revision `364e884`, September 2026. https://huggingface.co/IFM/K2-Horizon-3.7B/tree/364e884e27fad049a325b9246902a28d25f2da11

Karpathy, A. (2025). *Shuffled FineWeb-Edu 100B Dataset*. Hugging Face dataset snapshot, revision `4c8f30d`. https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/tree/4c8f30d6756da75362432a4d5569e1b229263b71

Karpathy, A. (2026). *nanochat January Miniseries Training Recipe*. GitHub code revision `ccf4b7f`. https://github.com/karpathy/nanochat/tree/ccf4b7f9bf91a250aa398a0cecab270bcea56050

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. *arXiv preprint arXiv:2609.00065*, September 2026. https://doi.org/10.48550/arXiv.2609.00065

Liu, J., Ponnusamy, P., Cai, T., Guo, H., Kim, Y., & Athiwaratkun, B. (2025a). Training-Free Activation Sparsity in Large Language Models. *The Thirteenth International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=dGVZwyq5tV

Liu, P., Wei, T., Zhu, B., Zhao, W. X., & Yan, S. (2025b). Masks Can be Learned as an Alternative to Experts. *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 15800–15811. https://doi.org/10.18653/v1/2025.acl-long.768

Liu, Z., Wang, J., Dao, T., Zhou, T., Yuan, B., Song, Z., Shrivastava, A., Zhang, C., Tian, Y., Ré, C., & Chen, B. (2023). Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time. *Proceedings of the 40th International Conference on Machine Learning (ICML)*, PMLR 202, 22137–22176. https://proceedings.mlr.press/v202/liu23am.html

Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *7th International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=Bkg6RiCqY7

Mihaylov, T., Clark, P., Khot, T., & Sabharwal, A. (2018). Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering. *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2381–2391. https://doi.org/10.18653/v1/D18-1260

OpenThoughts (2025). *OpenThoughts-114k*. Hugging Face dataset snapshot, revision `bd093c3`. https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/tree/bd093c3994fd54d2390985b66988ddf282a55eb6

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. *Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track*, 37, 30811–30849. https://doi.org/10.52202/079017-0970

Shaier, S., Pereira, F., von der Wense, K., Hunter, L. E., & Jones, M. (2025). More Experts Than Galaxies: Conditionally-Overlapping Experts with Biologically-Inspired Fixed Routing. *The Thirteenth International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=1qq1QJKM5q

Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *5th International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=B1ckMDqlg

Song, Y., Mi, Z., Xie, H., & Chen, H. (2024). PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU. *Proceedings of the ACM SIGOPS 30th Symposium on Operating Systems Principles (SOSP '24)*, 590–606. https://doi.org/10.1145/3694715.3695964

Su, J., Ahmed, M. H. M., Lu, Y., Pan, S., Wen, B., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063. https://doi.org/10.1016/j.neucom.2023.127063

Szatkowski, F., Wójcik, B., Piórczyński, M., & Scardapane, S. (2024). Exploiting Activation Sparsity with Dense to Dynamic-k Mixture-of-Experts Conversion. *Advances in Neural Information Processing Systems (NeurIPS)*, 37, 43245–43273. https://doi.org/10.52202/079017-1370

Tillet, P., Kung, H. T., & Cox, D. (2019). Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL '19)*, 10–19. https://doi.org/10.1145/3315508.3329973

Triton Developers (2025). *Triton 3.5.1*. GPU kernel compiler software release, tag `v3.5.1`, November 2025. https://github.com/triton-lang/triton/tree/v3.5.1

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008. https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Xue, F., Zheng, Z., Fu, Y., Ni, J., Zheng, Z., Zhou, W., & You, Y. (2024). OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models. *Proceedings of the 41st International Conference on Machine Learning (ICML)*, PMLR 235, 55625–55655. https://proceedings.mlr.press/v235/xue24c.html

Zhang, B., & Sennrich, R. (2019). Root Mean Square Layer Normalization. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 12360–12371. https://papers.nips.cc/paper/9403-root-mean-square-layer-normalization

Zhang, Z., Lin, Y., Liu, Z., Li, P., Sun, M., & Zhou, J. (2022). MoEfication: Transformer Feed-forward Layers are Mixtures of Experts. *Findings of the Association for Computational Linguistics: ACL 2022*, 877–890. https://doi.org/10.18653/v1/2022.findings-acl.71

---

## Appendix A: Guardrails, Frozen Retrofit, and Reproducibility

### A.1 Quality guardrails, question-use check, and sparse QA

**Table A1:** *One-sided 95% noninferiority bounds (10,000 paired bootstrap resamples, seed 42) and sparse Triton QA across all 4,048 items.*

| Model | NLL ratio vs. dense | Upper 95% (< 1.05) | Worst-task 95% lower bound (> −5.0 pp) | Sparse QA: ARC-C / ARC-E / OBQA | Changed (raw or norm) | Norm-only flips |
|---|---:|---:|---:|---:|---:|---:|
| Learned 15% | 1.012982 | 1.013061 | −2.40 pp (ARC-E) | 271 / 925 / 139 | 75 | 33 (0.82%) |
| Learned 25% | 1.006589 | 1.006656 | −1.79 pp (ARC-C) | 269 / 954 / 135 | 67 | 37 (0.91%) |
| Static 25% | 1.005713 | 1.005780 | −1.45 pp (ARC-C) | 277 / 945 / 140 | 74 | 32 (0.79%) |
| Learned 35% | 1.004005 | 1.004069 | −2.48 pp (ARC-E) | 273 / 917 / 140 | 67 | 30 (0.74%) |

**Question-use check** (adds a beginning-of-sequence token to full and question-removed prompts; primary QA omits it): Dense ARC-Easy sits **+15.43 pp** above chance (`[+13.43, +17.40]`) and **+9.09 pp** above question-removed (`[+7.49, +10.65]`), whereas ARC-Challenge (−2.32 pp, `[-4.65, +0.07]`; −1.71 pp vs. removed, `[-3.92, +0.51]`) and OpenBookQA (+3.00 pp, `[-0.80, +7.00]`; −0.40 pp vs. removed, `[-4.00, +3.20]`) do not reliably beat chance. All four SoE arms preserve ARC-Easy (+13.96 to +15.64 pp above chance; +8.04 to +9.72 pp vs. removed; all lower bounds $\ge +6.44$ pp).

### A.2 Exploratory frozen K2-Horizon-3.7B retrofit

Before training from scratch, we added 36 mask tables and 1,474,560 router weights onto frozen `IFM/K2-Horizon-3.7B` (5,058,255,360 stored params, 36 layers, $D = 2{,}560$, $H = 10{,}240$; Institute of Foundation Models (IFM), MBZUAI, 2026) fitted on 3,135 records (20,027,129 tokens) of `OpenThoughts-114k` (Guha et al., 2025; OpenThoughts, 2025). At 35.8% mean top-two union (3,665 / 10,240), per-layer routers beat a same-width baseline in 25/36 layers (−3.98% mean squared error) and cut decode latency 16.8%, but multi-layer error accumulation broke whole-model quality (Table A2).

**Table A2:** *Exploratory frozen K2-Horizon-3.7B retrofit (155 test records / 1.03M tokens; 4,048 QA items; 3 continuations / 19.7k decode tokens).*

| Measure | Stock K2-Horizon | Frozen SoE Retrofit | Change |
|---|---:|---:|---:|
| Whole-response NLL | 0.5161 | 0.7580 | +46.9% |
| ARC-Easy / ARC-Challenge / OpenBookQA\* | 68.9% / 43.5% / 34.0% | 29.7% / 23.9% / 24.6% | −39.2 / −19.6 / −9.4 pp |
| Decode latency (RTX 3080 Laptop) | 30.74 ms/tok | 25.58 ms/tok | −16.8% (1.20×) |

*\*Excluding 6 OpenBookQA stems overlapping the fit split gave 34.2% vs. 24.3% on 494 items.*

### A.3 Reproducibility, artifacts, and licensing

- **Data & hashes:** `karpathy/fineweb-edu-100b-shuffle` rev `4c8f30d6756da75362432a4d5569e1b229263b71`; nanochat rev `ccf4b7f9bf91a250aa398a0cecab270bcea56050`; held-out `shard_00239.parquet` (90% final / 10% dev by hash). Tokenizer SHA-256 (`tokenizer.pkl`): `c3945190ac5c38a6ac941480e21895763775619e756cde4d108cafb5a081e185`. Replay SHA-256 (`jan7_d12_replay.npy`, 1,082,130,432 targets): `e7ff94dfd890e72f33e45a7afa38d25a5eaf68be3eb4240a7a712c18b720b515`. QA revisions: `allenai/ai2_arc` `210d026faf9955653af8916fad021475a3f00453`, `allenai/openbookqa` `388097ea7776314e93a529163e0fea805b8a6454`.
- **Init & hardware:** `emb` $\sim \mathcal{N}(0, 0.02^2)$; `qkv`, `up`, `router` $\sim U(-1/\sqrt{512}, 1/\sqrt{512})$; `o`, `down` $\sim \mathcal{N}(0, (0.02/\sqrt{24})^2)$; RMSNorm $= 1$; scores $S \sim \mathcal{N}(0, 0.1^2)$. Dense ran on RTX 3080 Laptop (microbatch 4, 10.83 h); Learned 25% ran updates 0–8,256 on RTX 3080 and updates 8,256–16,512 on Lambda A100-SXM4-40GB (microbatch 4); Learned 15%, Learned 35%, Static 25% ran on three parallel A100s (microbatch 8, 4 gradient-accumulation steps; constant 32-seq batch). Cloud cost: **$43.51** (1-min billing + 15% tax; $43.39 proportional; local electricity excluded); all instances confirmed deleted.
- **Software, releases & licenses:** Python 3.10, PyTorch 2.9.1+cu128, CUDA 12.8, Triton 3.5.1, Safetensors 0.7.0, Tiktoken 0.11.0. Five verified `bellflower-soe-v1` packages (`1,302,764,920` Safetensors bytes; `learned25` is 8 B smaller from `"soe"` header padding) pass exact parity (`max_abs = 0.0`) and 0 greedy next-token (argmax) flips. Code, paper, and result receipts are published at https://github.com/Bellflower-Labs/Research (`superposition-of-experts/`), and all five `bellflower-soe-v1` Safetensors checkpoints at https://huggingface.co/BellflowerLabs/superposition-of-experts. Code derived from `nanochat` is MIT-licensed; the five reference model-weight packages are released under the MIT license; FineWeb-Edu carries ODC-By 1.0 and Common Crawl attribution notices; benchmarks follow upstream licenses. Audits and figure checks were informed by Scientific Agent Skills (Kassis et al., 2026).
- **Systems controls:** (a) *Shared attention (`ee62bfb`):* on Learned 25% at 512 tokens, generic PyTorch attention measured 1.9244 vs. 1.6064 ms/token (16.5% faster; kernel profiling showed 12 MLPs fell 53.2%, 593 to 278 µs), whereas shared fused-RoPE split-KV decode attention lowered both to 1.0034 vs. 0.6806 ms/token (32.2% faster). (b) *Contiguous pair packing (`e1457b1`):* on Static 25% (12 MLPs, 512 tokens), pre-copying each pair's rows into contiguous BF16 matrices matched outputs bit-for-bit (`max_abs = 0.0`) but ran 24.0% slower than indexed Triton (0.3758 vs. 0.3031 ms, incl. 0.041 ms router) while requiring 10.57 GB for all 120 pairs (or 704 MB for the top 8 pairs/layer, covering 57.8% of routes).

**Table A3:** *Pinned git commits (`nanochat` repo and separate `k2-horizon` repo).*

| Commit | Milestone | Commit | Milestone |
|---|---|---|---|
| `8fc94b6` | Matched wide dense & SoE | `e1457b1` | Pair-packing control |
| `fe0a215` | Paper sources & sweep design | `8c7ce9a` | Completed five-arm results |
| `6f88944` | Density sweep & static masks | `1cd5e82` | Portable `bellflower-soe-v1` export |
| `ee62bfb` | Fused-RoPE split attention | `2e13e04` | Expert-membership analysis |
| `13fef3f` | Decode attribution & profiling | `42e8d94` | Frozen K2 retrofit (`k2-horizon`) |

**Commands** (from `superposition-of-experts/code/`; set `--arm` / `--root` to `dense`, `soe15`, `soe` [Learned 25%], `soe35`, or `static25`):

```bash
uv sync --locked --extra gpu --python 3.10
python scripts/wide_train.py --arm soe --until 16512 --root results/soe \
  --replay data/jan7_d12_replay.npy --microbatch 4 --save-every 512
python -m scripts.wide_quality --arm soe --final --root results/soe --data-root .
python -m scripts.wide_routes --arm soe --final --root results/soe --data-root .
python -m scripts.wide_speed --arm soe --root results/soe --dense-root results/dense --data-root .
python scripts/export_wide_release.py --verify --device cuda
python scripts/analyze_expert_membership.py
```
