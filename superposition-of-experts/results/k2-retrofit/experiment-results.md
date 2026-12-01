# K2 frozen expert experiment results

**The retrofit sped up single-token decoding but missed the quality target.** On the final 155 whole OpenThoughts problems, response negative log-likelihood increased 46.9%. The planned limit was 5%. On three complete math continuations, token-weighted decode latency fell 16.8%.

## Quality

| Mean negative log-likelihood | Tokens | Stock K2 | Trained SoE |
|---|---:|---:|---:|
| Reasoning | 942,765 | 0.5340 | 0.7845 |
| Final answer | 88,884 | 0.3258 | 0.4764 |
| Whole response | 1,031,649 | 0.5161 | 0.7580 |

Both runs scored identical tokens with identical weighting. SoE used hard, unscaled top-two mask unions. This evaluation used the masked dense implementation. Sparse-kernel parity was separately checked in the timing experiment. GPQA Diamond remains unscored because the official source returned HTTP 401 and an authorized copy has not been supplied. The release card’s 68.9 is an external reference. Question-level GPQA decontamination remains unverified.

## Paired public question-answering benchmarks

Both arms used the same frozen K2 checkpoint, tokenizer, BF16 backend, complete official test splits, prompts, choice order, answer keys, and grader. The SoE arm loaded the selected trained overlay. Zero-shot completion scoring ranks answer text by its conditional log-likelihood divided by its character count. Each correct top-ranked choice earns one point. No sampled generation or thinking trace is involved.

| Benchmark | Questions | Stock correct | SoE correct | Change in points |
|---|---:|---:|---:|---:|
| ARC-Easy | 2,376 | 1,637 (68.9%) | 705 (29.7%) | -39.2 |
| ARC-Challenge | 1,172 | 510 (43.5%) | 280 (23.9%) | -19.6 |
| OpenBookQA | 500 | 170 (34.0%) | 123 (24.6%) | -9.4 |

Raw accuracy also declined on every task. Six OpenBookQA question stems occurred verbatim after normalization in the router fit corpus. With those questions removed, normalized accuracy was 34.2% for stock and 24.3% for SoE on 494 examples. No normalized ARC stem matched. This check cannot establish absence of paraphrases or overlap with original K2 pretraining. [Scores, paired flips, and confidence intervals](choice-benchmark-results.json) · [Exact-stem overlap check](choice-overlap.json)

## What the router learned

Across 32 seeded development records, the trained router made 8,263,548 layer decisions on 229,543 response tokens. Its average mask union contained 3,665 of 10,240 neurons (35.8%). Its relative squared reconstruction error was 0.12985 versus 0.13524 for globally ranked neurons matched to each token’s selected width, a 3.98% reduction. The router won in 25 of 36 layers. It selected the hindsight-best pair on 7.96% of token-layer decisions. The best available pair achieved 0.10237 at a mean width of 3,781. The measurements use the original dense layer inputs. They demonstrate input-dependent utility, while the held-out whole-model loss includes the errors that accumulate across routed layers.

## Speed

Single RTX 3080 Laptop GPU, BF16, adjacent stock and routed CUDA Graph controls, preallocated KV storage, teacher-forced single-token decoding. Prompt processing used masked dense projections in SoE. One warmup and one measured full pass per timing record. All three records selected at the 10th, 50th and 90th development response-length percentiles happened to be math. The table excludes one-time graph capture; the report records 5.31 seconds of capture across both backends.

| Prompt / continuation tokens | Stock decode ms/token | SoE decode ms/token | Stock prefill ms | SoE prefill ms |
|---|---:|---:|---:|---:|
| 48 / 1,724 | 29.33 | 24.17 | 36.19 | 40.40 |
| 109 / 5,373 | 30.00 | 24.82 | 46.79 | 50.17 |
| 131 / 12,601 | 31.25 | 26.10 | 68.03 | 73.07 |

All 19,698 continuation tokens were timed. Total decode time divided by token count was 30.74 ms for stock and 25.58 ms for SoE (1.202× throughput). Prefill was slower on all three prompts. The earlier dynamic-cache timing encountered memory pressure; the table uses the paired fixed-capacity implementation exposing only the filled KV prefix.

## Reproduction and artifacts

The frozen K2 release contains 5,058,255,360 parameters. The selected overlay contains 36 packed mask tables and 1,474,560 trained router weights. Fitting completed 2,130 updates on all 3,135 records, totaling 20,027,129 supervised tokens. The separate development and final splits contain 164 and 155 records. In a profile of all 113,957 source records, three had no target answer and were excluded. Selected records were kept whole. An activation-offload and recomputation fix allowed training to finish the 33,563-token record intact.

[Plan](frozen-expert-plan.md) · [Data coverage and source revisions](data-report.json) · [Selected overlay](selected_overlay.pt) · [Final loss](final-loss.json) · [Router and oracle](router-vs-oracle.json) · [Exact-width control](router-global-control.json) · [Final timing](speed-final.json) · [Runtime environment](environment.txt)
