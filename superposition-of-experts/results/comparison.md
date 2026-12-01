# Wide sweep comparison

All final model evaluations use update 16,512. QA accuracy columns are ARC-Challenge, ARC-Easy, and OpenBookQA. Speed ratios are sparse decode time divided by dense decode time at contexts 128, 512, and 1,024. Each speed job loads both checkpoints in one process on the listed GPU.

| arm | mean NLL | perplexity | normalized QA | separate sparse QA | route-shuffle NLL delta | sparse/dense decode | artifacts |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| dense | 3.430889 | 30.904 | 23.29%/40.03%/26.00% | n/a | n/a | n/a | [model](dense/quality-dense-u016512-final.json) |
| soe | 3.453495 | 31.611 | 22.87%/40.03%/27.20% | 4,048 items | +38.046% | 0.674x/0.678x/0.688x | [model](soe/quality-soe-u016512-final.json), [sparse QA](soe/quality-soe-u016512-final-sparse.json), [routes](soe/routes-u016512.json), [speed](soe/speed-final.json) |
| soe15 | 3.475428 | 32.312 | 23.29%/38.85%/27.80% | 4,048 items | +67.913% | 0.621x/0.633x/0.648x | [model](soe15/quality-soe15-u016512-final.json), [sparse QA](soe15/quality-soe15-u016512-final-sparse.json), [routes](soe15/routes-soe15-u016512.json), [speed](soe15/speed-final.json) |
| soe35 | 3.444630 | 31.332 | 23.29%/38.72%/28.00% | 4,048 items | +21.118% | 0.756x/0.765x/0.779x | [model](soe35/quality-soe35-u016512-final.json), [sparse QA](soe35/quality-soe35-u016512-final-sparse.json), [routes](soe35/routes-soe35-u016512.json), [speed](soe35/speed-final.json) |
| static25 | 3.450489 | 31.516 | 23.38%/39.98%/28.20% | 4,048 items | +43.210% | 0.674x/0.682x/0.701x | [model](static25/quality-static25-u016512-final.json), [sparse QA](static25/quality-static25-u016512-final-sparse.json), [routes](static25/routes-static25-u016512.json), [speed](static25/speed-final.json) |

## Paired final comparisons

| comparison | NLL ratio | upper one-sided 95% | NLL retention | QA retention |
| --- | ---: | ---: | --- | --- |
| [dense-vs-soe](comparisons/final/dense-vs-soe.json) | 1.006589 | 1.006656 | True | True |
| [dense-vs-soe15](comparisons/final/dense-vs-soe15.json) | 1.012982 | 1.013061 | True | True |
| [dense-vs-soe35](comparisons/final/dense-vs-soe35.json) | 1.004005 | 1.004069 | True | True |
| [dense-vs-static25](comparisons/final/dense-vs-static25.json) | 1.005713 | 1.005780 | True | True |
| [soe-vs-soe15](comparisons/final/soe-vs-soe15.json) | 1.006351 | 1.006415 | True | True |
| [soe-vs-soe35](comparisons/final/soe-vs-soe35.json) | 0.997433 | 0.997495 | True | True |
| [soe-vs-static25](comparisons/final/soe-vs-static25.json) | 0.999130 | 0.999184 | True | True |

## Coverage

| evaluation | observed | expected |
| --- | ---: | ---: |
| development model quality | 10 | 10 |
| development comparisons | 12 | 12 |
| final model quality | 5 | 5 |
| separate sparse QA | 4 | 4 |
| final route shuffle | 4 | 4 |
| speed versus dense | 4 | 4 |

## Resume provenance

Any local resume uses microbatch 4. Each update consumes the same 65,536 targets from `/mnt/d/nanochat-experts/fineweb-followup/base/jan7_d12_replay.npy`. Each selected local or mirrored resumable checkpoint was loaded with CPU mmap before use.

Machine-readable report: [comparison.json](comparison.json)
