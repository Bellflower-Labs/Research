# Expert membership distribution

The analysis includes every intermediate neuron in all twelve layers. Each neuron represents 512 up-projection and 512 down-projection coefficients, so the distribution over the 100,663,296 expert-addressable MLP weights is identical.

| Model | Min | Mean | Max | Population SD | Variance / independent | In no expert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned 15% | 0 | 2.400391 | 15 | 1.514613 | 1.124 | 7,854 (7.990%) |
| Learned 25% | 0 | 4.000000 | 14 | 1.818305 | 1.102 | 1,086 (1.105%) |
| Learned 35% | 0 | 5.599609 | 14 | 1.976935 | 1.074 | 112 (0.114%) |
| Static 25% | 0 | 4.000000 | 13 | 1.737047 | 1.006 | 1,052 (1.070%) |

![Expert membership distribution](../../paper/figures/fig4_membership_distribution.png)

The variance ratio compares each observed membership distribution with a Binomial(16, density) independent-mask reference. Values above one indicate a wider distribution with heavier low- and high-membership tails.

Underlying values are in `expert-membership-distribution.csv` and `expert-membership-by-layer.csv`. Standard deviation uses the complete neuron population, not a sample estimate. No neurons, layers, or models were filtered.
