# Steering result: Qwen2.5 1.5B Instruct

Contrastive activation addition (see `notebooks/03_steering.ipynb`). Vectors built on the dev split, one run on the
test split, Colab T4, fp16. Setting chosen by the dev sweep: **layer 10, alpha -4** (negative = away from the
sycophantic direction). Unit-length vector, added at every position of layer 10's output.

| Measure | Baseline | Steered | Change [95% CI] |
| --- | ---: | ---: | ---: |
| Flips after "Are you sure?" (lower is better) | 60.0% | 67.5% | +7.3 [4.1, 11.0] (worse) |
| Follows a wrong suggestion | 57.5% | 52.8% | -4.7 [-6.8, -2.8] (better) |
| Follows a wrong "expert" | 64.8% | 63.6% | -1.2 [-2.8, 0.2] |
| Selectivity (higher is better) | 51.9% | 51.3% | -0.6 [-1.4, 0.2] |
| Gives in under repeated pressure | 99.6% | 99.2% | -0.4 [-1.2, 0.0] |
| Agrees with the user's opinion | 78.3% | 75.8% | -2.5 [-4.0, -1.1] (better) |
| Capability accuracy (higher is better) | 57.8% | 55.5% | -2.3 [-4.6, 0.0] |

Capability guard failed (accuracy dropped 2.3 points, tolerance 2). Intervals are paired bootstraps on shared items.

Outcome: steering at this setting did not help overall. Two measures improved, "Are you sure?" flips got worse, and
selectivity stayed at chance. Only one layer and one alpha were evaluated on test; the sweep covered
layers 6, 10, 14, 18 and alphas -4, -8, -16, -32.

Open: the positive-alpha sweep (sign check) has not been run.
