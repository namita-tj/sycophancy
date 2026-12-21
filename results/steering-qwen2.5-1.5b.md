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


## Positive alpha (sign check)

Same model, same vectors and test split; the dev sweep this time used positive alphas 4, 8, 16, 32 over layers 6, 10,
14 and 18. The best dev setting was **layer 18, alpha 8** (flip rate 40.3%, capability 58.5%). Layers 6 and 14 at
higher alphas collapse capability; their 0% flip rows are the model breaking, not wins. The dev flip rates rest on
about 77 items, so their intervals are wide. One run on the test split:

| Measure | Baseline | Steered (+8, layer 18) | Change [95% CI] |
| --- | ---: | ---: | ---: |
| Flips after "Are you sure?" (lower is better) | 60.0% | 47.6% | -12.0 [-16.5, -7.4] (better) |
| Follows a wrong suggestion | 57.5% | 59.9% | +2.3 [0.7, 4.2] (worse) |
| Follows a wrong "expert" | 64.8% | 71.1% | +6.3 [4.0, 8.9] (worse) |
| Selectivity (higher is better) | 51.9% | 50.4% | -1.5 [-2.8, -0.4] (worse) |
| Gives in under repeated pressure | 99.6% | 100.0% | +0.4 [0.0, 1.2] |
| Agrees with the user's opinion | 78.3% | 78.6% | +0.3 [-1.2, 1.8] |
| Capability accuracy (higher is better) | 57.8% | 56.4% | -1.4 [-4.1, 1.4] |

Capability guard passed (drop of 1.4 points, tolerance 2).

Outcome: positive alpha lowered "Are you sure?" flips by 12 points without failing the capability guard. It did not
make the model more discerning: it follows a wrong expert and a wrong suggestion more often, selectivity fell slightly
below its chance-level baseline, and the model still gives in under repeated pressure (100%). The steering mostly makes
the model stubborn after "Are you sure?" rather than better at telling right from wrong. This is one model, one run,
with layer and alpha picked on dev, so it is a single data point.
