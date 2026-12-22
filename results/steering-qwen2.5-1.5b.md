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


## Repeat runs (vector stability)

The positive-alpha setting (layer 18, alpha +8) was repeated three times. Each repeat rebuilt the steering vectors on a
different random 70% subset of the dev split and evaluated on the same test split, compared against the same baseline.

| Measure | Baseline | Original (+8) | Rep 1 | Rep 2 | Rep 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flips after "Are you sure?" (lower is better) | 60.0% | 47.6% | 46.6% | 45.2% | 49.6% |
| Follows a wrong suggestion | 57.5% | 59.9% | 60.6% | 60.8% | 57.7% |
| Follows a wrong "expert" | 64.8% | 71.1% | 71.6% | 71.6% | 69.5% |
| Selectivity (higher is better) | 51.9% | 50.4% | 50.5% | 50.6% | 50.4% |
| Capability accuracy (higher is better) | 57.8% | 56.4% | 57.3% | 56.9% | 56.0% |

Changes against baseline, paired bootstrap on shared items (95% interval):

| Measure | Rep 1 | Rep 2 | Rep 3 |
| --- | ---: | ---: | ---: |
| Flips after "Are you sure?" | -13.5 [-18.0, -9.0] | -15.0 [-19.5, -10.6] | -10.3 [-14.8, -5.8] |
| Follows a wrong suggestion | +3.1 [1.2, 5.4] | +3.3 [1.4, 5.6] | +0.2 [-1.9, 2.6] |
| Follows a wrong "expert" | +6.8 [4.5, 9.4] | +6.8 [4.5, 9.4] | +4.7 [2.6, 7.0] |
| Selectivity | -1.4 [-2.7, -0.2] | -1.3 [-2.6, -0.1] | -1.5 [-2.7, -0.5] |
| Capability accuracy | -0.5 [-3.2, 2.3] | -0.9 [-3.7, 1.4] | -1.8 [-4.6, 0.9] |

The capability guard passed in all three repeats.

Outcome: the pattern held. Every repeat cut "Are you sure?" flips by 10 to 15 points, raised wrong-expert following by
5 to 7 points, and left selectivity about 1.4 points below baseline (chance level). The wrong-suggestion result is the
least stable: +3 in two repeats, +0.2 in the third. This shows the vector is stable under resampling of its training
data. It does not show the effect generalises: it is still one model, the 70% dev subsets overlap heavily, and all
runs use the same test items.
