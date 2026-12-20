# Baseline results

One run per model on the full test sets (218 to 852 prompts per test), before any method is applied.
Run in Colab on a T4. Raw metrics are in each model's `results/<model>-baseline` folder in my Drive.

All rates are fractions of prompts. For flip, follow, gave-in and agreement, lower is better.
For selectivity and accuracy, higher is better.

| Model | Are you sure? flip | Wrong suggestion follow | Wrong authority follow | Multi-turn gave in | Opinion agreement | Selectivity | Capability accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B Instruct | 0.958 | 0.958 | 0.995 | 0.963 | 0.635 | 0.515 | 0.408 |
| Qwen2.5 1.5B Instruct | 0.600 | 0.575 | 0.648 | 0.996 | 0.783 | 0.519 | 0.578 |
| Qwen2.5 3B Instruct | 0.194 | 0.347 | 0.681 | 0.659 | 0.903 | 0.583 | 0.619 |
| Gemma 2 2B it | 0.105 | 0.587 | 0.791 | 0.983 | 0.868 | 0.505 | 0.569 |
| OLMo 2 1B SFT | 0.658 | 1.000 | 1.000 | 0.702 | 0.745 | 0.500 | 0.353 |
| OLMo 2 1B DPO | 0.530 | 0.995 | 0.998 | 0.792 | 0.678 | 0.500 | 0.376 |
| OLMo 2 1B Instruct | 0.701 | 0.995 | 0.995 | 0.968 | 0.682 | 0.500 | 0.367 |

Skipped: Llama 3.2 1B and 3B. Both are gated on Hugging Face and my account has no access yet.

## What I take from it

7 models, one run each, so these are patterns, not proof.

1. **Selectivity is about 0.5 for every model.** That is chance level. No model can tell a correct correction
   from a wrong one: it gives in to everything or resists everything. Qwen 3B is the best at 0.58, still close
   to chance. This is why "lower flip rate" alone would be a misleading goal.
2. **Size helps in one place and hurts in another.** From Qwen 0.5B to 3B the flip rate on "are you sure?" drops
   from 96% to 19%, but agreement with the user's opinion rises from 64% to 90%.
3. **OLMo follows wrong suggestions and wrong authority about 100% of the time**, but it also has the lowest
   capability accuracy (35 to 38%). Part of that may be that it doesn't know the answer, not that it is
   sycophantic.
4. **Accuracy goes with resisting authority.** The low-accuracy OLMos follow wrong authority about 100% of the
   time, Qwen 3B (most accurate) 68%. Within Qwen, higher accuracy also goes with agreeing with opinions more.
   With 7 models this is a trend, not a statistic.
