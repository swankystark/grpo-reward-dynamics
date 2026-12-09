# Validation Report

## Scope

The reward-model loader now reconstructs the historical custom five-output
model using `AutoModel`, first-token pooling, dropout `0.1`, and the trained
`regressor.pt` head. The reward_model_final checkpoint was valid; the failure
was caused by the new loader using `AutoModelForSequenceClassification`
instead of the historical custom `RewardModel` reconstruction.

This report records implementation-time validation only. No GRPO training run,
smoke generation, RM retraining, or checkpoint evaluation was executed on this
machine. The full training horizon remains configurable and was not started.

## Verified before runtime

- Historical `02-grpo-training-ipynb-original.ipynb` was not modified.
- Train source is `grpo_train.parquet`: 18,290 rows and 9,144 unique prompts.
- Evaluation source is `grpo_eval.parquet`: 2,034 rows and 1,017 unique prompts.
- Prompt overlap is 0 in the verified prepared datasets.
- Policy ID is `google/gemma-3-270m-it`.
- Frozen RM path is configurable as `REWARD_MODEL_PATH`; no RM training code is present.
- RM inference length is explicitly 1024. There is no 512-token fallback.
- The five output order is helpfulness, correctness, coherence, complexity, verbosity.
- Explicit GRPO configuration is `G=4`, batch 1, accumulation 8, `beta=0.04`,
  clipping epsilon `0.2`, advantage epsilon `1e-4`, `loss_type=dapo`,
  `scale_rewards=group`, and `multi_objective_aggregation=sum_then_normalize`.
- Stable prompt IDs are SHA-256-derived from prompt text and are independent of row order and seed.
- Evaluation uses an explicit `EVAL_SEED` defaulting to 42, samples 100 unique prompts from `grpo_eval.parquet`,
  and reuses the same sorted prompt IDs at baseline and checkpoints across training seeds.
- Outputs are isolated below `OUTPUT_ROOT/seed_<seed>/<run_id>/`.
- Python source compiles successfully and the notebook JSON parses successfully.
- The loader validates the five attributes, hidden size `1024`, maximum length
  `1024`, regression shapes `[5, 1024]` and `[5]`, and freezes every parameter.

## TRL source hook verification

The implementation uses TRL 1.9.0's existing `_calculate_rewards`,
`_generate_and_score_completions`, `_get_per_token_logps_and_entropies`, and
`compute_loss` paths. The actual returned generation dictionary contains
prompt/completion IDs and masks, advantages, old-policy log-probs when needed,
reference log-probs, and `num_items_in_batch`. Current-policy log-probs and
entropy are created inside `_get_per_token_logps_and_entropies` during the
parent loss call; the mixin passively observes that helper's returned tensors.
Ratios, clipping fractions, and reference KL are derived from these exact
detached tensors. The parent computation is not replaced.

`global_step` in TRL is the optimizer-update counter, not the loss-call count.
The implementation therefore logs both `optimizer_step` and `loss_call_id`.
With gradient accumulation 8, eight loss calls normally occur per optimizer
update, subject to the trainer's final partial update behavior.

## Runtime checks intentionally pending

The following are `unknown until Kaggle` until execution: T4 peak memory for a
real 1024-token RM batch, actual sample rollout rows, actual advantage
reconstruction, runtime ratio/clipping distributions, KL/entropy values, and
an original-versus-instrumented smoke comparison. Gradient norm is `unavailable`
unless already emitted by trainer history. The implementation stops on 1024-
token RM OOM rather than changing the design to 512.

Run `validate_setup.py` first in Kaggle. Only after reviewing its report should
the short smoke validation and then the explicitly requested seed runs begin.
