# Changelog

## New instrumented experiment

- Corrected the reward-model loader after the Kaggle smoke-test failure. The
  checkpoint was valid; the failure came from using `AutoModelForSequenceClassification`
  instead of reconstructing the historical custom `RewardModel` from
  `model.safetensors`, `regressor.pt`, and `reward_head_config.json`.
- Updated the default Kaggle paths for the uploaded reward model and GRPO
  train/evaluation Parquet datasets.

- Historical `02-grpo-training-ipynb-original.ipynb` is not modified.
- A separate Kaggle-oriented implementation is provided in this directory.
- The frozen `reward_model_final` is loaded only for inference; no RM training is performed.
- RM inference uses the required 1024-token limit instead of the historical 512-token limit.
- Stable SHA-256 prompt IDs are used across splits and seeds.
- Rollout rows and step rows are written to append-safe Parquet files.
- Explicit TRL settings are recorded and passed: `loss_type=dapo`, `scale_rewards=group`,
  `multi_objective_aggregation=sum_then_normalize`, `num_generations=4`, beta `0.04`,
  clipping epsilon `0.2`, and advantage epsilon `1e-4`.
- The subclass observes generated inputs and returned advantages without extra generation,
  forward passes, backward passes, or tensor mutation.

## Limitations

- TRL 1.9.0 returns old/reference log-probabilities in the generation dictionary, while
  current log-probabilities and entropy are returned by the loss helper. The mixin observes
  those exact helper outputs. Ratios, clipping fractions, and reference KL are passive
  derivations from detached tensors; gradient norm remains unavailable unless trainer history
  already contains it.
- Step records distinguish `loss_call_id`, `microbatch_id`, and `optimizer_step`.
- Evaluation samples 100 unique evaluation prompts using fixed `EVAL_SEED=42`, so IDs are
  comparable across training seeds.
- T4 1024-token feasibility and actual rollout/advantage schema must be checked in Kaggle.
- A runtime smoke run is deliberately deferred; no 1,500-step training has been started.
