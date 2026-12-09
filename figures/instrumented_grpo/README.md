# Instrumented GRPO Experiment

This directory is a new experiment implementation. It does not modify or reuse
the historical notebook, checkpoints, CSV files, or logs.

Run `validate_setup.py` first on Kaggle. It performs data, model, configuration,
and RM-length checks without training. The training entry point is
`run_instrumented_grpo.py`; it defaults to one 1,500-step run and is controlled
by environment variables so seeds and horizons are explicit.

The implementation keeps TRL 1.9.0's GRPO generation, reward aggregation,
advantage calculation, loss, optimizer, scheduler, and checkpoint behavior.
The `InstrumentedGRPOTrainer` only copies already-produced values to CPU and
writes them to Parquet.

The reward model uses the historical custom loading path: `AutoModel` backbone,
first-token pooling, dropout `0.1`, and the trained five-output `regressor.pt`
head described by `reward_head_config.json`. The checkpoint was valid; the
earlier smoke-test failure was caused by an incorrect sequence-classification
loader.
