# Kaggle Commands

Place this directory in the Kaggle working directory and set the three input
paths if the dataset mount names differ.

```bash
python validate_setup.py
```

The minimal smoke run performs one optimizer step and uses four fixed evaluation
prompts. It still performs the required 1024-token RM feasibility probe.

```bash
SEED=1 MAX_TRAINING_STEPS=1 EVAL_PROMPTS=4 CHECKPOINT_INTERVAL=1 python run_instrumented_grpo.py
```

The later seed-1 launch is explicit and does not run automatically:

```bash
SEED=1 MAX_TRAINING_STEPS=1500 EVAL_PROMPTS=100 CHECKPOINT_INTERVAL=100 python run_instrumented_grpo.py
```

Set `SEED=2` and `SEED=3` only for separate runs after the first run is
validated. Set `EVAL_PROMPTS=100` to preserve the historical checkpoint
evaluation sample size; the default is already 100, not all 1,017 evaluation
prompts.
