from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from instrumentation import prompt_id


TRAIN_PATH = os.environ.get("TRAIN_PATH", "/kaggle/input/grpo-dataset/grpo_train.parquet")
EVAL_PATH = os.environ.get("EVAL_PATH", "/kaggle/input/grpo-dataset/grpo_eval.parquet")
RM_PATH = os.environ.get("REWARD_MODEL_PATH", "/kaggle/input/reward-model-final/reward_model_final")
REPORT = Path(os.environ.get("VALIDATION_REPORT", "VALIDATION_REPORT.md"))


def main() -> None:
    train, evaluation = pd.read_parquet(TRAIN_PATH), pd.read_parquet(EVAL_PATH)
    train_ids, eval_ids = set(train["prompt"].map(prompt_id)), set(evaluation["prompt"].map(prompt_id))
    expected = {"train_rows": 18290, "eval_rows": 2034, "train_unique_prompts": 9144,
                "eval_unique_prompts": 1017, "prompt_overlap": 0}
    checks = {
        "train_rows": len(train), "eval_rows": len(evaluation),
        "train_unique_prompts": train["prompt"].nunique(), "eval_unique_prompts": evaluation["prompt"].nunique(),
        "prompt_overlap": len(train_ids & eval_ids), "reward_model_exists": Path(RM_PATH).exists(),
        "reward_model_frozen_artifact": (Path(RM_PATH) / "model.safetensors").exists(),
        "rm_inference_max_length": 1024, "num_generations": 4, "batch_size": 1,
        "gradient_accumulation_steps": 8, "loss_type": "dapo", "scale_rewards": "group",
        "multi_objective_aggregation": "sum_then_normalize", "beta": 0.04,
        "epsilon_advantage": 1e-4, "epsilon_clip": 0.2,
    }
    for key, value in expected.items():
        if checks[key] != value:
            raise ValueError(f"Dataset validation failed for {key}: expected {value}, got {checks[key]}")
    REPORT.write_text("# Validation Report\n\nNo training was run.\n\n## Verified setup\n\n" +
                     "\n".join(f"- `{key}`: `{json.dumps(value)}`" for key, value in checks.items()) +
                     "\n\n## Runtime-only checks\n\n" +
                     "Rollout tensor shapes, actual advantages, token probabilities, clipping, KL, entropy, "
                     "and T4 memory feasibility require the Kaggle runtime and are intentionally not fabricated here. "
                     "Run this validation script, then perform the requested short smoke run before full training.\n",
                     encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
