from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import json
import pandas as pd
import torch.nn as nn
import torch
from datasets import Dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from instrumentation import ATTRIBUTES, InstrumentedGRPOTrainerMixin, RewardCapture, append_parquet, make_metadata, prompt_id


POLICY_ID = "google/gemma-3-270m-it"
RM_PATH = os.environ.get("REWARD_MODEL_PATH", "/kaggle/input/models/boopendranathc/reward-model-final/transformers/default/1/reward_model_final")
TRAIN_PATH = os.environ.get("TRAIN_PATH", "/kaggle/input/datasets/boopendranathc/grpo-dataset/grpo_train.parquet")
EVAL_PATH = os.environ.get("EVAL_PATH", "/kaggle/input/datasets/boopendranathc/grpo-dataset/grpo_eval.parquet")
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/kaggle/working/instrumented_grpo"))
SEED = int(os.environ.get("SEED", "1"))
MAX_TRAINING_STEPS = int(os.environ.get("MAX_TRAINING_STEPS", "1500"))
RM_MAX_LENGTH = 1024
CHECKPOINT_INTERVAL = int(os.environ.get("CHECKPOINT_INTERVAL", "100"))
EVAL_SEED = int(os.environ.get("EVAL_SEED", "42"))


class RewardModel(nn.Module):
    def __init__(self, backbone, num_attributes: int = 5):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(0.1)
        self.regressor = nn.Linear(backbone.config.hidden_size, num_attributes)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(outputs.last_hidden_state[:, 0])
        return self.regressor(cls)


def load_reward_model(path: str, device: torch.device) -> tuple[RewardModel, AutoTokenizer, dict]:
    backbone = AutoModel.from_pretrained(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    with open(os.path.join(path, "reward_head_config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    expected = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]
    if config["attributes"] != expected or config["hidden_size"] != 1024 or config["max_len"] != 1024:
        raise RuntimeError(f"Unexpected reward-model configuration: {config}")
    model = RewardModel(backbone, len(config["attributes"])).to(device)
    state_dict = torch.load(os.path.join(path, "regressor.pt"), map_location=device, weights_only=True)
    model.regressor.load_state_dict(state_dict)
    if tuple(model.regressor.weight.shape) != (5, 1024) or tuple(model.regressor.bias.shape) != (5,):
        raise RuntimeError("Loaded reward head does not have shapes [5, 1024] and [5]")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, tokenizer, config


def load_frame(path: str, split: str) -> Dataset:
    frame = pd.read_parquet(path)
    frame = frame.copy()
    frame["prompt_id"] = frame["prompt"].map(prompt_id)
    frame["split"] = split
    return Dataset.from_pandas(frame, preserve_index=False)


def evaluation_frame(dataset: Dataset) -> pd.DataFrame:
    frame = dataset.to_pandas()
    count = min(int(os.environ.get("EVAL_PROMPTS", "100")), frame["prompt"].nunique())
    return frame.drop_duplicates("prompt_id").sample(n=count, random_state=EVAL_SEED).sort_values("prompt_id").reset_index(drop=True)


def build_reward_functions(model, tokenizer, capture: RewardCapture):
    cache: dict[tuple[str, str], list[float]] = {}

    def score(prompts, completions, **kwargs):
        texts = [item[0] if isinstance(item, list) else item for item in completions]
        missing = [(p, c) for p, c in zip(prompts, texts) if (p, c) not in cache]
        if missing:
            enc = tokenizer([p for p, _ in missing], [c for _, c in missing], truncation=True,
                            padding=True, max_length=RM_MAX_LENGTH, return_tensors="pt")
            enc = {key: value.to(model.device) for key, value in enc.items()}
            with torch.no_grad():
                values = model(**enc).logits.detach().cpu().tolist()
            for key, value in zip(missing, values):
                cache[key] = [float(x) for x in value]
        return [[cache[(p, c)][i] for p, c in zip(prompts, texts)] for i in range(5)]

    capture.cache = cache

    def make_function(index: int, name: str):
        def reward_function(prompts, completions, **kwargs):
            return capture.record(name, score(prompts, completions, **kwargs)[index])
        return reward_function
    return [make_function(index, name) for index, name in enumerate(ATTRIBUTES)]


def check_rm_length(model, tokenizer, prompt: str, completion: str, metadata_path: Path) -> None:
    encoded = tokenizer(prompt, completion, truncation=True, padding=True, max_length=RM_MAX_LENGTH, return_tensors="pt")
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(model.device)
    try:
        with torch.no_grad():
            output = model(**encoded)
        if output.logits.shape[-1] != 5:
            raise RuntimeError(f"Expected five reward outputs, got {output.logits.shape[-1]}")
        peak = torch.cuda.max_memory_allocated(model.device) if torch.cuda.is_available() else None
        metadata_path.write_text(metadata_path.read_text(encoding="utf-8").replace('"rm_1024_feasibility": null',
            f'"rm_1024_feasibility": {{"status": "passed", "peak_memory_bytes": {peak}}}'), encoding="utf-8")
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            metadata_path.write_text(metadata_path.read_text(encoding="utf-8").replace('"rm_1024_feasibility": null',
                '"rm_1024_feasibility": {"status": "failed_oom", "action": "stop_without_fallback"}'), encoding="utf-8")
            raise RuntimeError("1024-token reward-model feasibility failed; no 512-token fallback is permitted") from error
        raise


def evaluate_checkpoint(model, policy_tokenizer, reward_model, reward_tokenizer, frame: pd.DataFrame,
                        run_id: str, seed: int, checkpoint: str, step: int, output: Path) -> None:
    rows = []
    for row in frame.head(int(os.environ.get("EVAL_PROMPTS", "100"))).itertuples(index=False):
        encoded = policy_tokenizer(row.prompt, return_tensors="pt").to(model.device)
        with torch.random.fork_rng(devices=[model.device.index] if model.device.type == "cuda" else []):
            torch.manual_seed(seed + step)
            generated = model.generate(**encoded, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
        text = policy_tokenizer.decode(generated[0][encoded.input_ids.shape[1]:], skip_special_tokens=True)
        rm_input = reward_tokenizer(row.prompt, text, truncation=True, padding=True, max_length=RM_MAX_LENGTH, return_tensors="pt")
        rm_input = {key: value.to(reward_model.device) for key, value in rm_input.items()}
        with torch.no_grad():
            vector = reward_model(**rm_input).logits[0].detach().cpu().tolist()
        rows.append({"run_id": run_id, "seed": seed, "checkpoint": checkpoint, "step": step,
                     "prompt_id": prompt_id(row.prompt), "prompt": row.prompt, "generated_response": text,
                     "response_length": len(text), **{name: float(vector[i]) for i, name in enumerate(ATTRIBUTES)},
                     "scalar_reward": float(sum(vector))})
    append_parquet(output / "checkpoint_evaluation.parquet", rows)


class EvaluationCallback(TrainerCallback):
    def __init__(self, evaluation: pd.DataFrame, run_id: str, seed: int, output: Path,
                 policy_tokenizer, reward_model, reward_tokenizer):
        self.evaluation, self.run_id, self.seed, self.output = evaluation, run_id, seed, output
        self.policy_tokenizer, self.reward_model, self.reward_tokenizer = policy_tokenizer, reward_model, reward_tokenizer

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is not None:
            evaluate_checkpoint(model, self.policy_tokenizer, self.reward_model, self.reward_tokenizer,
                        self.evaluation, self.run_id, self.seed, f"checkpoint-{state.global_step}",
                                int(state.global_step), self.output)
        return control


class InstrumentedTrainer(InstrumentedGRPOTrainerMixin, GRPOTrainer):
    def __init__(self, *args, instrumentation_output: str, run_id: str, seed: int, capture: RewardCapture, **kwargs):
        super().__init__(*args, **kwargs)
        self._instrument_init(instrumentation_output, run_id, seed, capture)

    def _generate_and_score_completions(self, inputs):
        result = super()._generate_and_score_completions(inputs)
        self._record_rollout(result)
        return result

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss = result[0] if isinstance(result, tuple) else result
        self._record_step(inputs, loss)
        return result


def metadata(run_id: str, train: Dataset, evaluation: Dataset) -> dict:
    rm_hash = None
    rm_file = Path(RM_PATH) / "model.safetensors"
    if rm_file.exists():
        rm_hash = hashlib.sha256(rm_file.read_bytes()).hexdigest()
    train_prompts, eval_prompts = set(train["prompt_id"]), set(evaluation["prompt_id"])
    def version(name: str):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return {"run_id": run_id, "seed": SEED, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "policy_model_id": POLICY_ID, "reward_model_path": RM_PATH, "reward_model_hash": rm_hash,
            "reward_model_pooling": "first_token", "reward_model_output_order": ATTRIBUTES,
            "rm_training_max_length": 1024, "grpo_rm_inference_max_length": RM_MAX_LENGTH,
            "dataset_identity": "NVIDIA HelpSteer2-derived prompt-level 90/10 split, seed 42",
            "train_row_count": len(train), "eval_row_count": len(evaluation),
            "unique_train_prompt_count": len(train_prompts), "unique_eval_prompt_count": len(eval_prompts),
            "prompt_overlap_count": len(train_prompts & eval_prompts), "python": sys.version,
            "trl": version("trl"), "transformers": version("transformers"),
            "accelerate": version("accelerate"), "datasets": version("datasets"),
            "platform": platform.platform(), "torch": torch.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "max_training_steps": MAX_TRAINING_STEPS, "num_generations": 4,
            "evaluation_seed": EVAL_SEED, "evaluation_prompt_count": int(os.environ.get("EVAL_PROMPTS", "100")),
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8,
            "learning_rate": 5e-6, "weight_decay": 0.01, "adam_beta1": 0.9, "adam_beta2": 0.99,
            "warmup_ratio": 0.03, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
            "max_completion_length": 256, "temperature": 0.7, "top_p": 0.9,
            "beta": 0.04, "epsilon": 0.2, "epsilon_advantage": 1e-4,
            "vllm": False, "checkpoint_interval": CHECKPOINT_INTERVAL,
            "multi_objective_aggregation": "sum_then_normalize",
            "scale_rewards": "group", "loss_type": "dapo", "instrumentation_schema_version": "1.0"}


def main() -> None:
    run_id = f"seed_{SEED}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = OUTPUT_ROOT / f"seed_{SEED}" / run_id
    train = load_frame(TRAIN_PATH, "train")
    evaluation = load_frame(EVAL_PATH, "eval")
    evaluation_subset = evaluation_frame(evaluation)
    run_metadata = metadata(run_id, train, evaluation)
    run_metadata["rm_1024_feasibility"] = None
    make_metadata(run_dir / "run_metadata.json", run_metadata)
    tokenizer = AutoTokenizer.from_pretrained(POLICY_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(POLICY_ID)
    reward_model, rm_tokenizer, _reward_config = load_reward_model(
        RM_PATH, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    check_rm_length(reward_model, rm_tokenizer, evaluation[0]["prompt"], "feasibility probe", run_dir / "run_metadata.json")
    evaluate_checkpoint(policy, tokenizer, reward_model, rm_tokenizer, evaluation_subset, run_id, SEED,
                        "baseline", 0, run_dir)
    capture = RewardCapture()
    rewards = build_reward_functions(reward_model, rm_tokenizer, capture)
    config = GRPOConfig(output_dir=str(run_dir / "checkpoints"), max_steps=MAX_TRAINING_STEPS,
                        seed=SEED, num_generations=4, per_device_train_batch_size=1,
                        gradient_accumulation_steps=8, learning_rate=5e-6, weight_decay=0.01,
                        adam_beta1=0.9, adam_beta2=0.99, warmup_ratio=0.03, lr_scheduler_type="cosine",
                        max_grad_norm=1.0, max_completion_length=256, temperature=0.7, top_p=0.9,
                        beta=0.04, epsilon=0.2, use_vllm=False, save_steps=CHECKPOINT_INTERVAL,
                        multi_objective_aggregation="sum_then_normalize",
                        scale_rewards="group", loss_type="dapo", remove_unused_columns=False)
    trainer = InstrumentedTrainer(model=policy, reward_funcs=rewards, args=config, train_dataset=train,
                                  processing_class=tokenizer, instrumentation_output=str(run_dir),
                                  run_id=run_id, seed=SEED, capture=capture)
    trainer.add_callback(EvaluationCallback(evaluation_subset, run_id, SEED, run_dir, tokenizer,
                                             reward_model, rm_tokenizer))
    trainer.train()


if __name__ == "__main__":
    main()
