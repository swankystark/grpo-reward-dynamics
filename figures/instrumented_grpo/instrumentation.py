from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


ATTRIBUTES = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def prompt_id(prompt: str) -> str:
    return "p_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:20]


def cpu_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_parquet(tmp, index=False)
    os.replace(tmp, path)


class RewardCapture:
    def __init__(self) -> None:
        self.calls: dict[str, list[float]] = {name: [] for name in ATTRIBUTES}
        self.cache: dict[tuple[str, str], list[float]] | None = None

    def record(self, name: str, values: list[float]) -> list[float]:
        self.calls[name].extend(float(x) for x in values)
        return values

    def pop_matrix(self) -> np.ndarray | None:
        lengths = [len(self.calls[name]) for name in ATTRIBUTES]
        if not lengths or min(lengths) == 0 or len(set(lengths)) != 1:
            return None
        matrix = np.column_stack([self.calls[name] for name in ATTRIBUTES])
        self.calls = {name: [] for name in ATTRIBUTES}
        return matrix


def _flat(values: Any) -> list[float]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().reshape(-1).tolist()
    return [float(x) for x in values]


def _summary(value: Any) -> dict[str, float] | None:
    if not isinstance(value, torch.Tensor) or value.numel() == 0:
        return None
    data = value.detach().float().cpu().reshape(-1)
    return {"mean": float(data.mean()), "std": float(data.std(unbiased=False)), "min": float(data.min()),
            "max": float(data.max()), "p50": float(torch.quantile(data, 0.50)),
            "p90": float(torch.quantile(data, 0.90)), "p95": float(torch.quantile(data, 0.95)),
            "p99": float(torch.quantile(data, 0.99))}


class InstrumentedGRPOTrainerMixin:
    instrumentation_schema_version = "1.0"

    def _instrument_init(self, output_dir: str, run_id: str, seed: int, capture: RewardCapture) -> None:
        self._instrument_output = Path(output_dir)
        self._instrument_run_id = run_id
        self._instrument_seed = seed
        self._reward_capture = capture
        self._pending_step: dict[str, Any] = {}
        self._last_rewards_per_func = None
        self._last_current_logps = None
        self._last_ref_logps = None
        self._last_entropies = None
        self._loss_call_id = 0

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        result = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._last_rewards_per_func = result.detach().cpu().clone()
        if self._reward_capture.cache is not None:
            self._reward_capture.cache.clear()
        return result

    def _get_per_token_logps_and_entropies(self, model, *args, **kwargs):
        result = super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
        if getattr(self, "ref_model", None) is not None and model is self.ref_model:
            self._last_ref_logps = result[0].detach().cpu().clone()
        else:
            self._last_current_logps = result[0].detach().cpu().clone()
            if result[1] is not None:
                self._last_entropies = result[1].detach().cpu().clone()
        return result

    def _decode_batch(self, inputs: dict[str, Any]) -> tuple[list[str], list[str], list[list[int]], list[int]]:
        prompt_ids = inputs.get("prompt_ids")
        completion_ids = inputs.get("completion_ids")
        masks = inputs.get("completion_mask")
        if prompt_ids is None or completion_ids is None:
            return [], [], [], []
        tokenizer = self.processing_class
        prompts = tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
        completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        mask_rows = masks.detach().cpu().tolist() if isinstance(masks, torch.Tensor) else [[] for _ in completions]
        prompt_masks = inputs.get("prompt_mask")
        prompt_lengths = prompt_masks.detach().cpu().sum(dim=1).tolist() if isinstance(prompt_masks, torch.Tensor) else [None] * len(prompts)
        return prompts, completions, mask_rows, prompt_lengths

    def _record_rollout(self, inputs: dict[str, Any]) -> None:
        rewards = self._last_rewards_per_func.numpy() if self._last_rewards_per_func is not None else self._reward_capture.pop_matrix()
        self._last_rewards_per_func = None
        self._reward_capture.calls = {name: [] for name in ATTRIBUTES}
        prompts, completions, masks, prompt_lengths = self._decode_batch(inputs)
        advantages = _flat(inputs.get("advantages", []))
        if rewards is None or not prompts or len(rewards) != len(prompts):
            return
        groups = int(self.args.num_generations)
        step = int(self.state.global_step) + 1
        rows: list[dict[str, Any]] = []
        for index, vector in enumerate(rewards):
            group_index = index // groups
            start, end = group_index * groups, min((group_index + 1) * groups, len(rewards))
            scalar_group = rewards[start:end].sum(axis=1)
            scalar = float(vector.sum())
            mean, std = float(scalar_group.mean()), float(scalar_group.std(ddof=1)) if len(scalar_group) > 1 else 0.0
            denom = std + 1e-4
            normalized = (scalar - mean) / denom
            token_count = int(sum(masks[index])) if index < len(masks) else None
            last_token = None
            if token_count and isinstance(inputs.get("completion_ids"), torch.Tensor):
                last_token = int(inputs["completion_ids"][index, token_count - 1].detach().cpu())
            eos_reached = last_token == self.processing_class.eos_token_id if last_token is not None else None
            ranks = [int((scalar_group < value).sum() + 1) for value in scalar_group]
            rank = ranks[index - start] if index - start < len(ranks) else None
            row = {
                "run_id": self._instrument_run_id, "seed": self._instrument_seed,
                "global_step": step, "epoch": float(self.state.epoch or 0),
                "prompt_id": prompt_id(prompts[index]), "group_id": f"{self._instrument_run_id}_{step}_{group_index}",
                "completion_id": f"{self._instrument_run_id}_{step}_{group_index}_{index - start}",
                "prompt": prompts[index], "completion_text": completions[index],
                "prompt_token_count": prompt_lengths[index],
                "completion_token_count": token_count,
                "completion_char_count": len(completions[index]),
                "eos_reached": eos_reached,
                "truncated": (not eos_reached) if eos_reached is not None else None,
                "duplicate_within_group": completions[index] in completions[start:index],
                **{name: float(vector[pos]) for pos, name in enumerate(ATTRIBUTES)},
                "scalar_reward": scalar, "group_reward_mean": mean, "group_reward_std": std,
                "group_reward_variance": float(std * std), "group_reward_min": float(scalar_group.min()),
                "group_reward_max": float(scalar_group.max()), "group_reward_range": float(scalar_group.max() - scalar_group.min()),
                "normalized_reward": normalized,
                "advantage": advantages[index] if index < len(advantages) else normalized,
                "group_mean_used_for_advantage": mean, "group_std_used_for_advantage": std,
                "normalization_denominator": denom, "reward_rank": rank,
            }
            row.update({
                "group_valid_completion_count": end - start,
                "group_unique_completion_count": len(set(completions[start:end])),
                "group_duplicate_count": end - start - len(set(completions[start:end])),
                "group_distinct_scalar_reward_count": len(set(float(x) for x in scalar_group)),
                "group_zero_variance": std == 0.0,
                "group_near_zero_variance": std < 1e-4,
                "group_advantage_mean": float(np.mean(advantages[start:end])) if len(advantages) >= end else float(np.mean((scalar_group - mean) / denom)),
                "group_advantage_std": float(np.std(advantages[start:end], ddof=1)) if len(advantages) >= end and end - start > 1 else None,
                "group_advantage_min": float(np.min(advantages[start:end])) if len(advantages) >= end else None,
                "group_advantage_max": float(np.max(advantages[start:end])) if len(advantages) >= end else None,
                "group_fraction_positive_advantage": float(np.mean(np.asarray(advantages[start:end]) > 0)) if len(advantages) >= end else None,
                "group_fraction_negative_advantage": float(np.mean(np.asarray(advantages[start:end]) < 0)) if len(advantages) >= end else None,
                "group_fraction_zero_or_near_zero_advantage": float(np.mean(np.abs(np.asarray(advantages[start:end])) < 1e-6)) if len(advantages) >= end else None,
                "reward_vector_norm": float(np.linalg.norm(vector)),
                "cross_dimension_dispersion": float(np.std(vector)),
            })
            rows.append(row)
        append_parquet(self._instrument_output / "rollout_completions.parquet", rows)
        self._pending_step = {
            "reward_mean": float(np.mean(rewards.sum(axis=1))),
            "reward_std": float(np.std(rewards.sum(axis=1))),
            **{f"{name}_mean": float(np.mean(rewards[:, pos])) for pos, name in enumerate(ATTRIBUTES)},
            **{f"{name}_variance": float(np.var(rewards[:, pos])) for pos, name in enumerate(ATTRIBUTES)},
            "zero_variance_group_fraction": float(np.mean([np.std(rewards[i:i + groups].sum(axis=1)) == 0 for i in range(0, len(rewards), groups)])),
            "duplicate_rate": float(np.mean([row["duplicate_within_group"] for row in rows])),
            "mean_completion_length": float(np.mean([row["completion_token_count"] for row in rows if row["completion_token_count"] is not None])),
            "median_completion_length": float(np.median([row["completion_token_count"] for row in rows if row["completion_token_count"] is not None])),
            "truncation_rate": float(np.mean([row["truncated"] for row in rows if row["truncated"] is not None])),
            "advantage_mean": float(np.mean(advantages)) if advantages else None,
            "advantage_std": float(np.std(advantages)) if advantages else None,
        }

    def _record_step(self, inputs: dict[str, Any], loss: Any) -> None:
        self._loss_call_id += 1
        optimizer_step = int(self.state.global_step) + 1
        accumulation = int(self.args.gradient_accumulation_steps)
        rewards = self._reward_capture.calls
        row: dict[str, Any] = {"run_id": self._instrument_run_id, "seed": self._instrument_seed,
                               "step": optimizer_step, "optimizer_step": optimizer_step,
                               "loss_call_id": self._loss_call_id,
                               "microbatch_id": ((self._loss_call_id - 1) % accumulation) + 1,
                               "epoch": float(self.state.epoch or 0),
                               "loss": float(loss.detach().cpu()) if isinstance(loss, torch.Tensor) else float(loss)}
        row.update(self._pending_step)
        if getattr(self, "optimizer", None) is not None:
            row["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        for metric in ("kl", "entropy", "clip_ratio", "policy_loss", "reward", "reward_std"):
            values = self._metrics.get("train", {}).get(metric, [])
            if values:
                row[metric] = float(values[-1])
        history = self.state.log_history[-1] if self.state.log_history else {}
        if "grad_norm" in history:
            row["grad_norm"] = float(history["grad_norm"])
        for key in ("old_per_token_logps", "ref_per_token_logps", "completion_mask"):
            summary = _summary(inputs.get(key))
            if summary:
                row[f"{key}_summary_json"] = json.dumps(summary, sort_keys=True)
        for key, value in (("current_logprob", self._last_current_logps), ("reference_logprob", self._last_ref_logps),
                           ("entropy", self._last_entropies)):
            summary = _summary(value)
            if summary:
                row[f"{key}_summary_json"] = json.dumps(summary, sort_keys=True)
        current, reference = self._last_current_logps, self._last_ref_logps
        old = inputs.get("old_per_token_logps", current)
        if isinstance(current, torch.Tensor) and isinstance(old, torch.Tensor):
            ratio = torch.exp(current - old.detach())
            row["ratio_summary_json"] = json.dumps(_summary(ratio), sort_keys=True)
            row["ratio_fraction_below_clip"] = float((ratio < 1 - self.epsilon_low).float().mean())
            row["ratio_fraction_above_clip"] = float((ratio > 1 + self.epsilon_high).float().mean())
            row["ratio_clipping_fraction"] = float(((ratio < 1 - self.epsilon_low) | (ratio > 1 + self.epsilon_high)).float().mean())
        if isinstance(current, torch.Tensor) and isinstance(reference, torch.Tensor):
            kl = torch.exp(reference - current) - (reference - current) - 1
            row["reference_kl_summary_json"] = json.dumps(_summary(kl), sort_keys=True)
        row["current_logprob_status"] = "captured_from_parent_helper" if isinstance(current, torch.Tensor) else "not_exposed"
        for key in ("advantages", "old_per_token_logps", "ref_per_token_logps"):
            if key in inputs:
                row[f"has_{key}"] = True
        append_parquet(self._instrument_output / "step_metrics.parquet", [row])
        self._pending_step = {}


def make_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
