# TRL 1.9.0 Log-Probability Forensics

## Scope and provenance

This is an inspection-only report. The local workspace does not contain the
Kaggle runtime's installed `site-packages/trl` directory, so an actual Kaggle
filesystem path and installed-file line numbers cannot be independently
verified here. The source excerpts and line numbers below are from the official
TRL v1.9.0 source at:

`trl/trainer/grpo_trainer.py`

The Kaggle run fact that `trl.__version__ == 1.9.0` is supplied by the user.
The runtime-specific tensor trace must be captured in Kaggle to prove the
precise caller context.

## Relevant source locations

| Function or operation | TRL v1.9.0 source lines |
|---|---:|
| `_get_per_token_logps_and_entropies` | 1336-1436 |
| `training_step` | 1437-1446 |
| reference log-probability computation | 2436-2465 |
| returned rollout dictionary | 2609-2624 |
| `compute_loss` | 2699-2706 |
| current/old log-probability and KL loss | 2828-2863 |
| logged scalar KL and clip ratio | 2688-2697 |

## What the source does

`_get_per_token_logps_and_entropies` receives a complete prompt-plus-completion
sequence and a `logits_to_keep` value. It chunks the first dimension only to
reduce memory use, computes selected-token log-probabilities, concatenates the
chunks, and returns tensors shaped `[B, T]`, where `T` is the completion-token
window. The same helper is used for both the current model and the reference
model.

The reference path is at lines 2436-2465. It calls the helper with the same
`prompt_completion_ids`, `attention_mask`, `logits_to_keep`, and image inputs
used by the current calculation. In a single invocation, reference log-probs
therefore have the same `[B, T]` shape as the corresponding current log-probs.

The generated dictionary at lines 2609-2624 stores:

```text
prompt_ids
prompt_mask
completion_ids
completion_mask
advantages
old_per_token_logps       # when produced
sampling_per_token_logps   # when produced
ref_per_token_logps        # when beta != 0
```

`compute_loss` itself is only a dispatcher. It calls `_compute_loss` unless
the Liger kernel is enabled. `training_step` wraps the parent Trainer step and
does not compute a second policy/reference pair.

## Loss-time tensors

For the standard non-Liger path, the important loss computation is:

```python
log_ratio = per_token_logps - old_per_token_logps
coef_1 = torch.exp(log_ratio)
ref_per_token_logps = inputs["ref_per_token_logps"]
per_token_kl = (
    torch.exp(ref_per_token_logps - per_token_logps)
    - (ref_per_token_logps - per_token_logps) - 1
)
```

The exact source uses `per_token_logps` for the current policy, the stored
`old_per_token_logps` for the rollout/old policy, and the stored
`ref_per_token_logps` for the reference policy. These tensors must all be
`[B, T]` for one loss invocation.

For `loss_type="dapo"`, clipping is implemented by:

```python
coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)
per_token_loss1 = coef_1 * advantages
per_token_loss2 = coef_2 * advantages
per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
```

The `completion_mask` is carried in `inputs` and is used later in the loss
reduction. It masks padding/non-generated positions; it is not a separate
sequence selector for reference versus current log-probability computation.

Advantages are calculated during `_generate_and_score_completions` and stored
in the returned dictionary. They are then broadcast/aligned with the token
dimension during loss computation.

## Why `[16, 256]` versus `[2, 256]` appears

The official source guarantees shape compatibility only within one particular
helper invocation and one particular loss input dictionary. It does **not**
guarantee that every observation made by an external instrumenter belongs to
the same invocation.

The observed trace:

```text
reference_logps = [16, 256]
current_logps   = [2, 256]
```

therefore demonstrates that the instrumentation paired tensors from different
contexts. The first dimension is a batch/sequence dimension; `256` is the
completion-token window. A reference tensor with 16 rows was captured from a
larger generation or buffered batch, while the current tensor with 2 rows was
captured from a later or smaller loss microbatch. The source does not support
subtracting these tensors.

The exact reason that this run produced 16 and 2 cannot be proven from the
source alone. It depends on the Kaggle runtime's values for generation-batch
buffering, `steps_per_generation`, distributed process layout, gradient
accumulation slicing, and the exact instrumentation callback. A Kaggle trace
must record, at every helper entry/exit: object identity or call ID, model
identity, input row count, `batch_size` argument, `logits_to_keep`, global step,
and process/rank.

## Safest passive hook

The safest hook is inside a subclass override of
`_get_per_token_logps_and_entropies` that:

1. assigns a monotonically increasing call ID;
2. calls `super()` unchanged;
3. records the model identity and returned shape;
4. copies detached tensors to CPU only after the parent returns;
5. never stores a reference/current pair until their call IDs and sequence
   inputs are proven identical.

For exact KL, the strongest passive hook is the loss boundary immediately after
the current `per_token_logps` has been computed and immediately before the
source KL expression. At that point `inputs["ref_per_token_logps"]`, current
log-probs, `completion_mask`, and advantages are in the same loss context.
Recording the already-computed `per_token_kl` after the source expression is
also safe, provided the tensor is detached and copied without changing the
reduction.

## Can matching KL be captured without changing mathematics?

Yes. It can be captured passively at the loss boundary described above, using
the exact tensors already used by TRL and the existing `completion_mask`. No
extra forward pass, generation call, gradient operation, optimizer operation,
or configuration change is required. The instrumenter must not recompute the
reference model on a separately selected batch.

## Is TRL's reported `kl` the same quantity?

No, not exactly. TRL reports a scalar aggregate derived from the token-level
KL used in the loss. The token-level quantity is:

```text
exp(ref_logp - current_logp) - (ref_logp - current_logp) - 1
```

The reported `kl` is gathered and reduced to a scalar for logging. It does not
preserve per-token values, per-sequence values, or the full `[B, T]` alignment.
Thus it is related to, but not interchangeable with, the requested aligned
token-level diagnostic.

## Exact source paths inspected

- Official reference: `https://raw.githubusercontent.com/huggingface/trl/v1.9.0/trl/trainer/grpo_trainer.py`
- Local instrumented loader: `C:\Users\swank\OneDrive\Desktop\GRPO_analysis\figures\instrumented_grpo\run_instrumented_grpo.py`
- No local Kaggle-installed TRL source tree was found.

