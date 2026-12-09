# TRL 1.9.0 Generation Forensics

## Provenance

The Kaggle run reports TRL `1.9.0`. The Kaggle-installed source path was not
available in the local workspace, so the implementation details below are
based on the official TRL v1.9.0 `trl/trainer/grpo_trainer.py` source. The
runtime path must be printed from Kaggle with `inspect.getfile(GRPOTrainer)`.

## `max_completion_length`

`max_completion_length=256` limits the generated completion-token window and
the tensors passed to the policy/reference log-probability calculation. The
resulting completion tensors are represented with a fixed second dimension up
to 256 after padding. It does not mean every response contains 256 meaningful
tokens.

## EOS and termination

TRL identifies terminated completions by checking the final completion token
against the tokenizer's EOS and padding token IDs. The source logic is:

```python
eos_and_pad = [eos_token_id, pad_token_id]
is_truncated = torch.tensor(
    [ids[-1] not in eos_and_pad for ids in completion_ids]
)
```

The corresponding metric is logged as `completions/clipped_ratio`. The source
also reports mean/min/max lengths for terminated completions separately.

## Meaning of `clipped_ratio`

`clipped_ratio` is the fraction of completion rows whose final token is neither
EOS nor padding. It is therefore a sequence-level termination diagnostic, not
the PPO/GRPO probability-ratio clipping fraction. The latter is exposed by the
loss metrics under `clip_ratio`/related names, depending on the active path.

## Meaning of `completion_mask`

`completion_mask` is a token-level mask aligned with `completion_ids`. A value
of one identifies generated completion positions that participate in loss and
metric reductions; zero identifies padding or otherwise excluded positions.
It has shape `[B, T]`, with `T` normally the padded completion width.

The mask is separate from `clipped_ratio`: a row can have 256 active tokens and
still be classified as truncated if its final token is not EOS or padding.

## A completion that reaches 256 without EOS

Yes. Under the v1.9.0 source logic, a completion that reaches the
`max_completion_length` limit and has no EOS at its final token is classified
as truncated and contributes to `completions/clipped_ratio`. It should not be
described as naturally terminated.

This classification is based on the final token test, not on a separately
logged generation reason. If the final token is padding or EOS, the source does
not classify that row as truncated by this metric.

## Runtime verification command for Kaggle

The following inspection-only command should be run in Kaggle if exact local
source paths and line numbers are required:

```python
import inspect
import trl
from trl import GRPOTrainer

print("TRL version:", trl.__version__)
print("GRPO source:", inspect.getfile(GRPOTrainer))
print(inspect.getsource(GRPOTrainer.training_step))
print(inspect.getsource(GRPOTrainer.compute_loss))
```

No GRPO training is required for this inspection.

