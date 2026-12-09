# Output Schemas

`rollout_completions.parquet` contains one row for each actual training
completion. It includes run and seed identity, stable `prompt_id`, group and
completion IDs, prompt/completion text and lengths, EOS/truncation/duplicate
flags, the five raw reward columns, scalar reward, exact group normalization
fields, advantage, rank, group validity/diversity fields, reward-vector norm,
and cross-dimension dispersion.

`step_metrics.parquet` contains one row per call to the parent loss method. It
includes `loss_call_id`, `microbatch_id`, and the expected `optimizer_step`
separately. With accumulation 8, eight loss calls normally contribute to one
optimizer update. It also includes epoch, loss, learning rate, any exposed
gradient norm, reward and advantage aggregates, per-dimension means and
variances, group zero-variance fraction, length and duplicate rates, and JSON
compact summaries for old-policy, reference-policy, current-policy, entropy,
ratio, and reference-KL tensors.

`checkpoint_evaluation.parquet` contains the step-0 `baseline` and one row per
prompt at each saved checkpoint. It includes stable evaluation prompt IDs,
generated responses, response lengths, all five RM scores, and scalar reward.

`run_metadata.json` records the run identity, source data counts and overlap,
model/RM provenance, package and device versions, all fixed hyperparameters,
the 1024-token feasibility result, checkpoint interval, and instrumentation
schema version.

Directly available from TRL at the implemented hooks are the gathered raw
reward tensor, rollout IDs/masks, actual advantages, old-policy log-probs when
present, reference log-probs, current-policy log-probs, entropy, and loss.
Ratios, clipping fractions, and reference KL are passively derived from those
detached tensors using the configured TRL thresholds. Gradient norm is recorded
only when already present in trainer history; otherwise it is unavailable.
