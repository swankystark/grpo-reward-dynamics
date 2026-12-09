# Algorithm-Discovery Instrumentation Specification
## GRPO thesis rerun — canonical instrumentation requirements

### Purpose

This specification defines what the new, fully instrumented GRPO runs should capture so that the experiment can do more than reproduce descriptive reward curves.

The objective is to make it possible to investigate **mechanisms in the transformation**

`multi-dimensional reward → group normalization/scalarization → advantage → policy update`

and, if the data reveal a reproducible failure mode, use that mechanism as evidence for a possible algorithmic modification.

This specification is derived from:
- the existing GRPO/thesis experiment plan,
- the limitations identified for Experiment A,
- the thesis research questions,
- the supplied Elicit algorithm-change paper map.

The paper map specifically identifies multi-reward normalization collapse, coarse token credit assignment, gradient sparsity/rank collapse, normalization/KL effects, reward-model uncertainty, rubric reward hacking, length/verbosity confounding, advantage-sign robustness, reward clustering, fixed group-size inefficiency, reward-variance effects, token/sequence aggregation, and related mechanisms as potentially relevant directions. fileciteturn5file0L10-L30

---

# 1. Design principle

Do NOT interpret this as “log every tensor.”

Instead:

1. Log the minimum raw information needed to reconstruct important analyses.
2. Prefer raw quantities over irreversible aggregates.
3. Preserve the exact quantities actually used by GRPO.
4. Keep prompt/group/completion/checkpoint identifiers so quantities can be joined later.
5. Add token-level information only where it is technically feasible and useful.
6. Separate essential instrumentation from high-value and optional instrumentation.
7. Never change the training objective merely to make instrumentation possible.

The training algorithm for the main rerun should remain standard GRPO unless a separate controlled algorithm experiment is explicitly created later.

---

# 2. Instrumentation hierarchy

## Tier A — REQUIRED

These are mandatory for the three new fully instrumented runs.

### A1. Run metadata

Record once per run:

- run ID
- seed
- policy model ID
- reward-model ID/checkpoint
- dataset identifiers
- train/eval split identifiers
- code/version identifier where practical
- GRPO implementation/library version where practical
- device/environment information where useful
- timestamp
- all GRPO hyperparameters
- generation parameters
- checkpoint interval
- maximum completion length

Purpose:
- exact reproducibility
- cross-seed comparability
- distinguishing code/config changes from stochastic variation.

---

## A2. Prompt-level identifiers and metadata

For every prompt used in rollout/evaluation:

- persistent `prompt_id`
- dataset split
- prompt text or stable reference
- prompt token length
- prompt character length where useful
- training/evaluation designation

If prompt category/domain metadata already exists in the dataset, preserve it.

Do not invent new semantic labels unless a separate analysis defines them.

Purpose:
- prompt-level trajectories
- difficulty/heterogeneity analysis
- early-to-late prediction
- reproducible train/eval comparisons.

---

# 3. Group-level GRPO instrumentation — REQUIRED

This is one of the highest-priority areas.

For every GRPO rollout group:

- `run_id`
- `seed`
- `global_step`
- `checkpoint`
- `prompt_id`
- `group_id`
- group size `G`
- number of valid completions
- group reward mean
- group reward standard deviation
- group reward variance
- group reward minimum
- group reward maximum
- group reward range
- number of unique completions
- duplicate count/rate
- number of distinct scalar reward values
- zero/near-zero reward-variance indicator

### Advantage statistics

Record the quantities used to construct GRPO advantages:

- group mean used for baseline
- group standard deviation used for normalization
- normalization denominator / epsilon if applicable
- normalized reward
- advantage
- advantage mean
- advantage standard deviation
- advantage min/max
- fraction positive
- fraction negative
- fraction zero/near-zero

CRITICAL:
If the implementation performs any transformation before the final advantage, retain the intermediate quantities rather than only the final advantage.

Purpose:
- detect advantage collapse
- detect zero-variance groups
- study reward variance as a learning-signal resource
- investigate group-size/difficulty effects
- reconstruct normalization behavior.

The supplied paper map explicitly identifies multi-reward normalization collapse and reward-clustered/low-information groups as high-priority algorithmic mechanisms. fileciteturn5file0L11-L13 fileciteturn5file0L20-L24

---

# 4. Completion-level instrumentation — REQUIRED

For every sampled completion:

- `run_id`
- `seed`
- `global_step`
- `checkpoint`
- `prompt_id`
- `group_id`
- `completion_id`
- generated response
- completion token count
- completion character count if cheap
- EOS status
- truncation status
- duplicate-within-group indicator
- scalar reward
- advantage
- reward rank within group

Store the raw generated response because later qualitative analysis may be needed to understand surprising quantitative findings.

Purpose:
- reconstruct group-relative learning signals
- identify prompt-specific behavior
- detect reward clustering
- analyze length/truncation
- inspect examples behind anomalous dynamics.

---

# 5. Five-dimensional reward instrumentation — REQUIRED

For every completion, retain the raw five reward outputs:

- helpfulness
- correctness
- coherence
- complexity
- verbosity

Do NOT store only their mean.

Also retain, where the current implementation already computes them or where cheap to derive:

- dimension rank within group
- per-dimension group mean
- per-dimension group standard deviation
- per-dimension normalized value
- per-dimension contribution to any scalarized reward
- per-dimension contribution share
- reward-vector norm
- disagreement/dispersion across dimensions

If a dimension is transformed, weighted, clipped, standardized, or otherwise normalized before entering the GRPO signal, preserve both:
- raw dimension score
- transformed dimension score.

Purpose:
- contribution dynamics
- effective dimensionality
- multi-reward normalization analysis
- reward disagreement
- dimension dominance
- potential adaptive-scalarization hypotheses.

This is especially important because the supplied paper map's highest-priority GDPO paper identifies a failure mode where multi-reward normalization can collapse distinct reward combinations into identical advantages. fileciteturn5file0L11-L11

---

# 6. Reward-to-advantage transformation — REQUIRED

The most important reconstruction target is:

`r_1,...,r_5 → transformations → scalar reward → group normalization → advantage`

For every completion/group, the output data must make it possible to answer:

1. What were the five raw rewards?
2. How was each reward transformed?
3. How were multiple dimensions combined?
4. What scalar reward entered GRPO?
5. What group statistics were used?
6. What final advantage was assigned?
7. Did different reward vectors map to the same/similar advantage?

### Collision analysis must be possible

Later analysis should be able to test:

- distinct reward vectors → identical advantage
- distinct reward vectors → near-identical advantage
- dimension-specific reward differences that disappear after normalization
- advantage ordering vs raw reward ordering.

This directly targets the multi-reward normalization mechanism identified in the paper map.

---

# 7. Policy-probability / objective instrumentation — HIGH PRIORITY

If the GRPO implementation exposes these quantities without major architectural changes, retain:

- policy log-probability of sampled tokens
- reference-policy log-probability
- old-policy log-probability where applicable
- importance ratio
- ratio mean/std/min/max
- ratio quantiles
- fraction above clipping threshold
- fraction below clipping threshold
- fraction clipped
- unclipped objective contribution where available
- clipped objective contribution where available

The exact variable names and semantics must follow the installed GRPO implementation.

Do not approximate these quantities from unrelated metrics if the true internal value is available.

Purpose:
- understand how advantages translate into policy updates
- detect clipping saturation
- identify whether particular reward dimensions generate disproportionately clipped updates
- investigate sequence/token aggregation behavior.

The supplied paper map identifies normalization/KL choices and fixed token/sequence aggregation as potentially important algorithmic mechanisms. fileciteturn5file0L14-L14 fileciteturn5file0L25-L27

---

# 8. KL instrumentation — REQUIRED

Retain, with clear semantics:

- KL value used/reported by the implementation
- reference-policy KL if available
- old-policy KL if available
- per-step aggregate KL
- checkpoint-level KL
- relationship between KL and reward/advantage statistics

Do not combine different KL definitions under one column named simply `kl`.

Purpose:
- distinguish reference-policy regularization from old-policy constraints
- study phase transitions
- identify reward improvement accompanied by excessive policy drift.

The paper map explicitly identifies the choice of KL regularization as affecting the effective contrastive objective and training dynamics. fileciteturn5file0L14-L14

---

# 9. Entropy and diversity — REQUIRED

At step/checkpoint level retain:

- policy entropy as currently exposed
- completion diversity
- unique completion rate
- duplicate rate
- reward diversity
- relationship between entropy and reward diversity

Where available, retain entropy at token position or completion level only if cheap.

Purpose:
- detect diversity collapse
- relate exploration to group information
- investigate entropy-aware/token-level hypotheses.

The paper map identifies entropy-aware token/sequence shaping and diversity reduction during RL post-training as relevant mechanisms. fileciteturn5file0L12-L12 fileciteturn5file0L29-L29

---

# 10. Length / truncation instrumentation — REQUIRED

For every completion:

- token length
- EOS reached
- max-length truncation
- response length percentile within group
- relationship between length and each reward dimension

At checkpoint level:

- mean/median length
- length variance
- fraction truncated
- reward-length correlation
- dimension-length correlations.

Purpose:
- distinguish genuine quality changes from verbosity/length effects
- detect long-tail rollout costs
- determine whether verbosity/complexity dominate due to length.

The paper map explicitly identifies reward hacking through length/verbosity and long-tail rollout lengths as relevant mechanisms. fileciteturn5file0L18-L18 fileciteturn5file0L30-L30

---

# 11. Token-level instrumentation — HIGH PRIORITY IF FEASIBLE

This should be implemented if the actual GRPO code exposes the required quantities at reasonable T4/storage cost.

For sampled tokens, ideally retain:

- token position
- token ID or sufficient position identifier
- policy log-probability
- reference/old-policy log-probability where applicable
- importance ratio
- clipping status
- sequence advantage applied to that token
- token entropy where available.

A practical implementation may store token-level data for:
- sampled checkpoints,
- a fixed subset of prompts/groups,
- or compact summary statistics,

rather than every tensor from every token of every rollout.

### Required token-level summaries if full token logs are too expensive

At minimum derive:

- mean ratio by token position
- clipping rate by token position
- log-probability change by token position
- entropy by token position
- update/ratio concentration across response positions
- early/middle/late token statistics.

Purpose:
- investigate coarse sequence-level credit assignment
- detect late-token or early-token update concentration
- investigate rank/sparsity mechanisms
- evaluate whether token-sensitive algorithmic ideas are justified.

The paper map identifies coarse sequence-level credit assignment and gradient sparsity/rank collapse as highest-priority algorithmic problems. fileciteturn5file0L12-L13

---

# 12. Gradient instrumentation — OPTIONAL / HIGH-VALUE

Do not compute expensive per-dimension gradients by default.

First determine whether the current implementation can expose useful gradient statistics cheaply.

Possible measurements:

- total gradient norm
- gradient norm distribution
- fraction of parameters with nonzero/near-zero gradient
- gradient norm over training
- if feasible, dimension-specific gradient norms
- if feasible, cosine similarity between dimension-specific gradients
- if feasible, gradient covariance or low-rank/SVD summaries.

### Why this matters

If reward dimensions consistently produce conflicting gradients, that may motivate conflict-aware optimization.

If gradients become extremely low-rank/sparse, that may support a credit-assignment or rank-collapse mechanism.

But this should remain secondary until feasibility is established.

The supplied paper map specifically connects GRPO to gradient sparsity/rank collapse and proposes alternative intra-response credit assignment. fileciteturn5file0L13-L13

---

# 13. Reward-model reliability instrumentation — SECONDARY

The main experiment uses the existing frozen reward model.

We should not automatically turn this into a reward-model research project.

However, retain enough information to diagnose whether reward-model reliability could explain a finding:

- reward-model dimension scores
- existing validation performance by dimension
- confidence/uncertainty only if the existing RM exposes it
- disagreement between dimensions
- prompt-level reward instability if measurable.

If later analysis suggests RM uncertainty is a plausible mechanism, a separate robustness experiment can be considered.

The supplied paper map identifies uncertainty-aware reward modeling as a potential mitigation when unreliable RM predictions receive disproportionate influence. fileciteturn5file0L15-L15

---

# 14. Checkpoint-level state — REQUIRED

At every checkpoint, retain:

### Reward
- scalar reward
- five dimension means
- dimension variances
- contribution shares
- contribution entropy
- reward covariance/correlation summary

### Learning signal
- advantage mean/std
- positive/negative/zero fractions
- group-variance statistics
- advantage collision indicators if computed

### Policy
- KL
- entropy
- loss
- learning rate
- gradient norm
- clipping statistics if available

### Output behavior
- response length
- truncation rate
- diversity
- duplicate rate.

Purpose:
- phase detection
- trajectory analysis
- early/middle/late comparisons
- changepoint analysis.

---

# 15. Prompt trajectory table — REQUIRED

Maintain a stable table that can be joined across checkpoints:

`prompt_id × checkpoint`

with:

- scalar reward
- five dimension rewards
- reward change
- completion length
- diversity
- group reward variance
- advantage statistics
- entropy/KL where prompt-level values are available.

This enables:

- prompt-level trajectory clustering
- early-to-late prediction
- difficulty proxies
- heterogeneous response to GRPO.

The paper map identifies difficulty-dependent learning signals and adaptive group allocation as relevant directions. fileciteturn5file0L21-L23

---

# 16. Data needed to investigate candidate algorithmic directions

## Direction A — Dimension-decoupled normalization

Need:

- raw five rewards
- per-dimension normalization
- combined scalar reward
- final advantage
- group statistics
- advantage collisions.

Potential observation:
Different reward combinations collapse to similar advantages.

Possible follow-up:
Test a dimension-decoupled normalization variant.

Do NOT implement the variant in the main rerun merely because this mechanism is being investigated.

---

## Direction B — Advantage robustness

Need:

- raw reward
- advantage
- reward ranking
- advantage sign
- group variance
- reward perturbation sensitivity if a separate robustness analysis is later run.

Potential observation:
Small plausible reward changes frequently flip advantage signs.

Possible follow-up:
Robust/sign-preserving advantage weighting.

The paper map identifies advantage-sign robustness as a proposed mitigation direction. fileciteturn5file0L19-L19

---

## Direction C — Group information efficiency

Need:

- group size
- reward variance
- reward range
- duplicate rate
- number of unique rewards
- diversity
- advantage variance
- prompt identity/difficulty proxy.

Potential observation:
Many sampled completions add little new optimization information.

Possible follow-up:
adaptive group size / trajectory filtering.

The supplied map identifies reward clustering and adaptive group allocation as relevant directions. fileciteturn5file0L20-L24

---

## Direction D — Token credit assignment

Need:

- token positions
- sequence advantage
- token log-probs
- ratios
- clipping
- entropy
- length.

Potential observation:
Useful updates concentrate disproportionately in particular token regions.

Possible follow-up:
token-sensitive or entropy-aware credit assignment.

---

## Direction E — Reward hacking / proxy exploitation

Need:

- training reward trajectory
- five dimension trajectories
- length
- diversity
- held-out evaluation
- ideally a verifier-free/reference evaluation if feasible later.

Potential observation:
Training reward continues increasing while broader quality/held-out quality stops improving or declines.

Possible follow-up:
rubric dropout, stronger evaluation, or another targeted intervention.

The supplied paper map identifies rubric reward hacking and rubric dropout as high-priority directions. fileciteturn5file0L16-L17

---

## Direction F — Reward-variance-aware optimization

Need:

- group reward variance
- reward range
- advantage variance
- learning progress
- prompt-level reward variance
- rollout cost.

Potential observation:
Low-variance groups systematically produce weak/inefficient updates.

Possible follow-up:
adaptive sampling/group construction or variance-preserving methods.

The paper map identifies reward variance as a potential driver of GRPO efficiency. fileciteturn5file0L24-L24

---

## Direction G — Token/sequence aggregation

Need:

- token log-probabilities
- sequence log-probability aggregation
- ratios
- clipping
- response length
- gradient/update concentration.

Potential observation:
The fixed aggregation mechanism behaves differently across response lengths or training phases.

Possible follow-up:
adaptive token/sequence aggregation.

The paper map identifies fixed aggregation as a potential instability/concentration mechanism. fileciteturn5file0L25-L27

---

# 17. What the new run should NOT log

Avoid storing:

- full logits for every token
- model hidden states for every token
- gradients for every parameter at every step
- optimizer state duplicated into rollout logs
- redundant copies of the same generation
- arbitrary tensors without a planned analysis.

These can explode storage/memory without necessarily improving the thesis.

---

# 18. Storage strategy

Prefer two levels.

### Compact step/checkpoint table

One row per step/checkpoint:

`step_metrics_merged.csv`

Contains aggregate training dynamics.

### Rich rollout table

One row per completion:

`checkpoint_generations_merged.csv`

Contains prompt/group/completion IDs, raw rewards, transformed rewards, scalar reward, advantage, length, and generation metadata.

### Optional token table

Only if feasible:

`token_level_metrics_merged.csv`

Use compact summaries or sampled checkpoints if full logging is too expensive.

### Metadata

`run_metadata.json`

Must contain the exact run configuration and logging schema/version.

---

# 19. Essential vs high-value vs optional summary

## ESSENTIAL — must have

- seed/run metadata
- stable prompt IDs
- group IDs
- completion IDs
- raw five reward dimensions
- scalar reward
- exact group statistics
- exact advantage
- completion length
- EOS/truncation
- duplicate/diversity information
- checkpoint/step IDs
- KL
- entropy
- loss
- learning rate
- gradient norm
- checkpoint-level aggregates
- enough data to reconstruct reward → advantage transformation.

## HIGH-VALUE — implement if technically feasible

- policy log-probs
- reference/old-policy log-probs
- importance ratios
- clipping statistics
- token-level summaries
- per-dimension normalized rewards
- reward-vector/advantage collision diagnostics
- token-position statistics
- richer gradient statistics.

## OPTIONAL — only if cheap or justified later

- full token-level logs for every token
- dimension-specific gradient decomposition
- uncertainty estimates
- multiple reward-model ensembles
- off-policy/replay information
- large-scale ablations.

---

# 20. Validation requirement before Kaggle

Before any new seed is run, verify that a small test execution can answer:

1. Can we reconstruct every GRPO group?
2. Can we reconstruct every completion's five-dimensional reward?
3. Can we reconstruct the scalar reward?
4. Can we reconstruct the advantage?
5. Can we reconstruct the normalization?
6. Can we identify zero/near-zero-variance groups?
7. Can we identify duplicate/reward-clustered groups?
8. Can we calculate contribution shares?
9. Can we calculate effective reward dimensionality?
10. Can we calculate prompt trajectories?
11. Can we calculate length/reward relationships?
12. Can we access policy/reference log-probs and ratios?
13. Can we calculate clipping statistics?
14. If token logging is enabled, can we aggregate token-level dynamics?
15. Can outputs from seeds 1, 2, and 3 be merged without ambiguity?

If an item cannot be obtained, record it explicitly in `CHANGELOG.md` and classify it as:
- unavailable,
- too expensive,
- not exposed by the implementation,
- or deferred.

Do not silently assume it exists.

---

# 21. Relationship to the thesis

The instrumentation exists to support:

### Primary RQs
- RQ1: contribution dynamics
- RQ2: effective dimensionality
- RQ3: cross-dimensional lead/lag
- RQ4: phase/changepoint dynamics
- RQ5: prompt-level heterogeneity/predictability

### Algorithm-discovery layer
After those analyses, search for reproducible mechanisms involving:

- normalization collapse
- advantage collapse
- reward conflict
- reward clustering
- low-variance groups
- sign instability
- token credit concentration
- clipping saturation
- length-driven optimization
- diversity collapse
- phase-dependent instability.

A potential algorithmic modification should only be proposed if:
1. the mechanism is reproducible,
2. it is not adequately explained by an existing simpler factor,
3. it is connected to the GRPO learning process,
4. existing literature is checked to distinguish a new idea from an existing method.

---

# 22. Critical methodological rule

The experiment is **diagnostic first, algorithmic second**.

Do not modify GRPO because a paper proposes a modification.

First determine whether the corresponding failure mode appears in this project.

Then:

`observed pattern → mechanism hypothesis → literature check → candidate modification → small controlled validation`

This protects the thesis from becoming a collection of unmotivated algorithm variants.

---

# 23. New experiment seeds

Because Experiment A/seed 42 lacks the full instrumentation, it should be treated as:

- pilot
- exploratory reference
- source of candidate hypotheses.

The primary fully instrumented evidence should come from:

- seed 1
- seed 2
- seed 3

These three runs should use the same core GRPO configuration and the instrumentation specification above.

The old seed-42 run should not be retroactively treated as equivalent to the new fully instrumented runs.

---

# 24. Governing principle

**Capture the raw evidence needed to reconstruct the learning signal, not every possible internal tensor.**

The most important chain is:

`prompt → group → completions → five rewards → normalization/scalarization → advantage → policy ratio/clipping → update dynamics → checkpoint trajectory`

If we can reliably reconstruct that chain, we will have substantially more freedom to discover whether the observed behavior suggests a meaningful GRPO algorithmic change.
