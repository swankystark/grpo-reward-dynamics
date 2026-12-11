# Reward Dynamics in Multi-Objective GRPO

Longitudinal analysis of five rubric-based reward scores during GRPO fine-tuning of Gemma-3-270M-IT. This repository contains results from an earlier historical run and a compact summary of three later, instrumented seed-tagged continuation runs. The existing A–G figures and tables describe the historical run only.

## Main findings

- All five reward-model scores increased from the first recorded checkpoint (step 100) to the last (step 4573). The paired first-to-last tests in `tables/G1_significance_test_summary.csv` use 50 prompts.
- The score ranking was stable at every checkpoint: coherence, correctness, helpfulness, verbosity, then complexity.
- Reward dimensions were highly correlated. The first principal component explained about 94–95% of variance across the early, middle, and late thirds.
- Derived reward-score contribution shares shifted modestly. Contribution entropy rose from about 1.570 to 1.579.
- Reward standard deviation decreased overall, while Distinct-1 lexical diversity declined as scalar reward rose.
- Phase analysis suggests changes around steps 900 and 2300; these are exploratory regime indicators.

## Selected results

### Five rubric scores across checkpoints

![Per-attribute reward learning curves](figures/A1_per_attribute_learning_curves.png)

### Derived contribution balance and stable score ranking

![Contribution entropy](figures/B2_contribution_entropy.png)

![Reward-dimension rank stability](figures/B3_rank_stability_over_training.png)

### Reward correlation and dimensionality

![Correlation matrices across training thirds](figures/C1_correlation_matrices_by_third.png)

![PCA explained variance](figures/C3_pca_explained_variance.png)

### Reward variability, KL, and training phases

![Reward standard deviation](figures/D1_reward_std_trajectory.png)

![KL versus reward](figures/D2_kl_vs_reward.png)

![Exploratory changepoint analysis](figures/E1_changepoint_detection.png)

### Lexical diversity and response length

![Diversity versus scalar reward](figures/F3_diversity_vs_reward.png)

![Length correlation by checkpoint](figures/F2_length_confound_trajectory.png)

## Experimental workflow

1. [`01a-helpsteer2-analysis-ipynb.ipynb`](code%20files/01a-helpsteer2-analysis-ipynb.ipynb) inspects HelpSteer2 and creates prompt-level train/evaluation splits.
2. [`reward-model-training.ipynb`](code%20files/reward-model-training.ipynb) trains a ModernBERT-Large five-output regression reward model.
3. [`02a-grpo-training-historical.ipynb`](code%20files/02a-grpo-training-historical.ipynb) contains the earlier GRPO training workflow associated with the historical 45-checkpoint analysis.
4. [`02b-grpo-training-instrumented-seeds.ipynb`](code%20files/02b-grpo-training-instrumented-seeds.ipynb) contains the configurable instrumented GRPO implementation used for the three seed-tagged continuation runs. It records rollouts, learning signals, and checkpoint evaluations. The run-specific source snapshots are preserved in the local seed archives; see the caveats above.
5. [`grpo-analysis.ipynb`](code%20files/grpo-analysis.ipynb) analyzes checkpoint metrics and generated responses from the historical run.

The model and dataset weights/files are not included. The notebooks refer to their original Kaggle/Hugging Face paths and require the relevant dependencies and access. The analysis notebook expects the two merged CSV files at the paths set in its configuration cell; update those paths when running elsewhere.

## Evaluation sample and data

Each checkpoint has 100 evaluation rows, but these rows represent 50 unique prompt texts with two dataset responses per prompt. The 45 recorded checkpoints span steps 100 through 4573. The available run has no saved step-0 evaluation baseline.

`checkpoint_generations_merged.csv` contains prompt and generated-response text as well as reward scores. It is included to make the checkpoint-level analysis inspectable. The prompts come from the HelpSteer2-derived evaluation data; review the source data terms before reuse.

## Three instrumented continuation runs

Three later runs (`seed_1`, `seed_2`, and `seed_3`) are recorded in the local `Desktop/seeds` archives. Each archive includes checkpoint evaluation, rollout, step-metric, learning-signal, and prompt-trajectory Parquet files, plus the exact code snapshot and a final model/trainer checkpoint. The full ZIP archives are about 1.36 GB each and are not included in this GitHub repository; they contain model and optimizer checkpoints. The compact, text-free evaluation summary is [`tables/instrumented_seed_checkpoint_summary.csv`](tables/instrumented_seed_checkpoint_summary.csv), and the chart below is generated from that summary.

Each run evaluated a common fixed sample of 100 unique prompts at baseline and checkpoints 100 through 1,500 (16 evaluation points, 1,600 prompt-checkpoint rows per seed). The mean reward scores rose from baseline to step 1,500 in all three runs. These are continuation runs, not three independent scratch-start replications: seeds 1 and 2 resumed from checkpoint 1,300; seed 3 resumed from checkpoint 600. The training script snapshot also changed between seeds, although the instrumentation code hash and reward-model hash match across all three archives. Interpret cross-seed differences with those qualifications.

![Five rubric scores across three instrumented continuation runs](figures/instrumented_seed_reward_trajectories.svg)

| Seed | Resume checkpoint | Helpfulness | Correctness | Coherence | Complexity | Verbosity | Scalar reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,300 | 2.831 → 3.155 | 2.937 → 3.274 | 3.623 → 3.711 | 1.617 → 1.885 | 1.919 → 2.152 | 12.927 → 14.177 |
| 2 | 1,300 | 2.804 → 3.179 | 2.909 → 3.298 | 3.618 → 3.718 | 1.594 → 1.904 | 1.899 → 2.169 | 12.825 → 14.268 |
| 3 | 600 | 2.833 → 3.161 | 2.939 → 3.280 | 3.629 → 3.713 | 1.618 → 1.890 | 1.919 → 2.156 | 12.937 → 14.199 |

Values show mean predicted reward at baseline → step 1,500 on the fixed 100-prompt evaluation sample. They are descriptive reward-model outputs, not human evaluation or causal attribution of each rubric's effect on policy updates. The repeated sample supports within-run checkpoint comparisons; it does not make the runs fully controlled replications because their resume points and training-script snapshots differ.

## Important limits

- The historical 45-checkpoint analysis is one run and is not a multi-seed analysis. The three later seed-tagged continuation runs provide additional evidence, but do not establish clean multi-seed robustness because the starting checkpoints and training-script snapshots differ.
- Reward-score correlations and derived contribution shares are not causal or gradient-level attribution of each rubric's influence on policy updates.
- The contribution shares describe the five predicted scores' relative values under the logged scalar aggregation.
- PC1 explains a large share of variance throughout training; it falls slightly from early to late rather than showing an increasing collapse.
- The prompt-level F1 export in the source workspace duplicates prompts and overstates the regression rate. It is omitted from this public evidence set. The length, diversity, and checkpoint-level results are kept.
- The Pareto hypervolume summary has missing early/late values and is omitted.
- Phase boundaries are exploratory analyses, not independently validated change points.

## Repository contents

- `code files/`: experiment and analysis notebooks, with historical and instrumented GRPO workflows clearly distinguished by filename.
- `figures/`: selected plots corresponding to the retained tables.
- `tables/`: selected A–G result tables; incomplete Pareto and misleading duplicated-prompt exports are omitted.
- `step_metrics_merged.csv`: 45 rows of checkpoint-level training and evaluation metrics.
- `checkpoint_generations_merged.csv`: 4,500 checkpoint evaluation rows with text and reward scores.
- `GRPO_Algorithm_Discovery_Instrumentation_Specification.md` and `figures/instrumented_grpo/`: the implementation and validation documents describe the instrumented experiment setup. Three later continuation runs were executed and are summarized above; their exact run-specific code and full checkpoints are in the local seed archives and are not included here.

## License and third-party materials

The MIT License in this repository applies to original code and analysis materials authored for this project. It does not relicense HelpSteer2, Gemma, ModernBERT, their pretrained weights, or third-party libraries; those remain subject to their own terms.
