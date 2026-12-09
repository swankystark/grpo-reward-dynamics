# Reward Dynamics in Multi-Objective GRPO

Longitudinal analysis of five rubric-based reward scores during GRPO fine-tuning of Gemma-3-270M-IT. This repository contains the notebooks, merged metrics, selected analysis tables, and figures from one historical training run.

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
3. [`02-grpo-training-ipynb.ipynb`](code%20files/02-grpo-training-ipynb.ipynb) fine-tunes Gemma-3-270M-IT with GRPO using the frozen reward model.
4. [`grpo-analysis.ipynb`](code%20files/grpo-analysis.ipynb) analyzes checkpoint metrics and generated responses.

The model and dataset weights/files are not included. The notebooks refer to their original Kaggle/Hugging Face paths and require the relevant dependencies and access. The analysis notebook expects the two merged CSV files at the paths set in its configuration cell; update those paths when running elsewhere.

## Evaluation sample and data

Each checkpoint has 100 evaluation rows, but these rows represent 50 unique prompt texts with two dataset responses per prompt. The 45 recorded checkpoints span steps 100 through 4573. The available run has no saved step-0 evaluation baseline.

`checkpoint_generations_merged.csv` contains prompt and generated-response text as well as reward scores. It is included to make the checkpoint-level analysis inspectable. The prompts come from the HelpSteer2-derived evaluation data; review the source data terms before reuse.

## Important limits

- This is a single-seed historical run. It does not establish multi-seed robustness.
- Reward-score correlations and derived contribution shares are not causal or gradient-level attribution of each rubric's influence on policy updates.
- The contribution shares describe the five predicted scores' relative values under the logged scalar aggregation.
- PC1 explains a large share of variance throughout training; it falls slightly from early to late rather than showing an increasing collapse.
- The prompt-level F1 export in the source workspace duplicates prompts and overstates the regression rate. It is omitted from this public evidence set. The length, diversity, and checkpoint-level results are kept.
- The Pareto hypervolume summary has missing early/late values and is omitted.
- Phase boundaries are exploratory analyses, not independently validated change points.

## Repository contents

- `code files/`: the four experiment and analysis notebooks.
- `figures/`: selected plots corresponding to the retained tables.
- `tables/`: selected A–G result tables; incomplete Pareto and misleading duplicated-prompt exports are omitted.
- `step_metrics_merged.csv`: 45 rows of checkpoint-level training and evaluation metrics.
- `checkpoint_generations_merged.csv`: 4,500 checkpoint evaluation rows with text and reward scores.
- `GRPO_Algorithm_Discovery_Instrumentation_Specification.md` and `figures/instrumented_grpo/`: proposed instrumentation materials. This follow-up experiment is not reported as completed work.

## License and third-party materials

The MIT License in this repository applies to original code and analysis materials authored for this project. It does not relicense HelpSteer2, Gemma, ModernBERT, their pretrained weights, or third-party libraries; those remain subject to their own terms.
