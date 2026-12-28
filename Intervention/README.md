# WanderEEG Intervention
## When is an interruption worth spending?

A detected lapse does not tell us whether the person will make a mistake. Here the decision is **prompt now or wait**. We ask how many future errors a fixed number of prompts can flag and how far in advance those prompts could arrive. We use chronological replay of the Sustained Attention to Response Task (SART). The feedback is the recorded behavior after a decision. No participant received the simulated prompts.

**Main development result** — 111 of 176 prompts preceded a commission error. That gives 63.07% precision and covers 37.00% of the 300 eligible errors. Of those 111 warnings, 105 arrived at least two seconds before the No-Go stimulus. Mean lead time among hits was 11.84 seconds.

[Reproduction](#reproduction) · [Experimental protocol](#experimental-protocol) · [Policy](#policy) · [Baselines](#baselines) · [Results](#results) · [Scope](#scope-and-limitations)

## Reproduction

Use a clean Python 3.12 environment. The commands below start in `Intervention/` inside a complete WanderEEG checkout. All output paths are relative to this module, independent of the shell's current directory. Run without Python's `-O` flag so that the consistency checks stay enabled.

### Check the published numbers without EEG

```sh
python -m pip install -r requirements.txt
python verify.py
```

This checks file hashes, recalculates metrics from 2,736 released policy decisions and 73,872 comparator decisions, recomputes paired intervals, checks ablation counts and reaggregates the deletion analysis. A successful check validates the saved outputs. Use the next commands to execute the model itself.

### Obtain the public recordings and rebuild the inputs

1. Install Git. Use the CUDA build below on a compatible NVIDIA machine for the closest match to the original run. The frozen policy itself runs on the CPU. Raw encoding and training neural baselines are the expensive steps.
2. Run the existing [Detection downloader](../Detection/tools/fetch.py) for **2020**. Its default destination is `Detection/data/groningen/`. It retrieves the cohort, including recordings excluded from this development analysis. Only the 24 development IDs are processed. No Study A retraining is required.
3. The [representation loader](../Detection/model/representation.py) verifies pinned REVE weights, electrode positions and model code before loading them. The first run needs network access to the data and model hosts. The loader can use existing verified files under `Detection/upstream/REVE/`.

```sh
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-eeg.txt
python ../Detection/tools/fetch.py --cohort 2020 --authors
python prepare.py
python main.py
```

[prepare.py](prepare.py) derives features from the BDF and behavior files. It resumes by participant. Use `python prepare.py --force` when changing raw data or encoder versions. [main.py](main.py) applies the complete frozen scoring stack to prepared signals, checks every subject, window, label, score, lead time and action against the released trace, and writes `work/replay/`. Expected pooled hit counts at 10%, 20% and 30% are **51, 111 and 138**. The reference comparison requires identical actions and an absolute score tolerance of 1e-12. Hardware and library differences can affect neural features. Newly computed tables are written before the comparison, leaving published outputs intact.

For an existing local installation, set these optional environment variables before running Python.

| Variable | Required layout under the selected directory | Default |
|---|---|---|
| `WANDEREEG_DATA` | `dataset_2020/beh/beh_<id>_sart.csv` and `dataset_2020/eeg/sub<id>.bdf` | `../Detection/data/groningen` |
| `WANDEREEG_UPSTREAM` | `MW_EEG_CNN/code_matlab/pars_stfeats.mat` and optional `REVE/` | `../Detection/upstream` |
| `WANDEREEG_CACHE` | Writable scratch directory for prepared data and reruns | `work/` |

### Refit the decision layer and run the supplementary experiments

```sh
python main.py --refit
python supplement.py
```

The first command re-estimates the final deferral regression, stopping values, auxiliary cutoff and local calibration using the 23 training participants of each fold. It stores outputs in `work/refit/`. [supplement.py](supplement.py) recomputes the alternative gates and conditional training-person deletions. Both commands keep the earlier scoring components and their training reference distributions frozen. The fold files in [checkpoints](checkpoints/) include these fitted quantities and the out-of-person Medformer evidence aligned by decision index. They contain no saved final test decisions used by the predictor. Evaluation labels and reference actions are read separately for scoring and verification.

This is a **frozen-model reproduction** with an optional refit of its final layer. It does not rerun the development search or train all upstream estimators from scratch. Checkpoints are specific to the 24 folds and the SART recording order. The policy should not be used as a general-purpose deployment checkpoint for unseen subjects.

## Experimental protocol

### Data and split

- [Groningen mind-wandering EEG](https://gin.g-node.org/cyj.sci/mind_wandering_EEG), Study B, `dataset_2020`, SART only. The downloader pins revision `d4f49244e5e480442abc179260c5f320db926459`. Channel order comes from [MW_EEG_CNN](https://github.com/christina109/MW_EEG_CNN/tree/c18d6233f989ef800efede24239b810f1cab0c69). Follow the respective data and model terms.
- Study A supplies fixed representation parameters through [Detection](../Detection/README.md). Study B supplies the behavioral outcomes used here. The [published cross-study detection task](https://pure.rug.nl/ws/portalfiles/portal/699792679/Jin_2023_J._Neural_Eng._20_026024.pdf#page=10) uses a different outcome.
- Among participants 301–330, IDs 305, 310, 315, 320, 325 and 330 are reserved and unscored. Leave one of the remaining 24 participants out per fold, fit on the other 23 and replay the held-out person chronologically. All benchmark variants use the same development people, ordering, decision points and quotas.
- **P1** is the local evaluation protocol defined in [protocol.py](protocol.py). The public dataset supplies the observations. The windowing, budgets and intervention objective are research choices made here.

### What counts as a decision?

Each group of nine stimuli contains eight Go trials (trigger 44) and one No-Go (trigger 33). At a boundary `j`, the current decision has observed trials `[0,j)`. The most recent group is `[j-9,j)`. Exclude boundaries that cross task blocks. Each participant contributes 30 or 42 opportunities. The results cover 912 windows.

A warning is a hit when the participant incorrectly presses on the No-Go trial in `[j,j+9)`. The position of that No-Go, the response, and the time to it are hidden when choosing the action. Subsequent windows may use previously observed outcomes. Outcome intervals do not overlap, so an error can earn credit once. There are 369 recorded commission errors, of which 300 have an eligible preceding decision. The other 69 count only in full-session coverage.

Lead time is the No-Go **stimulus onset** minus the onset of the last completed stimulus minus 2.1 seconds. This includes a fixed allowance for observing a response and excludes additional live-system latency. A prompt is a simulated allocation of one unit. Each person's quota is `round(n × budget / 100)` with Python rounding and known number of opportunities `n`. The primary budget is 20%. The replay also evaluates 10% and 30% using the same scores and changing the outer allocation. Individual rounding gives 88, 176 and 280 prompts across the cohort.

## Policy

1. **Collect completed-trial evidence.** Read 32 channels at 512 Hz. Apply an average reference and a forward 0.5–40 Hz fourth-order Butterworth bandpass. Extract 720 samples starting 205 samples before each onset, resample to 360 samples at 256 Hz and subtract the average of samples 51–102. The frozen [encoder](../Detection/model/backbone.py) and [projection parameters](../Detection/model/base.json) produce a 512-dimensional representation and five evidence axes. Regional waveforms and response-aligned motor features are also retained. Only completed trials contribute to a decision.
2. **Estimate risk in context.** The [history model](model/eeg_history.py) combines behavior, the current run of Go trials, representation changes and prior errors. The scoring stack evaluates waveform timing, similar training histories and motor asymmetry. It updates evidence relative to the participant's observed history. The resulting score ranks opportunities. It is not a calibrated probability that a prompt will help.
3. **Choose whether to defer.** The [final policy](model/policy.py) compares a candidate prompt with the value of saving a slot. Training simulates suppressing eligible alarms and measures the difference between the later and original error labels. The [fit](model/fit.py) balances people and shared replacement windows, uses ridge regularization and checks the minimum predicted gain across leave-one-training-person-out fits. For the first eligible positive-gain proposal ahead of budget pace, a Medformer score at or above the training median protects the original alert. Otherwise the policy can defer one slot and later release it using an empirical stopping value.
4. **Allocate and observe.** [Allocation](model/common.py) uses the training reference scores to value waiting. With `h` opportunities and `k` slots left, compare the current score against `V(h−1,k) − V(h−1,k−1)`. The table averages the better of spending or waiting over training scores. Spend when all remaining positions are required, stop when no slots remain. Internal score corrections use a 20% reference. Reobserve the recorded next group and update history. This is finite-horizon decision learning on logged outcomes. No causal treatment reward was observed.

## Baselines

Five methods were adapted from author repositories. Their published benchmarks have different labels, populations or operating points. All numbers below come from the same Study B replay. [Source manifest](baselines/upstream.csv) records commit-pinned URLs and SHA-256 digests. [Training](baselines/train.py) imports the upstream architectures or pipeline and supplies the common task, labels and allocator.

| Comparator | What is evaluated here |
|---|---|
| [Medformer](https://github.com/DL4mHealth/Medformer) | Multi-scale medical time-series classifier with patches of 1, 3 and 5 trials. Truncate one unpaired cosine for the odd sequence length. Its 558-feature fold scores are also auxiliary evidence in the final policy. |
| [ROAMM-RF](https://github.com/GlassBrainLab/ROAMM) | The reading mind-wandering project's random forest pipeline on flattened nine-trial input. Standardization, 95% PCA and 200 trees. No eye tracking is supplied. |
| [EEG-Deformer](https://github.com/yi-ding-cs/EEG-Deformer) | Convolutional transformer with features as channels and trials as the time axis. Kernel 3, 16 kernels, one layer and two heads. |
| [TLS-GRU](https://github.com/ratschlab/tls) | One 32-unit GRU with temporal label smoothing. Only training targets use the distance to the error, with bounds 1 and 10 trials and exponential parameter 0.1. |
| [TimesNet](https://github.com/thuml/Time-Series-Library) | Period-based classification, two periods and three kernels. Score each test window separately because period estimation can pool over a batch. |
| Go run | Logistic regression on the number of Go trials since the most recent No-Go in the completed group. |
| Fast RT (3) | Compare the last three valid Go responses with the person's cumulative valid Go mean and standard deviation. Use a neutral score if the required responses are missing. |

For the neural models, train each fold for 20 epochs, batch size 64, AdamW learning rate 0.001, weight decay 0.01, gradient norm cap 1 and seed 36. Estimate feature means and standard deviations from training participants only. Clip standardized values to ±6. The neural loss uses the difference of the two logits. The common allocator passes the same number of prompts to each method for a given person and budget.

### Input controls

Each model receives nine rows per decision. The five nested widths form 25 configurations. Each additional view preserves the preceding inputs.

| Width | Features added |
|---:|---|
| 22 | Five EEG axes, No-Go, incorrect response, response present, RT and 13 behavioral or evidence summaries. Missing responses use a mask and zero in the per-trial input. |
| 534 | 512 normalized embedding coordinates per trial. |
| 538 | Four waveform availability and template-change features. |
| 558 | Twenty block-restart, historical and leave-one-out waveform summaries. |
| 568 | Ten motor features including pre-response beta asymmetry, response-spacing features and availability flags. |

### Run the comparators

After preparation, install the extra dependencies and fetch the pinned source files. Source files go into the scratch directory. Review upstream licenses, especially the EEG-Deformer non-commercial research terms. The code fetches and verifies third-party source before import. It does not bundle those repositories.

```sh
python -m pip install -r baselines/requirements.txt
python baselines/sources.py
python baselines/run.py --method behavior
python baselines/controls.py
python baselines/run.py --method Medformer --width 558
python main.py --refit --retrained-aux
```

The last command uses fresh 558-feature Medformer predictions on each held-out person. The nested training-side references for the auxiliary gate remain frozen. To retrain all 25 neural or forest configurations, run the commands below. Runs resume by fold. Use a new scratch directory or remove the corresponding scratch runs if changing code, dependencies or inputs. The separate GRU-CE comparison replaces the smoothed targets with binary labels.

```sh
python baselines/run.py --method all
python baselines/run.py --method GRU-CE
```

[Secondary controls](results/reference_controls.csv) include a uniform random expectation, periodic prompts, fixed EEG quantile with quota enforcement, behavior-only logistic regression, static behavior plus EEG fusion and the 22-feature controls. Fractional random hits are analytically expected counts. Fixed-EEG decisions use a training quantile with the same slot constraints. These secondary rows are separate from the five-model comparison.

## Results

### Primary budget and configuration selection

Percentages except counts and seconds. Each family below uses its highest development hit count. The [full table](results/baseline_comparison.csv) contains each input configuration and each budget. The two behavioral controls use their own inputs. The candidate uses longer histories and had substantially more development selection. This compares complete systems, without isolating an architecture effect.

| Method | Hits | Precision | Recall | Within AUROC | F1 | Accuracy | BA | Macro AP | False prompts | Lead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Medformer (558) | 70 | 39.77 | 23.33 | 49.38 | 29.41 | 63.16 | 53.01 | 41.59 | 106 | 10.46 |
| ROAMM-RF (534) | 66 | 37.50 | 22.00 | 52.41 | 27.73 | 62.28 | 52.01 | 42.42 | 110 | 12.57 |
| EEG-Deformer (534) | 61 | 34.66 | 20.33 | 46.79 | 25.63 | 61.18 | 50.77 | 37.32 | 115 | 11.45 |
| TLS-GRU (534) | 61 | 34.66 | 20.33 | 47.01 | 25.63 | 61.18 | 50.77 | 38.31 | 115 | 12.15 |
| TimesNet (534) | 59 | 33.52 | 19.67 | 47.12 | 24.79 | 60.75 | 50.27 | 39.58 | 117 | 10.74 |
| Fast RT (3) | 59 | 33.52 | 19.67 | 51.58 | 24.79 | 60.75 | 50.27 | 39.09 | 117 | 11.49 |
| Go run | 64 | 36.36 | 21.33 | 53.63 | 26.89 | 61.84 | 51.52 | 37.33 | 112 | 11.07 |
| **WanderEEG** | **111** | **63.07** | **37.00** | **68.90** | **46.64** | **72.15** | **63.19** | **53.89** | **65** | **11.84** |

For a fixed input width of **558**, the external models obtained the following results. Compare these rows when the baseline feature set must be identical.

| Method | Hits | Precision | Recall | Within AUROC | F1 |
|---|---:|---:|---:|---:|---:|
| Medformer | 70 | 39.77 | 23.33 | 49.38 | 29.41 |
| ROAMM-RF | 55 | 31.25 | 18.33 | 46.94 | 23.11 |
| EEG-Deformer | 43 | 24.43 | 14.33 | 44.70 | 18.07 |
| TLS-GRU | 58 | 32.95 | 19.33 | 47.39 | 24.37 |
| TimesNet | 58 | 32.95 | 19.33 | 47.61 | 24.37 |

### Budget trade-off

| Budget | Prompts | Hits | False prompts | Precision | Eligible recall | Full coverage | F1 | Accuracy | BA | Hits ≥2 s | Lead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 88 | 51 | 37 | 57.95 | 17.00 | 13.82 | 26.29 | 68.64 | 55.48 | 48 | 12.13 |
| **20%** | **176** | **111** | **65** | **63.07** | **37.00** | **30.08** | **46.64** | **72.15** | **63.19** | **105** | **11.84** |
| 30% | 280 | 138 | 142 | 49.29 | 46.00 | 37.40 | 47.59 | 66.67 | 61.40 | 129 | 11.48 |

Moving from 20% to 30% adds 104 prompts and 27 hits, with 77 additional false prompts. Within-person AUROC is 68.90%, macro AUROC 68.39% and macro AP 53.89% at each operating point because the ranking scores are unchanged.

### How to read the metrics

- Precision = hits / prompts. Eligible recall = hits / 300. Full coverage = hits / 369. The primary confusion counts are 111 true positives, 65 false positives, 189 false negatives and 547 true negatives.
- F1 is the harmonic mean of precision and eligible recall. Accuracy is correct window decisions / 912. BA is the mean of sensitivity and specificity. With a fixed quota, these metrics are coupled through the hit count.
- Within-person AUROC pools correctly ordered positive–negative pairs from the same person, giving half credit for ties. The main score is 4,696 / 6,816. Macro AUROC and average precision (AP) weight each participant equally. Mean lead time includes correct warnings only. A false prompt means no recorded target error in that window. It does not measure subjective annoyance.
- [Paired uncertainty](results/confidence_intervals.csv) uses 10,000 participant-level bootstrap resamples with seed 36. Relative to Medformer (558), the policy gained 41 hits at the same quota. Precision rose 23.30 percentage points (95% interval 14.53–32.42), eligible recall rose 13.67 points (8.24–20.75). Eighteen participants gained hits, five tied and one lost hits. These intervals do not account for repeated development selection.

### What did the final decision rule change?

| Gate variant | Hits | Within AUROC (%) |
|---|---:|---:|
| Before the final deferral adjustment | 110 | 68.81 |
| Median auxiliary score (released policy) | 111 | 68.90 |
| Auxiliary policy vote | 111 | 68.96 |
| Core score | 110 | 68.84 |
| Both auxiliary and core criteria | 110 | 68.81 |
| No auxiliary veto | 110 | 68.88 |
| Historical error rate | 111 | 68.96 |

The released gate moved one false prompt to a later hit. That gain came from one participant. Two alternatives tied the hit count. In the conditional stability check, removing one person's training supervision at a time yielded 111 hits in 17 runs and 110 in seven. The upstream scores and calibration population stayed fixed. This checks sensitivity to training supervision, not generalization to independent participants.

## Scope and limitations

The study tests **advance warning under a prompt budget**. It cannot estimate a treatment effect, establish whether every error involved mind wandering, or show how long recovery would take. The recorded trajectory is replayed unchanged after each simulated decision. The score is tuned on a development cohort with known opportunity counts. The reserved participants have no reported performance here. The external models were adapted to this task, so the comparisons do not establish a published intervention benchmark record.

[Complete result index](results/README.md) · [Fold inputs](protocol.py) · [Metric definitions](metrics.py) · [Verification](verify.py)

