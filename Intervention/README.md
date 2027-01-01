# WanderEEG Intervention
## When is an interruption worth spending?

A detected lapse does not tell us whether the person will make a mistake. Here the decision is **prompt now or wait**. We ask how many future errors a fixed number of prompts can flag and how far in advance those prompts could arrive. We use chronological replay of the Sustained Attention to Response Task (SART). The feedback is the recorded behavior after a decision. No participant received the simulated prompts.

**Main development result** — The policy flagged **125 of 300 eligible errors with 176 simulated prompts**. Precision was 71.02% and eligible recall was 41.67%. Of these hits, 116 came at least two seconds before the No-Go stimulus. The average lead time across hits was 11.29 seconds. Both execution routes made the same decisions at the primary budget.

[Reproduction](#reproduction) · [Experimental protocol](#experimental-protocol) · [Policy](#policy) · [Baselines](#baselines) · [Results](#results) · [Scope](#scope-and-limitations)

## Reproduction

Use a clean Python 3.12 environment. The commands below start in `Intervention/` inside a complete WanderEEG checkout. All output paths are relative to this module, independent of the shell's current directory. Run without Python's `-O` flag so that the consistency checks stay enabled.

### Check the published numbers without EEG

```sh
python -m pip install -r requirements.txt
python verify.py
```

The check validates the manifest, then recomputes the published tables from 5,472 policy actions, 73,872 comparator actions, control counts and six ablation traces per route. To generate predictions independently, run the EEG pipeline below.

### Obtain the public recordings and rebuild the inputs

1. Install Git. Use the CUDA build below on a compatible NVIDIA machine for the closest match to the original run. The frozen policy itself runs on the CPU. Raw encoding and training neural baselines are the expensive steps.
2. Run the existing [Detection downloader](../Detection/tools/fetch.py) for **2020**. Its default destination is `Detection/data/groningen/`. It retrieves the cohort, including recordings excluded from this development analysis. Only the 24 development IDs are processed. No Study A retraining is required.
3. The [representation loader](../Detection/model/representation.py) verifies pinned REVE weights, electrode positions and model code before loading them. The first run needs network access to the data and model hosts. The loader can use existing verified files under `Detection/upstream/REVE/`.

```sh
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-eeg.txt
python ../Detection/tools/fetch.py --cohort 2020 --authors
python prepare.py
python main.py --workers 2
```

[prepare.py](prepare.py) extracts the frozen encoder outputs, regional features and baseline-corrected waveforms from the BDF recordings. It resumes by participant. Use `python prepare.py --force` when changing recordings, the encoder or preprocessing. The waveform cache takes additional disk space and stays under `work/`.

[main.py](main.py) fits the full controller on each 23-person training set, then replays the held-out stream. It writes fresh decisions and metrics to `work/replay/` before opening the published trace for comparison. It checks subject IDs, indices, labels, times, both routes and every quota, with exact action matching and absolute score tolerance 1e-12. Reproducing neural features to this precision can be hardware-sensitive. Use `--workers 1` to limit memory. Each worker constructs its own models.

For an existing local installation, set these optional environment variables before running Python.

| Variable | Required layout under the selected directory | Default |
|---|---|---|
| `WANDEREEG_DATA` | `dataset_2020/beh/beh_<id>_sart.csv` and `dataset_2020/eeg/sub<id>.bdf` | `../Detection/data/groningen` |
| `WANDEREEG_UPSTREAM` | `MW_EEG_CNN/code_matlab/pars_stfeats.mat` and optional `REVE/` | `../Detection/upstream` |
| `WANDEREEG_CACHE` | Writable scratch directory for prepared data and reruns | `work/` |

### Refit the upstream decision head and check the supplementary tables

```sh
python main.py --refit --workers 2
python supplement.py
```

Both modes of `main.py` train the budget controllers. The optional `--refit` also estimates the upstream deferral regression, stopping values, auxiliary cutoff and calibration from the training side of each split. The resulting traces are written to `work/refit/`. The earlier feature models, training reference distributions and out-of-person auxiliary Medformer scores are supplied in [checkpoints](checkpoints/). To regenerate the latter, see [Run the comparators](#run-the-comparators). These inputs are specific to the study folds and original recording order. The evaluation does not require a private experiment directory, a saved final test action, or model selection on the evaluation labels.

[supplement.py](supplement.py) reaggregates the released comparison, ablation and paired-interval tables into `work/supplement/`. It does not retrain the comparators.

## Experimental protocol

### Data and split

- [Groningen mind-wandering EEG](https://gin.g-node.org/cyj.sci/mind_wandering_EEG), Study B, `dataset_2020`, SART only. The downloader pins revision `d4f49244e5e480442abc179260c5f320db926459`. Channel order comes from [MW_EEG_CNN](https://github.com/christina109/MW_EEG_CNN/tree/c18d6233f989ef800efede24239b810f1cab0c69). Follow the respective data and model terms.
- Study A supplies fixed representation parameters through [Detection](../Detection/README.md). Study B supplies the behavioral outcomes used here. The [published cross-study detection task](https://pure.rug.nl/ws/portalfiles/portal/699792679/Jin_2023_J._Neural_Eng._20_026024.pdf#page=10) uses a different outcome.
- Among participants 301–330, IDs 305, 310, 315, 320, 325 and 330 are reserved and unscored. Leave one of the remaining 24 participants out per fold, fit on the other 23 and replay the held-out person chronologically. All benchmark variants use the same development people, ordering, decision points and quotas.
- **P1** is the local evaluation protocol defined in [protocol.py](protocol.py). The public dataset supplies the observations. The windowing, budgets and intervention objective are research choices made here.

### What counts as a decision?

Each group of nine stimuli contains eight Go trials (trigger 44) and one No-Go (trigger 33). At a boundary `j`, the current decision has observed trials `[0,j)`. The most recent group is `[j-9,j)`. Exclude boundaries that cross task blocks. Each participant contributes 30 or 42 opportunities. The results cover 912 windows.

A warning is a hit when the participant incorrectly presses on the No-Go trial in `[j,j+9)`. The position of that No-Go, the response, and the time to it are hidden when choosing the action. Subsequent windows may use previously observed outcomes. Outcome intervals do not overlap, so an error can earn credit once. There are 369 recorded commission errors, of which 300 have an eligible preceding decision. The other 69 count only in full-session coverage.

Lead time is the No-Go **stimulus onset** minus the onset of the last completed stimulus minus 2.1 seconds. This includes a fixed allowance for observing a response and excludes additional live-system latency. A prompt is a simulated allocation of one unit. Each person's quota is `round(n × budget / 100)` with Python rounding and known number of opportunities `n`. The primary budget is 20%. The replay also evaluates 10% and 30% using the same ranking scores and changing the available slots. Individual rounding gives 88, 176 and 280 prompts across the cohort.

## Policy

The [controller walkthrough](controller/README.md) maps each computation to its source and explains the learning targets. The decision compares the value of a warning now with the value of the future opportunity it would displace. The controller learns from recorded trajectories. It can change its own quota state, but no action changes the recorded EEG or behavior.

1. **Collect completed-trial evidence.** Read 32 channels at 512 Hz. Apply an average reference and a forward 0.5–40 Hz fourth-order Butterworth bandpass. Extract 720 samples starting 205 samples before each onset, resample to 360 samples at 256 Hz and subtract the average of samples 51–102. The frozen [encoder](../Detection/model/backbone.py) and [projection parameters](../Detection/model/base.json) produce a 512-dimensional representation and five evidence axes. Regional waveforms and response-aligned motor features are also retained. Only completed trials contribute to a decision.
2. **Estimate risk in context.** The [history model](model/eeg_history.py) combines behavior, the current run of Go trials, representation changes and prior errors. The scoring stack evaluates waveform timing, similar training histories and motor asymmetry. It updates evidence relative to the participant's observed history. The resulting score ranks opportunities. It is not a calibrated probability that a prompt will help.
3. **Construct an anchor schedule.** The [input head](model/policy.py) and [stopping critics](controller/prefix.py) estimate the value of waiting from training participants. Short and long horizon estimates, physiological context, costs of forced decisions and predicted return from replacing an alert supply a reference schedule. The [execution order](controller/__init__.py) lists the fitted dependencies. Their outputs stay in memory within a single fold.
4. **Learn the marginal value of a slot.** At each legal state, [horizon.py](controller/horizon.py) records the remaining opportunities and quota, the anchor action, and the cost of the marginal future opportunity. A training-only backward pass identifies the later opportunity that changes when one slot is consumed. The two returns are the difference in recorded hits and the difference in hits at least two seconds early. The [critic](controller/marginal.py) fits residuals after subtracting the predicted score gap. Two hidden layers with 32 and 16 units, three internal participant groups and two initializations give six predictions on the held-out person. Only training targets use later outcomes.
5. **Decide when to advance a prompt.** The [policy](controller/policy.py) matches a state in the 30% budget at the same instant and in the same class of displaced opportunities, using the nearest marginal price. It keeps the actual budget's price. A change must have positive estimated advantage on both returns after subtracting ensemble spread. On the anchor path it can advance a warning. Once ahead of schedule it decides when to restore the quota balance. The policy enforces exact counts at exhaustion and when all remaining slots must be used.
6. **Report two execution routes.** [Ranking](controller/ranking.py) transfers a score from the long-horizon model. [Projection](controller/forced.py) adjusts scores at the primary budget against training-derived thresholds. **WanderEEG** uses the same finite-horizon [allocator](model/common.py) as the comparators. **WanderEEG-direct** executes the learned decisions for each quota. They share one ranking score, so their rank metrics are identical. The decision metrics can differ at other budgets.

## Baselines

Five methods were adapted from author repositories. Their published benchmarks have different labels, populations or operating points. All numbers below come from the same Study B replay. [Source manifest](baselines/upstream.csv) records commit-pinned URLs and SHA-256 digests. [Training](baselines/train.py) imports the upstream architectures or pipeline and supplies the common task, labels and allocator.

| Comparator | What is evaluated here |
|---|---|
| [Medformer](https://github.com/DL4mHealth/Medformer) | Multi-scale medical time-series classifier with patches of 1, 3 and 5 trials. Truncate one unpaired cosine for the odd sequence length. Its 558-feature fold scores are also auxiliary evidence in the scoring stack. |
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
| **WanderEEG** | **125** | **71.02** | **41.67** | **75.41** | **52.52** | **75.22** | **66.67** | **66.65** | **51** | **11.29** |

For a fixed input width of **558**, the external models obtained the following results. Compare these rows when the baseline feature set must be identical.

| Method | Hits | Precision | Recall | Within AUROC | F1 |
|---|---:|---:|---:|---:|---:|
| Medformer | 70 | 39.77 | 23.33 | 49.38 | 29.41 |
| ROAMM-RF | 55 | 31.25 | 18.33 | 46.94 | 23.11 |
| EEG-Deformer | 43 | 24.43 | 14.33 | 44.70 | 18.07 |
| TLS-GRU | 58 | 32.95 | 19.33 | 47.39 | 24.37 |
| TimesNet | 58 | 32.95 | 19.33 | 47.61 | 24.37 |

### Budget trade-off

| Execution | Budget | Prompts | Hits | False prompts | Precision | Eligible recall | Full coverage | F1 | Accuracy | BA | Hits ≥2 s | Lead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Allocator | 10% | 88 | 62 | 26 | 70.45 | 20.67 | 16.80 | 31.96 | 71.05 | 58.21 | 57 | 11.20 |
| Allocator | 20% | 176 | 125 | 51 | 71.02 | 41.67 | 33.88 | 52.52 | 75.22 | 66.67 | 116 | 11.29 |
| Allocator | 30% | 280 | 156 | 124 | 55.71 | 52.00 | 42.28 | 53.79 | 70.61 | 65.87 | 143 | 10.96 |
| Direct | 10% | 88 | 54 | 34 | 61.36 | 18.00 | 14.63 | 27.84 | 69.30 | 56.22 | 51 | 11.64 |
| Direct | 20% | 176 | 125 | 51 | 71.02 | 41.67 | 33.88 | 52.52 | 75.22 | 66.67 | 116 | 11.29 |
| Direct | 30% | 280 | 141 | 139 | 50.36 | 47.00 | 38.21 | 48.62 | 67.32 | 62.14 | 130 | 11.22 |

For the common allocator, moving from 20% to 30% adds 104 prompts, 31 hits and 73 false prompts. At all operating points within-person AUROC is 75.41%, macro AUROC 76.54% and macro AP 66.65%.

### How to read the metrics

- Precision = hits / prompts. Eligible recall = hits / 300. Full coverage = hits / 369. The primary confusion counts are 125 true positives, 51 false positives, 175 false negatives and 561 true negatives.
- F1 is the harmonic mean of precision and eligible recall. Accuracy is correct window decisions / 912. BA is the mean of sensitivity and specificity. With a fixed quota, these metrics are coupled through the hit count.
- Within-person AUROC pools correctly ordered positive–negative pairs from the same person, giving half credit for ties. The main score is 5,140 / 6,816. Macro AUROC and average precision (AP) weight each participant equally. Mean lead time includes correct warnings only. A false prompt means no recorded target error in that window. It does not measure subjective annoyance.
- [Paired uncertainty](results/confidence_intervals.csv) uses 10,000 participant-level bootstrap resamples with seed 36. Compared with Medformer (558), there were 55 more hits under the same quota. Precision increased by 31.25 percentage points (95% interval 21.91–40.56), eligible recall by 18.33 points (12.46–25.81). Twenty-one participants gained hits, two tied and one lost hits.

### What did the final decision rule change?

The [six ablations](results/ablation.csv) use the same folds and budgets. At 20%, the anchor, reranked anchor, two-sided policy and one-slot advance cap each hit 124 errors. Delay alone hit 123. Keeping the original ranking with the new actions hit 125, with within-person AUROC of 75.04% versus 75.41% for the released score. Relative to the anchor, four replacements gained two hits and lost one. Only one participant had a net gain. The improvement in hit count is small and may be sensitive to the training split.

## Scope and limitations

The same 24 development participants were used repeatedly to select the architecture and decision rule. The paired intervals describe this cohort and omit selection uncertainty. Independent evaluation is still needed. The study tests **advance warning under a prompt budget**. It cannot estimate a treatment effect, establish whether every error involved mind wandering, or show how long recovery would take. The recorded trajectory is replayed unchanged after each simulated decision. The score is tuned on a development cohort with known opportunity counts. The reserved participants have no reported performance here. The external models were adapted to this task, so the comparisons do not establish a published intervention benchmark record.

[Complete result index](results/README.md) · [Fold inputs](protocol.py) · [Metric definitions](metrics.py) · [Verification](verify.py)
