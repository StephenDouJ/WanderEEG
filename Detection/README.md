# WanderEEG: EEG Decoding of Mind Wandering across Cognitive Tasks

WanderEEG predicts a mind-wandering report from EEG recorded before a thought probe. The two tasks are the Sustained Attention to Response Task (SART) and visual search (VS). Each fold holds out six people and includes both tasks in training. This evaluation tests transfer to new participants performing familiar tasks.

![WanderEEG model overview](docs/architecture.png)

The diagram illustrates the shared architecture. Study A uses two tasks. The task-specific readouts are detailed below.

### Study A results

| Method | Accuracy | Balanced accuracy | AUROC | Precision | Recall | F1 |
|:--|--:|--:|--:|--:|--:|--:|
| Base | 63.013 | 58.163 | 60.422 | 52.609 | 37.247 | 43.615 |
| **WanderEEG** | **69.504** | **66.767** | **70.966** | **61.530** | **54.960** | **58.059** |

All values are percentages pooled over 5,145 held-out windows. A score above 0.5 predicts mind wandering. AUROC uses continuous scores with half credit for ties. See the [full comparison](experiment/experiment%201/pooled.csv), [fold results](experiment/experiment%201/fold.csv) and [task breakdown](experiment/experiment%201/task.csv). Model selection used this cohort, so an independent cohort is still needed to assess generalization.

WanderEEG correctly classified 3,576 windows (1,086 true positives and 2,490 true negatives). There were 679 false positives and 890 false negatives. Among pairs from the same person, visit and task, AUROC was 55.510%. This [within-session measure](experiment/experiment%202/pair_auc.csv) tests how well scores distinguish moments within a recording.

### How the model works

1. [Shared readout](model/wandereeg.py). EEG encoders, spectral evidence and recording context provide a shared score and task-conditioned estimates.
2. [Calibration](model/correction.py). The four training folds yield four overlapping groups of three. The model pools evidence across these groups, including response timing, phase, spatial covariance and agreement among classifiers. The [VS reference bank](model/transport.py) uses reports from source participants only.
3. [Temporal refinement](model/dynamics.py). For SART, the model compares forward and time-reversed quadratic fits within each channel, aligns their polarity within a recording and adjusts the score using local contrasts among windows with similar probabilities.

4. [Task-specific evidence](model/refinement.py). The [visual search readout](model/visual.py) measures changes in regional dependence and matches scalp maps across time. It uses templates from the training folds to estimate response amplitude and latency. The [SART readout](model/inhibition.py) combines neighborhood reconstruction, time-asymmetric patterns, slow-wave trough coverage and changes in regional connectivity. Each stage averages three source-pair projections within a pool, then averages the updates from the four pools that exclude the target fold. The fixed [projection weights and scales](model/evidence.npz) are separate from the reference predictions.

The evaluation uses unlabeled windows from the same session for normalization and local comparisons. It is an offline protocol. Scores can depend on later windows in the same recording, so they should not be used as prospective alerts without a separate causal replay evaluation. The supplied parameters and event-order checks are specific to Study A.

## Requirements and installation

Requirements include Git, Python 3.12 and the packages in [requirements.txt](requirements.txt).

```sh
git clone https://github.com/StephenDouJ/WanderEEG.git
cd WanderEEG/Detection
python -m venv .venv
```

Activate the environment from the repository root.

- Windows PowerShell `.\.venv\Scripts\Activate.ps1`
- Linux or macOS `source .venv/bin/activate`

```sh
python -m pip install -r requirements.txt
python verify.py
```

`verify.py` checks file hashes and recalculates six metrics from the published counts.

## Reproducing the experiments

### 1. Check predictions against the behavioral records

Reconstruct the labels from behavioral records and event markers, then verify each model’s confusion matrix and AUROC.

```sh
python tools/fetch.py --cohort 2019 --metadata-only --authors
python tools/prepare.py --check-scores
```

### 2. Rerun the three analyses

The analyses use [released predictions](results/predictions.csv) and about 76 GB of raw EEG. Run the commands in order. They overwrite matching files in each experiment directory.

```sh
python tools/fetch.py --cohort 2019 --authors
python tools/prepare.py

python "experiment/experiment 1/benchmark.py" aggregate
python "experiment/experiment 2/within.py"
python "experiment/experiment 3/physiology.py"
python "experiment/experiment 3/reliance.py"
python "experiment/experiment 3/reliance.py" --sensitivity
python "experiment/experiment 3/reliance.py" --boundary
```

The third analysis includes two types of comparisons. Whole-window exchanges use the complete score. Waveform perturbations measure the voltage and spectral contributions while holding other paths fixed. They do not rerun every calibration step on perturbed EEG.

### 3. Run model inference

After preprocessing, use the upstream feature archive if you already have it. It contains channel classifier outputs, source-fold ensemble outputs and EEG embeddings. The repository excludes this data-derived archive and the raw recordings.

```sh
python main.py --inputs /path/to/signals.npz --save .local/computed.npz
python verify.py --computed .local/computed.npz
```

[main.py](main.py) computes the probabilities before reading the reference scores for comparison. It reports the confusion matrix and six metrics. It fails if a WanderEEG decision changes or if any absolute score difference for WanderEEG or Base exceeds `1e-7`. With no `--inputs` argument it uses `.local/rebuilt/signals.npz`.

### 4. Build upstream inputs from raw recordings

After preprocessing in step 2, use an NVIDIA GPU and [PyTorch 2.7.1 for CUDA 11.8](https://pytorch.org/get-started/previous-versions/#v271). The rebuild downloads and verifies the [encoder and electrode coordinates](model/representation.py) on first use.

```sh
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python tools/prepare.py --rebuild-inputs
python main.py
```

This step trains 960 classifiers for 200 epochs each and resumes from completed classifiers. The original per-channel weights are unavailable. Inference has been checked using the prepared upstream features. Reproducing those features by full retraining remains unverified and may change the scores.

## Data

[Groningen Study A](https://gin.g-node.org/cyj.sci/mind_wandering_EEG) includes 30 participants and two sessions per participant. The [event markers](https://github.com/christina109/MW_EEG_CNN) link 2,685 self-reports to 5,145 EEG windows (32 channels × 360 samples at 256 Hz). The same report can label multiple windows.

## Example from Experiment 3

Each row shows the within-participant EEG contrast (mind wandering minus task-related thought) for both tasks combined, SART alone and visual search alone, followed by the difference between tasks (VS − SART).

**Mean P3 voltage (250–600 ms after stimulus onset)**

![Four scalp maps of P3 voltage differences. White rings mark Pz.](experiment/experiment%203/p3.png)

**Log alpha power (8.5–12 Hz)**

![Four scalp maps of differences in log alpha power. White rings mark Fz and Pz.](experiment/experiment%203/alpha.png)

## Copyright

© 2026 The WanderEEG authors. Third-party data, code and weights belong to their respective owners.
