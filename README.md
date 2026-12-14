# WanderEEG: EEG Decoding of Mind Wandering across Cognitive Tasks

WanderEEG uses a short EEG segment and the current task to predict whether a participant will report mind wandering at the next thought probe.

The model combines a shared EEG score with a task-specific adjustment. Each training fold includes both the Sustained Attention to Response Task (SART) and visual search (VS). We evaluate the model on new participants performing the same two tasks.

## Requirements and installation

Requirements include Git, Python 3.12 and the packages in [requirements.txt](requirements.txt).

```sh
git clone https://github.com/StephenDouJ/WanderEEG.git
cd WanderEEG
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

### 3. Retrain the per-channel classifiers (optional)

After preprocessing in step 2, use an NVIDIA GPU and [PyTorch 2.7.1 for CUDA 11.8](https://pytorch.org/get-started/previous-versions/#v271). The rebuild downloads and verifies the [encoder and electrode coordinates](model/representation.py) on first use.

```sh
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python tools/prepare.py --rebuild-inputs
python main.py
```

The original per-channel weights are unavailable. Rebuilding trains 960 classifiers for 200 epochs each and resumes from completed classifiers. The full retraining run has yet to be verified.

`main.py` applies the released readouts to `.local/rebuilt/signals.npz` and prints the metrics. It raises an error if any classification changes or any absolute score difference exceeds `1e-7`.

## Data

[Groningen Study A](https://gin.g-node.org/cyj.sci/mind_wandering_EEG) includes 30 participants and two sessions per participant. The [event markers](https://github.com/christina109/MW_EEG_CNN) link 2,685 self-reports to 5,145 EEG windows (32 channels × 360 samples at 256 Hz). Model selection and five-fold evaluation used the same cohort, with six participants held out per fold.

## Example from Experiment 3

Each row shows the within-participant EEG contrast (mind wandering minus task-related thought) for both tasks combined, SART alone and visual search alone, followed by the difference between tasks (VS − SART).

**Mean P3 voltage (250–600 ms after stimulus onset)**

![Four scalp maps of P3 voltage differences. White rings mark Pz.](experiment/experiment%203/p3.png)

**Log alpha power (8.5–12 Hz)**

![Four scalp maps of differences in log alpha power. White rings mark Fz and Pz.](experiment/experiment%203/alpha.png)

## Copyright

© 2026 The WanderEEG authors. Third-party data, code and weights belong to their respective owners.
