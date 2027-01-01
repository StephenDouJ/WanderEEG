# WanderEEG
## Mind-wandering detection and adaptive intervention timing

WanderEEG investigates two linked questions. Can EEG distinguish moments when someone reports mind wandering? Given a limited number of prompts, when should a system flag a possible mistake? The second question matters because interrupting a task also has a cost.

| Module | Data and prediction target | Development result | Reproduce |
|---|---|---|---|
| [Detection](Detection/README.md) | Groningen Study A. Predict a thought-probe report during SART or visual search. | 69.504% accuracy, 66.767% balanced accuracy, 70.966% AUROC on 5,145 windows | [Scores and experiments](Detection/README.md#reproducing-the-experiments) |
| [Intervention](Intervention/README.md) | Groningen Study B. Choose when to flag an upcoming No-Go commission error in SART. | 125 correct warnings in 176 prompts, 71.02% precision, 41.67% eligible-event recall, 11.29 s mean lead time | [Protocol and results](Intervention/README.md#experimental-protocol) |

## How the two modules connect

Study A supplies the fixed EEG encoder and five projection axes. The Study B policy combines their outputs with recent EEG and response history. After each completed group it can spend one prompt or wait. The next observed group updates its history.

Study B contains recorded behavior, with no randomized prompt versus wait assignment for this policy. The replay measures **when the system could have warned**. The number of errors that an actual prompt would prevent remains unknown. The modules predict different outcomes on different cohorts, so their accuracy values cannot be compared as a before-and-after improvement.

## Quick checks

From this directory, use Python 3.12 in a fresh environment. These checks use released outputs and require no raw EEG.

```sh
python -m pip install -r Intervention/requirements.txt
python Detection/verify.py
python Intervention/verify.py
```

For full experiments, follow the README in the corresponding folder. Keep both directories together for raw EEG preparation. Detection retains its original project layout. Intervention uses its own folds, settings, outputs and verification code. Neither folder ships the raw recordings.

