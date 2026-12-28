# Study B outputs

The **unit of analysis** is a decision at a nine-trial boundary. `person` is the public study ID. `idx` is the number of completed trials at that boundary. `budget` is a percentage. The same window appears once at each budget. Never pool the three budgets as independent data.

| Question | Files |
|---|---|
| What did the frozen policy achieve? | [Three operating points](main_results.csv), [fold statistics](per_subject.csv), [window-level decisions](decisions.csv) |
| What did the five adapted models and behavioral controls achieve? | [All 27 configurations and the policy](baseline_comparison.csv), [compressed comparator predictions](baseline_decisions.csv.gz), [paired bootstrap intervals](confidence_intervals.csv) |
| What did simple timing rules achieve? | [Reference controls](reference_controls.csv), [fold counts](control_folds.csv), [paired intervals](control_intervals.json) |
| Did auxiliary verification matter? | [Gate ablations](ablation.csv), [all gate scores and decisions](ablation_decisions.csv.gz), [deferred and released prompts](release.csv), [score and calibration effects](attribution.csv) |
| Where did changes occur? | [Boundary groups](groups.csv), [lead time totals](timing.csv), [replacements](exchange.csv), [large-margin changes](distant.csv) |
| How sensitive was the policy to training supervision? | [Conditional deletions](sensitivity.csv), [fold-level deletion results](sensitivity_people.csv) |

## Reading the files

- `y=1` denotes a recorded No-Go commission error in the next nine stimuli. `alarm=1` is a simulated prompt. `score` is continuous. `lead` is in seconds and contributes to the mean only for correct warnings. `total_errors` is a participant-level count repeated on each row. Never sum it across windows.
- Join comparator predictions to the outcome columns in `decisions.csv` by `person,idx,budget`. Join gate ablations by `person,idx` after selecting the 20% budget. In the aggregate tables, `useful` counts hits with at least two seconds of lead time. `late` counts prompts in the final quarter of a person's opportunities. `wins/pairs` gives within-person AUROC as a fraction. The main metrics table reports percentages. Per-person `ap` and `auc` in `per_subject.csv` are fractions.
- The reference controls without a width suffix use the 22-feature view for the external models. `auc` in that table is within-person AUROC. In the interval files, differences are WanderEEG minus comparator in percentage points. Wins and losses count people by hit difference.
- In gate tables, `base` is the scoring stack before the last adjustment, `main` is the released rule, `vote` uses auxiliary allocation, `core` uses the core median, `both` requires both criteria, `original` removes the auxiliary veto, and `history` uses historical error rates. These are diagnostic variants of the one released model. `skip` and `release` are trial boundaries. A value of −1 means no change.
- In `sensitivity.csv`, `drop=-1` denotes all training supervision. Each other row excludes the named person's supervision from the final policy fit when that person is in a training fold. Earlier scoring functions and the calibration population remain fixed. In the held-out fold of the named person, nothing changes.
- The only historical information used online comes from completed trials. The tables contain outcomes for offline evaluation. Do not feed those labels to a policy before their corresponding interval ends.

See the [protocol](../README.md#experimental-protocol) and [metrics implementation](../metrics.py).

