# Reading the Study B replay results

The primary comparison uses a 20% prompt budget on the same 24 development participants. Both routes issue 176 simulated prompts and flag 125 of the 300 eligible No-Go errors. Of these hits, 116 precede the No-Go stimulus by at least two seconds. The remaining nine hits had less than two seconds of lead time. The policy issued 51 false alarms. No participant received an intervention.

| Route | 10% hits / prompts | 20% hits / prompts | 30% hits / prompts |
|---|---:|---:|---:|
| WanderEEG | 62 / 88 | 125 / 176 | 156 / 280 |
| WanderEEG-direct | 54 / 88 | 125 / 176 | 141 / 280 |

`WanderEEG` applies the common allocator to the policy scores. `WanderEEG-direct` uses the policy's own decisions. They share the same score for ranking and agree on every action at the primary budget. Their actions can differ under other budgets.

## File index

| Question | Files |
|---|---|
| What happened at each budget? | [Pooled metrics](main_results.csv), [fold statistics](per_subject.csv), [individual decisions](decisions.csv) |
| How do the two routes compare with the author-code models and behavioral rules? | [All operating points](baseline_comparison.csv), [27 comparator traces](baseline_decisions.csv.gz), [paired differences](confidence_intervals.csv) |
| What about simpler controls and alternative supervision? | [Secondary comparisons](reference_controls.csv), [control fold counts](control_folds.csv), [paired differences](control_intervals.csv) |
| Which policy choices matter? | [Ablation metrics](ablation.csv), [variant traces](ablation_decisions.csv.gz) |

## Counts and units

- A row of the main trace is keyed by `method, budget, person, idx`. The development set has 912 decision windows, evaluated under two routes and three quotas. These 5,472 decisions reuse the same windows. Never pool them as independent observations.
- `person` is the public study ID. `idx` counts completed trials. `y` records a commission error during the next nine trials. `alarm` records a simulated prompt. `score` ranks opportunities. `lead` is the interval in seconds until the next No-Go stimulus. Mean lead time includes hits only. `total_errors` repeats a participant-level count across rows.
- Attach labels to a compressed trace by selecting **one** route from [decisions.csv](decisions.csv) and joining on `person, idx, budget`. Keep the labels out of the online policy.
- Eligible recall uses 300 errors at decision windows. Full coverage uses all 369 errors. `useful` counts hits with at least two seconds of lead time. `late` counts prompts during the final quarter of each person's opportunities.
- `wins / pairs` gives within-person AUROC as a fraction. A tied pair earns half credit. The primary score is 5,140 / 6,816. Pooled discrimination metrics are percentages. Per-person `ap` and `auc` in [per_subject.csv](per_subject.csv) are fractions.
- The secondary comparisons report `auc` as within-person AUROC in percent. External method names without a width use the 22-feature view. Random timing is evaluated in expectation, so some counts are fractional.

## Uncertainty and ablations

Both interval tables use 10,000 paired participant bootstrap resamples with seed 36 at the primary budget. Each difference is the indicated policy minus the comparator in percentage points. Win, tie and loss count participants by hit difference. These descriptive intervals exclude uncertainty from repeated model selection on the development cohort.

The [controller walkthrough](../controller/README.md) links the six ablations to their implementation. Each runs through the common allocator and the direct decision rule at all three budgets.

| Variant | Change |
|---|---|
| Anchor | Keep the incumbent schedule and score before the final policy adjustment. |
| Anchor reranked | Keep the anchor's direct actions and replace the ranking score. |
| Two-sided | Allow both advances and deferrals when the current quota matches the anchor. |
| Delay only | Allow only deferrals when the current quota matches the anchor. |
| Advance cap | Limit cumulative advances relative to the anchor to one slot. |
| Original ranking | Keep the final direct decisions and use the anchor score before projection. |

From the module directory, run `python supplement.py` to rebuild the seven summary tables in the scratch directory from the published traces and control counts. Run `python verify.py` to compare all seven with their released versions and verify file hashes. To run the model on EEG and behavioral inputs, follow the [reproduction instructions](../README.md#reproduction).
