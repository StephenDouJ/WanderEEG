# How the warning policy is fitted

Start with [fit_fold](./__init__.py). Its inputs are 23 participants' labelled training windows and one unlabelled test stream, ordered by participant and trial. Every worker holds intermediate outputs in [fold-local memory](state_store.py). The sequence in `ORDER` is a dependency order for reproducing one fitted system. It does not select a winner by testing the alternatives on the held-out person.

## From an EEG window to an action

| Question | Computation | Entry points |
|---|---|---|
| How risky is the next group? | Apply the fixed fold-specific EEG and behavior models to completed trials. The optional refit replaces the deferral head of this evidence stack. | [Evidence](../model/policy.py), [head fit](../model/fit.py) |
| How much is waiting worth? | Fit an initial schedule, then estimate short and long returns, including the cost of displacing another warning. | [Bootstrap schedule](prefix.py), [short](short_horizon.py), [long](long_horizon.py), [joint](combined.py) |
| What alternatives are feasible? | Evaluate action pairs at the same moment, compare trajectories at different budgets, and correct the value of holding, spending or returning a slot. | [Paired actions](action_pair.py), [remaining quota](ledger.py), [continuations](multiple_paths.py), [cancellation](cancellation.py) |
| Which comparisons should change the reference actions? | Estimate costs of missed opportunities and terminal exchanges. Separate the schedule used as the anchor from its risk ordering. | [Costs](forced.py), [terminal option](terminal.py), [anchor](outcomes.py), [calibration](calibration.py), [ordering](distill.py) |
| Is advancing the alert useful? | Estimate both coverage and timely coverage over the remaining horizon, transfer the ordering, and compare action advantages with ensemble disagreement. | [State enumeration and targets](horizon.py), [training](marginal.py), [ensemble](downside.py), [score transfer](ranking.py), [action rule](policy.py) |

## Marginal return

At a decision with `h` windows remaining and `k` slots, spending one slot changes which later opportunity can be covered. The anchor separates later opportunities into two streams, those it schedules and those it skips. Each stream has a marginal price table fitted from training scores. The price of the next slot depends on how many opportunities and slots are left in that stream.

During fitting, a reverse scan over **training** windows identifies the displaced opportunity `l` for each feasible state at window `j`. Let `r[j]` contain two indicators, an eligible error and an eligible error with at least two seconds of lead time. With score gap `g` equal to current score minus estimated opportunity cost, the network target is

```text
residual[j, k] = r[j] - r[l] - g
```

The two outputs share the same scalar gap. The network samples remaining quotas cyclically within a window so a long horizon cannot dominate training. At application time the policy adds the gap back to the predicted residuals. A change must be favorable for both indicators after an uncertainty penalty. The standard deviation describes agreement among fits. It is not a confidence interval for intervention benefit.

The policy matches the wide-budget estimate at the **current** decision using the same opportunity stream and closest price. The live ledger always uses the requested budget. With zero slots, wait. When slots equal remaining opportunities, spend. At other states the reference action can be advanced while aligned with the anchor, and the learned continuation chooses how to settle the difference after an advance.

## Reading a fold

The `tr_` and `te_` keys refer to training and held-out arrays. `ref` holds the training scores used by the allocator. Scores and actions are separate outputs. Training targets may use later events of training people. Test features may read the completed prefix only. The number of windows in the session is known. The test label, target latency and full-session error total are removed before fitting and joined back by [main.py](../main.py) for evaluation.

For the final layer, [policy.route](policy.py) returns actions, a seven-column trace and an input score. The trace contains slots before the action, remaining windows, chosen action, whether it differs from the anchor, input score, anchor slots and advantage margin. The allocator uses [projected scores](forced.py). Direct decisions use the requested budget's own trajectory.

| Published ablation | Final routine mode |
|---|---|
| Anchor | `initial` |
| Anchor reranked | `rank` |
| Two-sided | `wide` |
| Delay only | `late` |
| Advance cap | `one` |
| Original ranking | `raw` |

[Released comparisons](../results/README.md) report both execution routes at all three budgets. These are retrospective warnings for recorded errors. Prompt-induced changes to the trajectory cannot be learned from this recording.
