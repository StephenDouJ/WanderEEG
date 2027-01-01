"""Fit the budget and stopping critics for one outer fold, entirely in memory."""

import numpy as np


def build(tr, te, ref, b, load):
    """Use training labels and the two input score vectors, never held-out outcomes."""
    if "y" not in tr or {"y", "lead", "total_errors"}.intersection(te.columns):
        raise ValueError("Only the training rows may include outcomes")
    if set(tr.person).intersection(te.person):
        raise ValueError("Training and replay participants must be disjoint")
    if len(tr) != len(ref) or len(te) != len(b):
        raise ValueError("Input score lengths do not match the fold")
    weights = load("reserve").fit(tr, ref)
    for stage in ("stopping", "duration", "tails", "split_stop"):
        load(stage).fit(tr, ref, weights)
    trace = weights.pop("cross_trace")
    group = weights.pop("cross_group")
    features = weights.pop("cross_rows")
    # Preserve the calibration tables for all the input policies. Only the
    # training scores determine slot prices and their projection thresholds.
    for stage in (
        "projection",
        "release_cost",
        "refresh",
        "margin",
        "loss",
        "protection",
        "distribution",
        "shrink",
        "interruption",
    ):
        model = load(stage)
        if stage in ("release_cost", "distribution", "shrink", "interruption"):
            model.fit(tr, ref, weights)
        elif stage == "refresh":
            model.refresh(tr, ref, weights, trace, group, features)
        elif stage == "margin":
            weights["tau"] = np.array(ref.std() * 0.05)
        elif stage == "loss":
            model.fit_cost(tr, weights, features, weights["refresh"])
        train, _ = model.scores(tr, ref, weights, True)
    test, teacher = model.scores(te, b, weights)
    expert = dict(test, ref=train["main"], state=teacher["main"][1])
    expert.update({"fit_" + k: v for k, v in weights.items()})

    # Each horizon starts with the same expert weights. The fitted short and
    # long critics then supply the two views of the joint decision rule.
    levels = {}
    for stage in ("neural_quota", "short_horizon", "long_horizon", "combined"):
        model = load(stage)
        price = model.a.price_table
        w = weights.copy()
        if stage == "neural_quota":
            w["p388"] = price(expert["ref"])
        else:
            w.update(
                old_train=expert["ref"],
                old_eval=expert["main"],
                anchor_train=levels["neural_quota"][0],
                anchor_eval=levels["neural_quota"][1],
                price448=price(levels["neural_quota"][0]),
            )
            if stage == "combined":
                for key, previous in (
                    ("short", "short_horizon"),
                    ("long", "long_horizon"),
                ):
                    w[key + "_train"], w[key + "_eval"] = levels[previous]
                    w[key + "_price"] = price(levels[previous][0])
        train, _, _ = model.scores(tr, ref, w, True)
        test, state, paths = model.scores(te, b, w)
        levels[stage] = train["main"], test["main"]
    for key, (values, risk) in paths.items():
        w["path_" + key] = np.nan_to_num(values)
        w["risk_" + key] = risk
        w["rank_" + key] = test[key]
    joint = dict(test, ref=train["main"], state=state)
    joint.update({"fit_" + k: v for k, v in w.items()})
    return {"interruption": expert, "combined": joint}
