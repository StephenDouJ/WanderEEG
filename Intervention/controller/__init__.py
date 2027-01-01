"""Hierarchical finite-budget controllers for chronological replay."""

from .state_store import Outputs, current, load
from .prefix import build
from . import policy
from model import policy as evidence
from model.common import weights

ORDER = (
    "schedules",
    "action_pair",
    "rank_pair",
    "evoked",
    "deletion",
    "delay_score",
    "response",
    "reliability",
    "stress",
    "parallel",
    "agreement",
    "common_margin",
    "regularized",
    "delayed_rank",
    "joint",
    "centered",
    "online",
    "reserve_price",
    "settlement",
    "ledger",
    "alignment",
    "transfer",
    "deviation",
    "multiple_paths",
    "cancellation",
    "advance",
    "conditional",
    "marginal",
    "value",
    "isotonic",
    "covariance",
    "time_gate",
    "mandatory",
    "feedback",
    "loss_gate",
    "defer",
    "option_values",
    "residual",
    "attainable",
    "transported",
    "paired",
    "preference",
    "terminal",
    "terminal_distribution",
    "pooled",
    "temporal",
    "outcomes",
    "auxiliary",
    "calibration",
    "distill",
    "horizon",
    "downside",
    "ranking",
    "policy",
)


def fit_fold(train, test, p, refit=False):
    """Fit one training split and predict the unlabelled, chronological test stream."""
    if test.person.nunique() != 1 or test.person.iloc[0] != p or p in set(train.person):
        raise ValueError("Expected a disjoint single-participant test stream")
    aux = weights(p, "policy")
    if refit:
        from model.fit import fit

        aux = fit(train, p)
    ref = aux["ref"]
    b = evidence.replay(test, p, aux)
    values = {name: Outputs(v) for name, v in build(train, test, ref, b, load).items()}
    values["reference"] = Outputs(ref=ref, main=b)
    token = current.set(values)
    try:
        for name in ORDER:
            a, c, trace, w = load(name).candidate(train, test, ref, b)
            values[name] = Outputs(
                **c, ref=a["main"], state=trace, **{"fit_" + k: v for k, v in w.items()}
            )
        direct = {k: policy.direct(test, b, w, k)[1] for k in (10, 20, 30)}
        return a["main"], c["main"], direct
    finally:
        current.reset(token)
