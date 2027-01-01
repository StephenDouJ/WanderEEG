"""A second, neural optimal stopping decision only for the one reserved alert."""

from .state_store import load
import numpy as np

a = load("reserve")


def context(d, b):
    return np.c_[
        b,
        a.history(d, b),
        d.history,
        d.last_err,
        d.go_dev,
        d.go_var,
        d.level,
        d["shift"],
        d.variation,
    ]


def opportunities(tr, ref, w):
    # k ordinary alerts will be made in h steps, leaving exactly h-k release options.
    x = context(tr, ref)
    rows = []
    slots = []
    steps = []
    weights = []
    end = []
    for ix in tr.groupby("person").indices.values():
        n = len(ix)
        for budget in (10, 20, 30):
            k = round(n * budget / 100)
            for t, j in enumerate(ix):
                h = n - t
                if k and (h == k or ref[j] >= w["price"][h - 1, k - 1]):
                    k -= 1
                    continue
                rows.append(j)
                slots.append(h - k)
                steps.append(h)
                weights.append(budget)
                end.append(h - k == 1)
            assert k == 0 and end[-1]
    return (
        np.c_[x[rows], slots, steps, weights],
        np.array(rows),
        np.array(slots),
        np.array(end),
    )


def fit(tr, ref, w):
    x, i, s, last = opportunities(tr, ref, w)
    v = np.zeros(43)
    for j in range(1, len(v)):
        v[j] = np.maximum(ref[i], v[j - 1]).mean()
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    z = ((x - mu) / sd).clip(-3, 3)
    w.update(stop_mu=mu, stop_sd=sd, stop_v=v)
    now = ref[i]
    reward = 0.8 * now + 0.2 * tr.y.to_numpy()[i]
    threshold = v[s - 1]
    action = last | (now >= threshold)
    for step in (1, 2):
        # Move backwards on training-only opportunities, skipping all ordinary alerts.
        y = np.zeros(len(i))
        following = 0.0
        for j in range(len(i) - 1, -1, -1):
            if not last[j]:
                y[j] = following
            if action[j]:
                following = reward[j]
        co = a.learn(z[~last], (y - threshold)[~last], 36 + step)
        for j, p in enumerate(co):
            w[f"stop_{step}_{j}"] = p
        action = last | (
            now >= threshold + 0.5 * a.predict(z, co).ravel().clip(-0.1, 0.1)
        )
    return w


def roll(d, b, w, budget):
    q = a.estimates(d, b, w)[0]["main"]
    anchor = a.execute(d, b, w, budget, q, "main")
    x = context(d, b)
    results = {"original": anchor}
    for step, key in [(0, "iid"), (1, "one"), (2, "main")]:
        rank = b.copy()
        out = np.zeros(len(d))
        status = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            n = len(ix)
            k = round(n * budget / 100)
            extra = 0
            for t, j in enumerate(ix):
                h = n - t
                slots = h - k
                c = w["price"][h - 1, k - 1] if k else np.inf
                old = k > 0 and (h == k or b[j] >= c)
                take = old
                if old and not extra and slots > 0 and q[j, k] < 0:
                    take = False
                    rank[j] = np.clip(c + q[j, k], 0.001, 0.999)
                    status[j] = -1
                elif not old and extra:
                    price = w["stop_v"][slots - 1]
                    if step and slots > 1:
                        f = np.r_[x[j], slots, h, budget][None, :]
                        z = ((f - w["stop_mu"]) / w["stop_sd"]).clip(-3, 3)
                        co = [w[f"stop_{step}_{r}"] for r in range(6)]
                        price += 0.5 * a.predict(z, co).ravel()[0].clip(-0.1, 0.1)
                    take = slots == 1 or b[j] >= price
                    if take:
                        status[j] = 2 if slots == 1 else 1
                        if k:
                            rank[j] = min(0.999, c + 0.001)
                out[j] = take
                extra += int(old) - int(take)
                k -= int(old)
                assert extra in (0, 1) and k + extra <= h - 1
            assert k == extra == 0
        results[key] = (rank, out, status)
    return results
