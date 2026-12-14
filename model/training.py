"""Cross-fitted readouts and risk minimization."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import itertools

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import backbone as core
else:
    import backbone as core


def fit_direction(groningen, offset, features, label, weight, count):
    """Fit the direction coefficients by penalized report likelihood."""
    from scipy.optimize import minimize

    sign = 2 * offset.new_tensor(label)[:, None] - 1

    def objective(x):
        coef = features.new_tensor(x, requires_grad=True)
        trial = offset + features @ coef
        loss = weight @ groningen.standalone_probe_loss(sign * trial) + coef.square().sum() / (2 * count)
        (gradient,) = torch.autograd.grad(loss, coef)
        return float(loss.detach()), gradient.detach().cpu().numpy()

    origin = np.zeros(features.shape[-1])
    baseline, _ = objective(origin)
    result = minimize(objective, origin, jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 80})
    value, derivative = objective(result.x)
    norm = float(np.abs(derivative).max())
    if not np.isfinite([value, norm]).all() or norm > 2e-6 or value > baseline + 1e-12:
        raise ValueError(f"Report likelihood did not converge ({norm:.3e})")
    return features.new_tensor(result.x), dict(
        coefficients=result.x.tolist(),
        objective=value,
        baseline=baseline,
        gradient_max=norm,
        iterations=int(result.nit),
    )


def robust_person_slopes(base, x, truth, person, *, linear=None, avg=None):
    """Signed slopes for individual BCE changes plus an optional linear term."""

    people, counts = np.unique(person, return_counts=True)
    n = len(people)
    if avg is None:
        avg = x.new_tensor((people[:, None] == person) / counts[:, None])
    y = x.new_tensor(truth)
    before = F.binary_cross_entropy_with_logits(base, y, reduction="none")
    at_zero = avg @ ((base.sigmoid() - y) * x)
    if linear is not None:
        adjustment = avg @ linear
        at_zero = at_zero + adjustment
    sigma = 1 / np.sqrt(n * (n - 1))
    mu = at_zero.mean()
    se = sigma * (at_zero - mu).norm()
    left, right = mu - se, mu + se
    # At zero the risk has a subgradient interval.
    zero = torch.stack((left.clamp_min(0) + right.clamp_max(0), mu))

    def evaluate(beta):
        eta = base[:, None] + x[:, None] * beta
        loss = F.binary_cross_entropy_with_logits(eta, y[:, None].expand_as(eta), reduction="none")
        delta = avg @ (loss - before[:, None])
        deriv = avg @ ((eta.sigmoid() - y[:, None]) * x[:, None])
        if linear is not None:
            delta = delta + adjustment[:, None] * beta
            deriv = deriv + adjustment[:, None]
        mean = delta.mean(0)
        centered = delta - mean
        norm = centered.norm(dim=0)
        denom = norm.clamp_min(torch.finfo(x.dtype).tiny)
        grad = deriv.mean(0) + sigma * (deriv * centered).sum(0) / denom
        grad[1] = deriv[:, 1].mean()
        grad[:2] = torch.where(beta[:2] == 0, zero, grad[:2])
        return grad, mean, sigma * norm, delta

    boundary = -zero.sign()
    for _ in range(40):
        expand = evaluate(boundary)[0] * boundary < 0
        if not expand.any():
            break
        boundary = torch.where(expand, 2 * boundary, boundary)
    else:
        raise ValueError("Failed to bracket signed individual-risk slopes")
    lo, hi = boundary.clamp_max(0), boundary.clamp_min(0)
    for _ in range(55):
        mid = (lo + hi) / 2
        increase = evaluate(mid)[0] < 0
        lo, hi = torch.where(increase, mid, lo), torch.where(increase, hi, mid)
    beta = (lo + hi) / 2
    beta = torch.cat((beta, beta[:1].clamp_min(0)))
    gradient, mean, error, delta = evaluate(beta)
    gradient[2] = torch.where(beta[2] == 0, right, gradient[2])
    if not torch.isfinite(gradient).all() or not torch.isfinite(delta).all():
        raise ValueError("Nonfinite individual-risk fit")
    return dict(
        order=["candidate", "equal_person", "nonnegative"],
        people=people.tolist(),
        counts=counts.tolist(),
        beta=beta.tolist(),
        gradient_zero=[float(left), float(right)],
        person_gradient_zero=at_zero.tolist(),
        gradient=gradient.tolist(),
        mean=mean.tolist(),
        se=error.tolist(),
        person_delta=delta.mT.tolist(),
    )


def report_mass(data, train):
    """Balance classes within each training participant who has both labels."""
    who = data["links"][:, 0]
    mass = np.zeros(len(who))
    for p in np.unique(who[train]):
        strata = [train & (who == p) & (data["y"] == c) for c in (0, 1)]
        if all(mask.any() for mask in strata):
            for mask in strata:
                w = data["weight"][mask]
                mass[mask] = w / w.sum()
    if not mass.any():
        raise ValueError("No training participant has both labels")
    return mass / mass.sum()


def fit_context(data, signals, hidden, teacher=None, *, within_visit=False, visit_difference=False):
    """Estimate logit and report targets on the same training blocks."""
    task, fold = data["links"][:, [2, 9]].T
    routes, scores = {}, {}
    for pair, h in hidden.items():
        tag = "".join(map(str, pair))
        train = (task == 1) & np.isin(fold, pair)
        ix = np.flatnonzero(train)
        cells, block = np.unique(data["r"][data["rid"][ix]][:, [0, 1, 4]], axis=0, return_inverse=True)
        visits, nblocks = np.unique(cells[:, :2], axis=0, return_counts=True)
        if len(visits) != 24 or not np.all(nblocks == 3):
            raise ValueError(f"Incomplete training block support for {tag}")
        member = data["weight"][ix]
        counts = np.bincount(block, weights=member)
        within = member / counts[block]
        block_mass = h.new_tensor((np.arange(len(cells))[:, None] == block) * within)
        w = h.new_tensor(within / 6.0)
        mass = w / w.sum()
        mid = h.new_tensor(report_mass(data, train)[ix])
        meta = {}
        if within_visit or visit_difference or teacher is not None:
            y = h.new_tensor(data["y"][ix])
            rates = (block_mass @ y).reshape(24, 3)
            q = ((rates.sum(1, keepdim=True) - rates) / 2).flatten()[block]
        if not within_visit and not visit_difference:
            z = torch.stack([batch[pair][ix, 0] for batch in signals])
            z = z - (z @ mid)[:, None]
            means = (z @ block_mass.mT).reshape(2, 24, 3)
            other = ((means.sum(2, keepdim=True) - means) / 2).flatten(1)[:, block]
        if visit_difference:
            if not np.all(np.unique(visits[:, 0], return_counts=True)[1] == 2):
                raise ValueError(f"Readout requires both training visits for {tag}")
            other_blocks = ((rates.sum(1, keepdim=True) - rates) / 2).reshape(12, 2, 3)
            d = (other_blocks - other_blocks.flip(1)) / 2
            state = d.flatten()[block]
            whole = d.mean(2).flatten()[block // 3]
            target = torch.stack((state, whole, state), 1).expand(2, -1, -1)
        elif within_visit:
            if counts.min() < 2:
                raise ValueError(f"Cannot exclude a complete report for {tag}")
            block_rate = rates.flatten()[block]
            # Exclude both windows of a report from the denominator.
            reverse = (block_rate - y) / h.new_tensor(counts[block] - 1.0)
            state = y - rates.mean(1)[block // 3]
            target = torch.stack((state, y, block_rate - q + reverse), 1).expand(2, -1, -1)
            meta["visit_zero_error"] = float((block_mass @ state).reshape(24, 3).mean(1).abs().max())
        elif teacher is None:
            target = torch.stack((other, z), 2)
        else:
            t = other - (other @ mass)[:, None]
            q = q - q @ mass
            slope = ((t * q) @ mass) / (t.square() @ mass)
            target = torch.stack((q.expand_as(t), q - slope[:, None] * t), 2)
            meta["teacher_slope"] = slope.tolist()
        target = target - (mass @ target)[:, None, :]
        X = h[:, ix]
        X = X - (mass @ X)[:, None, :]
        scale = (X.square().sum(2) @ mass).sqrt()
        design = X / scale[:, None, None]
        weighted = design.mT * w
        gram = weighted @ design
        gram.diagonal(dim1=1, dim2=2).add_(1.0)
        rhs = weighted @ target
        coef = torch.linalg.solve(gram, rhs)
        weight = coef / scale[:, None, None]
        bias = -((mid @ h[:, ix]).unsqueeze(1) @ weight).squeeze(1)
        if within_visit:
            a, b = weighted @ (block_rate - q), weighted @ reverse
            meta["loo_reverse_ratio"] = (b.norm(dim=1) / a.norm(dim=1)).tolist()
            meta["loo_reverse_cosine"] = torch.nn.functional.cosine_similarity(a, b, dim=1).tolist()
        if teacher is not None:
            meta["rhs_cosine"] = torch.nn.functional.cosine_similarity(
                rhs[:, :, 0], (weighted @ t.unsqueeze(2)).squeeze(2), dim=1
            ).tolist()
            weight = torch.cat((weight, h.new_tensor(teacher[tag]["weight"])), 2)
            bias = torch.cat((bias, h.new_tensor(teacher[tag]["bias"])), 1)
        scores[pair] = (h @ weight + bias[:, None, :]).mean(0)
        if teacher is not None:
            meta["train_direction"] = background_axis(block_mass @ scores[pair][ix], rates.flatten())
        if not torch.isfinite(scores[pair]).all():
            raise ValueError(f"Invalid single-window readout for {tag}")
        routes[tag] = dict(
            weight=weight.tolist(),
            bias=bias.tolist(),
            scale=scale.tolist(),
            **meta,
            block_reports=counts.tolist(),
            train_mse=(mass @ (design @ coef - target).square()).tolist(),
            constant_mse=(mass @ target.square()).tolist(),
            normal_error=(gram @ coef - rhs).abs().amax(1).tolist(),
        )
    return routes, scores


def empirical_risk(b, design, y, avg, *, linear=None):

    before = F.binary_cross_entropy_with_logits(b, y, reduction="none")
    sigma = 1 / np.sqrt(len(avg) * (len(avg) - 1))

    def evaluate(uv):
        point = b.new_tensor(uv)
        eta = b + design @ point
        delta = avg @ (F.binary_cross_entropy_with_logits(eta, y, reduction="none") - before)
        deriv = avg @ ((eta.sigmoid() - y)[:, None] * design)
        if linear is not None:
            delta = delta + linear @ point
            deriv = deriv + linear
        mean = delta.mean()
        centered = delta - mean
        norm = centered.norm()
        grad = deriv.mean(0) + sigma * (centered @ deriv) / norm.clamp_min(torch.finfo(b.dtype).tiny)
        return mean + sigma * norm, grad, delta, mean, sigma * norm

    def objective(uv):
        loss, gradient, *_ = evaluate(uv)
        return float(loss), gradient.cpu().numpy()

    return objective, evaluate


def affine_calibration(ref, at_zero, objective, evaluate):
    """At zero, SE has directional derivative sqrt(h' S h), not a single gradient."""
    from scipy.optimize import minimize

    mu = at_zero.mean(0)
    cov = np.cov(at_zero.T) / len(at_zero)
    inverse = np.linalg.pinv(cov, hermitian=True) @ mu
    gap = mu - cov @ inverse
    in_range = np.linalg.norm(gap) <= 1e-12
    statistic = float(mu @ inverse)
    zero = in_range and statistic <= 1
    cone = np.zeros(2) if ref is None else np.array([ref["a"] * ref["beta"][0], ref["c"] * ref["mean_abs"]])
    uv, nit = np.zeros(2), 0
    if not zero:
        if cone.any() and np.max(np.abs(objective(cone)[1])) <= 1e-8:
            uv = cone
        else:
            direction = -inverse if in_range else -gap
            start = direction / np.linalg.norm(direction)
            for _ in range(60):
                if objective(start)[0] < 0:
                    break
                start *= 0.5
            else:
                raise ValueError("Optimizer failed to find a descent step")
            fit = minimize(
                objective, start, jac=True, method="L-BFGS-B", options=dict(ftol=1e-15, gtol=1e-11)
            )
            uv, nit = fit.x, int(fit.nit)
    loss, grad, delta, mean, se = evaluate(uv)
    gradient = gap if zero else grad.cpu().numpy()
    change = float(loss) - np.asarray(ref["objective"] if ref is not None else [0.0])
    if not np.isfinite(gradient).all() or np.max(np.abs(gradient)) > 1e-7 or not np.all(change <= 1e-10):
        raise ValueError(f"Invalid full-plane fit: {gradient}, {change}")
    info = dict(
        u=float(uv[0]),
        c=float(uv[1]),
        iterations=nit,
        zero=bool(zero),
        zero_mean=mu.tolist(),
        zero_cov=cov.tolist(),
        zero_statistic=statistic,
        range_residual=float(np.linalg.norm(gap)),
        gradient=gradient.tolist(),
    )
    if ref is None:
        return dict(
            **info, objective=float(loss), mean=float(mean), se=float(se), person_delta=delta.tolist()
        )
    return dict(
        routes=ref["routes"],
        people=ref["people"],
        counts=ref["counts"],
        **info,
        beta=[float(uv[0]), float(cone[0]), 0.0],
        shift=[float(uv[1]), float(cone[1]), ref["intercept"]],
        objective_minus_cone=float(change[0]),
        objective_minus_intercept=float(change[1]),
        objective=[float(loss), *ref["objective"]],
        mean=[float(mean), *ref["mean"]],
        se=[float(se), *ref["se"]],
        person_delta=[delta.tolist(), *ref["person_delta"]],
    )


def background_axis(outputs, rates):
    """Rows are uncalibrated heads, columns are actual report rate and teacher output."""
    visits = torch.cat((outputs, rates[:, None]), 1).reshape(-1, 2, 3, 4).mean(2)
    result = {}
    for name, values in (("person", visits.mean(1)), ("visit", visits[:, 1] - visits[:, 0])):
        z = torch.nn.functional.normalize(values - values.mean(0), dim=0)
        result[name] = (z[:, :3].mT @ z[:, [3, 2]]).tolist()
    return result


def training_cells(data, ix, reference, weight, *, block_member=False):
    """Group by participant, visit and stimulus signature."""
    keys = np.column_stack((data["links"][ix, :2], data["signature"][data["rid"][ix]]))
    if block_member:
        keys = np.column_stack((keys, data["r"][data["rid"][ix], 4], data["links"][ix, 6]))
    cells, inv = np.unique(keys, axis=0, return_inverse=True)
    mass = reference.new_tensor((np.arange(len(cells))[:, None] == inv) * weight)
    return mass / mass.sum(1, keepdim=True), inv


def calibrate_voltage(data, ix, eta, z, *, block_member=False, label_only=False, person_only=False):
    """Center the linear term within groups before fitting a common slope."""

    who = data["links"][ix, 0]
    people, counts = np.unique(who, return_counts=True)
    avg = z.new_tensor((people[:, None] == who) / counts[:, None])
    if person_only:
        cells, inv = avg, np.searchsorted(people, who)
    else:
        cells, inv = training_cells(data, ix, z, np.ones(len(ix)), block_member=block_member)
    m = (cells @ z)[inv]
    y = z.new_tensor(data["y"][ix])
    linear = (y - eta.sigmoid())[:, None] * m
    if label_only:
        linear = y[:, None] * m - eta.sigmoid()[:, None] * z
    steps = z.new_tensor([-1.0, 1.0])
    dz = z[:, :, None] * steps
    tail = avg @ (dz.clamp_min(0) - y[:, None, None] * dz + linear[:, :, None] * steps).flatten(1)
    growth = (tail.mean(0) + tail.std(0) / np.sqrt(len(people))).reshape(-1, 2)
    if ((growth.min(1).values <= 0) & (z.abs().amax(0) > 0)).any():
        raise ValueError("Optimizer could not certify a finite signed minimum")
    fits = [
        robust_person_slopes(eta, col, data["y"][ix], who, linear=term)
        for col, term in zip(z.unbind(1), linear.unbind(1), strict=True)
    ]
    slopes = z.new_tensor([f["beta"][0] for f in fits])
    logits = eta[:, None] + z * slopes
    original = F.binary_cross_entropy_with_logits(eta, y, reduction="none")
    loss = F.binary_cross_entropy_with_logits(logits, y[:, None].expand_as(logits), reduction="none")
    actual = avg @ (loss - original[:, None])
    rms = (avg @ z.square()).mean(0).sqrt()
    return dict(
        people=people.tolist(),
        counts=counts.tolist(),
        rms=rms.tolist(),
        standardized=(rms * slopes).tolist(),
        tail_growth=growth.tolist(),
        actual_bce=actual.mean(0).tolist(),
        actual_se=(actual.std(0) / np.sqrt(len(people))).tolist(),
        actual_person_delta=actual.mT.tolist(),
        gradient_zero=[fit["gradient_zero"] for fit in fits],
        **{k: [f[k][0] for f in fits] for k in ("beta", "gradient", "mean", "se", "person_delta")},
    )


def scaled_ridge(x, w, target):
    """Unit ridge on a training-centered design with unit weighted RMS norm."""
    mass = w / w.sum()
    mu = mass @ x
    x = x - mu
    scale = (mass @ x.square().sum(1)).sqrt()
    x = x / scale
    weighted = x.mT * w
    gram = weighted @ x
    gram.diagonal().add_(1.0)
    weight = torch.linalg.solve(gram, weighted @ x.new_tensor(target)) / scale
    return weight, -(mu @ weight), float(scale)


def spatial_direction(cov):
    b = cov[1:] - cov[1:].mean()
    norm2 = b @ b
    k = cov[0] / norm2 if norm2 > 0 else norm2.new_zeros(())
    return b, k, norm2


def content_labels(groningen, data):
    """Read content and orientation once per probe."""
    import pandas as pd

    records = data["r"]
    orientation = np.full(len(records), np.nan)
    content = np.empty(len(records), dtype=int)
    digest = sha256()
    for who, visit in np.unique(records[:, :2], axis=0):
        blob = (groningen.DATA / f"dataset_2019/beh/beh_{who}_s{visit}.csv").read_bytes()
        digest.update(blob)
        ix = np.flatnonzero((records[:, 0] == who) & (records[:, 1] == visit))
        reports = pd.read_csv(BytesIO(blob)).iloc[records[ix, 3]]
        if not reports["probe_on"].eq(1).all():
            raise ValueError("Report index does not point to the probe")
        orientation[ix] = pd.to_numeric(reports["resp_probe_orientation"], errors="coerce").to_numpy(
            dtype=float
        )
        content[ix] = pd.to_numeric(reports["resp_probe_content"]).to_numpy(dtype=int)
    return orientation, content, digest.hexdigest()


def cone_solver(eta, design, y, avg, linear=None):
    """Check all nonnegative directions at the nonsmooth origin before fitting both slopes."""
    from scipy.optimize import minimize, minimize_scalar

    objective, evaluate = empirical_risk(eta, design, y, avg, linear=linear)
    deriv = avg @ ((eta.sigmoid() - y)[:, None] * design)
    if linear is not None:
        deriv = deriv + linear
    g = deriv.cpu().numpy()

    # Positive homogeneity reduces the cone test to directions (t, 1-t).
    def directional(t):
        q = g[:, 0] * t + g[:, 1] * (1 - t)
        return float(q.mean() + q.std(ddof=1) / np.sqrt(len(q)))

    interior = minimize_scalar(directional, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-14))
    t = min((0.0, interior.x, 1.0), key=directional)
    slope = directional(t)
    uv, nit = np.zeros(2), 0
    if slope < -1e-13:
        start = np.array([t, 1 - t])
        for _ in range(60):
            if objective(start)[0] < 0:
                break
            start *= 0.5
        else:
            raise ValueError("Optimizer failed to find a feasible descent step")
        fit = minimize(
            objective,
            start,
            jac=True,
            bounds=[(0, None)] * 2,
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-11),
        )
        uv, nit = fit.x, int(fit.nit)
    loss, grad, delta, mean, se = evaluate(uv)
    residual = (
        float(np.max(np.abs(uv - np.maximum(uv - grad.cpu().numpy(), 0)))) if uv.any() else max(0.0, -slope)
    )
    if not np.isfinite([residual, float(loss)]).all() or residual > 1e-7 or float(loss) > 1e-10:
        raise ValueError(f"Invalid cone optimum: {residual}, {float(loss)}")
    return dict(
        a=float(uv[0]),
        b=float(uv[1]),
        iterations=nit,
        zero_direction=[float(t), float(1 - t)],
        zero_slope=slope,
        projected_gradient=residual,
        objective=float(loss),
        mean=float(mean),
        se=float(se),
        person_delta=delta.tolist(),
    )


def fit_masked_fusion(train, y, test, ref, mass):
    """Mask the loss while keeping batch membership and dropout draws fixed."""
    from torch import nn

    torch.manual_seed(ref["seed"])
    model = nn.Sequential(
        nn.Linear(64, 100),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(100, 20),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(20, 2),
    ).to(train.device)
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    weight = train.new_tensor([len(y) / (2 * n) for n in ref["counts"]])
    scale = train.new_tensor(mass)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, eps=1e-7)
    trace = train.new_zeros(50, dtype=torch.float64)
    for epoch in range(50):
        for rows in torch.randperm(len(y), device=train.device).split(200):
            optimizer.zero_grad(set_to_none=True)
            ce = nn.functional.cross_entropy(model(train[rows]), y[rows], weight=weight, reduction="none")
            loss = (ce * scale[rows]).sum() / len(rows)
            loss.backward()
            optimizer.step()
            trace[epoch] += loss.detach() * len(rows)
    with torch.no_grad():
        out = model.eval()(test).double()
        raw = out[:, 1] - out[:, 0]
    if not torch.isfinite(trace).all() or not torch.isfinite(raw).all():
        raise ValueError("Non-finite masked fit")
    return dict(
        state={k: v.cpu() for k, v in model.state_dict().items()},
        raw=raw.cpu(),
        loss=(trace / len(y)).cpu(),
        weight=weight.tolist(),
        seed=ref["seed"],
    )


def solve_envelope(eta, z, y, averages, linear):
    """Minimize the larger visit risk, checking the SE directional derivatives at zero."""
    from scipy.optimize import minimize, minimize_scalar

    risks = [empirical_risk(eta, z, y, avg, linear=avg @ linear)[0] for avg in averages]
    deriv = (eta.sigmoid() - y)[:, None] * z + linear
    slopes = [(avg @ deriv).cpu().numpy() for avg in averages]

    def directional(t):
        steps = [g @ np.array([t, 1 - t]) for g in slopes]
        return max(float(d.mean() + d.std(ddof=1) / np.sqrt(len(d))) for d in steps)

    inner = minimize_scalar(directional, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-14))
    t = min((0.0, inner.x, 1.0), key=directional)
    slope = directional(t)
    uv, nit = np.zeros(2), 0

    @lru_cache(maxsize=1)
    def values(u, v):
        losses, grad = zip(*(risk([u, v]) for risk in risks))
        return np.asarray(losses), np.asarray(grad)

    if slope < -1e-13:
        start = np.array([t, 1 - t])
        for _ in range(60):
            cap = values(*start)[0].max()
            if cap < 0:
                break
            start *= 0.5
        else:
            raise ValueError("Optimizer could not find a common descent step")
        constraints = dict(
            type="ineq",
            fun=lambda x: x[2] - values(*x[:2])[0],
            jac=lambda x: np.column_stack((-values(*x[:2])[1], np.ones(2))),
        )
        sol = minimize(
            lambda x: x[2],
            np.r_[start, cap],
            jac=lambda x: np.array([0.0, 0.0, 1.0]),
            method="SLSQP",
            bounds=[(0.0, None)] * 2 + [(None, None)],
            constraints=constraints,
            options=dict(ftol=1e-13, maxiter=200),
        )
        uv, nit = sol.x[:2], int(sol.nit)
        if (
            not sol.success
            or not np.isfinite(sol.x).all()
            or values(*uv)[0].max() > min(0.0, sol.x[2]) + 1e-10
        ):
            raise ValueError(f"Minimax fit failed: {sol.message}")
    return dict(
        a=float(uv[0]),
        b=float(uv[1]),
        iterations=nit,
        zero_direction=[float(t), float(1 - t)],
        zero_slope=slope,
        visit_risk=values(*uv)[0].tolist(),
    )


def joint_minimax(eta, z, y, averages):
    """Minimize the larger risk over nonnegative slopes."""
    single = [cone_solver(eta, z, y, avg) for avg in averages]
    for k, fit in enumerate(single):
        uv = [fit["a"], fit["b"]]
        other = empirical_risk(eta, z, y, averages[1 - k])[0](uv)[0]
        if any(uv) and other <= fit["objective"]:
            joint = dict(a=uv[0], b=uv[1], solution=("plain", "soft")[k], objective=fit["objective"])
            break
    else:
        # Test both directional derivatives on the nonnegative simplex.
        try:
            joint = solve_envelope(eta, z, y, averages, torch.zeros_like(z))
            joint["objective"] = max(joint.pop("visit_risk"))
            joint["solution"] = "epigraph" if joint["iterations"] else "origin"
        except ValueError as exc:
            if "Minimax fit failed" not in str(exc):
                raise
            # Solve the dual if the primal line search fails.
            from scipy.optimize import minimize

            obj = [empirical_risk(eta, z, y, avg)[0] for avg in averages]
            lo, hi = 0.0, 1.0
            uv = np.mean([[s["a"], s["b"]] for s in single], axis=0)
            for k in range(50):
                lam = (lo + hi) / 2

                def mixed(x):
                    (r, dr), (s, ds) = [f(x) for f in obj]
                    return lam * r + (1 - lam) * s, lam * dr + (1 - lam) * ds

                fit = minimize(
                    mixed,
                    uv,
                    bounds=[(0, None)] * 2,
                    jac=True,
                    method="L-BFGS-B",
                    options=dict(ftol=1e-15, gtol=1e-11, maxls=50),
                )
                uv = fit.x
                r, s = [f(uv)[0] for f in obj]
                gap = max(r, s) - fit.fun
                residual = np.max(np.abs(uv - np.maximum(uv - fit.jac, 0)))
                if max(r, s) < 0 and gap <= 1e-11 and residual < 1e-7:
                    joint = dict(
                        a=float(uv[0]),
                        b=float(uv[1]),
                        objective=max(r, s),
                        solution="dual",
                        mixture=lam,
                        gap=gap,
                        kkt=float(residual),
                        iterations=k + 1,
                    )
                    break
                if r > s:
                    lo = lam
                else:
                    hi = lam
            else:
                raise ValueError(f"WanderEEG dual did not converge: {gap}, {residual}") from exc
    return joint, *single


def fit_spatial_readouts(data, features):
    """Estimate spectral directions from the training participants in each fold pair."""
    _, content, _ = content_labels(core, data)
    links, rid, rec = data["links"], data["rid"], data["r"]
    who, visit, task, member, fold = links[:, [0, 1, 2, 6, 9]].T
    event = rec[rid, 9 - member]
    routes = {}
    for pair in itertools.combinations(range(5), 2):
        ix = np.flatnonzero((task == 1) & np.isin(fold, pair))
        reports, row, size = np.unique(rid[ix], return_inverse=True, return_counts=True)
        code = content[reports]
        people, owner = np.unique(who[ix], return_inverse=True)
        report = 1.0 / size[row]
        mass = report / np.bincount(owner, weights=report)[owner]
        _, cell = np.unique(
            np.column_stack((who[ix], visit[ix], event[ix], member[ix])), axis=0, return_inverse=True
        )
        total = np.bincount(cell, weights=report)
        y = (code[row] == 3).astype(float)
        target = y - (np.bincount(cell, weights=report * y) / total)[cell]
        weight, bias, _ = scaled_ridge(features[ix], features.new_tensor(mass), target)
        routes[pair] = dict(weight=weight.tolist(), bias=bias.item())
    return routes


def fit_two_sided(eta, x, y, who):
    """Calibrate positive and negative direction scores on complementary held groups."""
    people, counts = np.unique(who, return_counts=True)
    avg = eta.new_tensor((people[:, None] == np.asarray(who)) / counts[:, None])
    design = torch.stack((x.clamp_min(0), x.clamp_max(0)), 1)
    rms = (avg @ design.square()).mean(0).sqrt()
    if not (rms > 0).all():
        raise ValueError("Both directions are required for calibration")
    q = ((2 * y - 1) * eta).sigmoid()
    best = joint_minimax(eta, design / rms, y, (avg, avg * q))[0]
    return eta.new_tensor([best["a"], best["b"]]) / rms


def fit_pair_encoders(x, y, code, fold):
    """Fit two encoders and two report trees per pair of training folds."""
    x = torch.as_tensor(x[:, None, :, ::2].copy(), device=core.DEVICE, dtype=torch.float32)
    labels = torch.as_tensor(y, device=x.device, dtype=torch.long)
    np.testing.assert_array_equal(np.isin(code, [3, 5]), y)
    for index, pair in enumerate(itertools.combinations(range(5), 2)):
        train = np.isin(fold, pair)
        local_x = x[train]
        local_y = labels[train].float()
        classes = [np.flatnonzero(y[train] == k) for k in (0, 1)]
        size = max(map(len, classes))
        rng = np.random.RandomState(core.SEED)
        repeats = [rng.choice(ids, size=size - len(ids), replace=True) for ids in classes]
        train_rows = torch.as_tensor(np.concatenate((np.arange(len(local_y)), *repeats)), device=x.device)
        target = x.new_tensor(code[train] != 1)
        embeddings, trees = [], []
        for batch in range(2):
            seed = core.SEED + index + 10 * batch
            state = {}
            core.fit("spatial_temporal", local_x, labels[train], [], 200, seed, state=state)
            model = core.model_factory("spatial_temporal")
            model.load_state_dict(state)
            trunk = model.eval()[:-1]
            with torch.inference_mode():
                embeddings.append(torch.cat([trunk(v) for v in x.split(120)]).cpu())
            torch.manual_seed(seed)
            tree = core.model_factory("spatial_temporal")
            optimizer = torch.optim.Adam(tree.parameters(), lr=0.0001, eps=1e-7)
            for epoch in range(200):
                order = train_rows[torch.randperm(len(train_rows), device=x.device)]
                tree.train()
                for idx in order.split(120):
                    optimizer.zero_grad(set_to_none=True)
                    a, b = tree(local_x[idx]).unbind(1)
                    active = target[idx]
                    first = F.binary_cross_entropy_with_logits(a, active, reduction="none")
                    second = active * F.binary_cross_entropy_with_logits(b, local_y[idx], reduction="none")
                    (first + second).mean().backward()
                    optimizer.step()
                    with torch.no_grad():
                        tree[3].weight.renorm_(p=2, dim=0, maxnorm=1.0)
            tree.eval()
            with torch.inference_mode():
                trees.append(torch.cat([tree(v) for v in x.split(120)]).cpu())
        yield pair, torch.stack(embeddings), torch.stack(trees)
