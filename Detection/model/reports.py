from collections import defaultdict


from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results" / "groningen"


def blocks():
    """Index windows by report. Single-window reports have unit weight."""
    members, rec, progress, sig, *_, links = report_index()
    n = len(links)
    rid = np.empty(n, dtype=int)
    rid[members.ravel()] = np.repeat(np.arange(len(rec)), 2)
    assert (
        np.array_equal(np.unique(members), np.arange(n)) and (links[:, 8] == links[members[rid, 0], 8]).all()
    )
    weights = 1 / np.bincount(rid)[rid]
    _, block = np.unique(rec[:, [0, 1, 2, 4]], axis=0, return_inverse=True)
    slots = np.empty(len(rec), int)
    phase = np.empty(len(rec))
    order = np.arange(n)
    shuffled = np.arange(n)
    rng = np.random.default_rng(36)
    timeline = np.load(RESULTS / "study_a_training_timeline.npz")["trials"]
    clocks = defaultdict(list)
    for row in timeline[timeline[:, 7] == 1]:
        clocks[tuple(row[:4])].append(row[5])
    groups = defaultdict(list)
    for key in clocks:
        groups[key[:3]].append(key)
    for keys in groups.values():
        for pos, key in enumerate(sorted(keys, key=lambda k: min(clocks[k]))):
            ix = np.flatnonzero((rec[:, [0, 1, 2, 4]] == key).all(1))
            slots[ix] = pos
            phase[ix] = np.searchsorted(np.sort(clocks[key]), rec[ix, 5]) / max(1, len(clocks[key]) - 1)
            for s in np.unique(sig[ix]):
                rows = ix[sig[ix] == s]
                rows = rows[np.argsort(rec[rows, 5])]
                src = members[rows]
                order[src] = members[np.roll(rows, 1)]
                shuffled[src] = members[rng.permutation(rows)]
    context = np.column_stack([progress, phase, np.eye(sig.max() + 1)[sig]])[rid]
    routes = []
    for j in np.unique(block):
        v = np.flatnonzero(block == j)
        key = rec[v[0], :3]
        a = np.flatnonzero((rec[:, :3] == key).all(1) & (block != j))
        fit = np.unique(members[a])
        held = np.unique(members[v])
        gap = int(np.abs(links[fit, 7, None] - links[held, 7]).min())
        if gap <= 3381 + 720 or not np.isin(np.r_[order[fit], shuffled[fit]], fit).all():
            raise ValueError("Overlapping block support or mismatched negative control")
        routes.append(
            dict(
                person=int(key[0]),
                visit=int(key[1]),
                task=int(key[2]),
                position=int(slots[v[0]]),
                block=int(rec[v[0], 4]),
                group=int(rec[v[0], 6]),
                test=v,
                train=a,
                gap=gap,
            )
        )
    assert len(routes) == 360 and len(np.unique(np.concatenate([x["test"] for x in routes]))) == 2685
    return dict(
        m=members,
        r=rec,
        links=links,
        signature=sig,
        rid=rid,
        y=links[:, 8].astype(int),
        weight=weights,
        context=context,
        shift=order,
        perm=shuffled,
        routes=routes,
    )


def report_index():
    link_file = RESULTS / "study_a_probe_links.npz"
    time_file = RESULTS / "study_a_training_timeline.npz"
    with np.load(link_file) as archive:
        links = archive["trials"]
    with np.load(time_file) as archive:
        timeline = archive["trials"]
    probes = {tuple(row[[0, 1, 2, 4]]): row for row in timeline[timeline[:, 7] == 1]}
    events = {tuple(row[[0, 1, 2, 5]]): row for row in timeline[timeline[:, 8] == 1]}
    report_rows = defaultdict(list)
    for index, row in enumerate(links):
        report_rows[tuple(row[[0, 1, 2, 5]])].append(index)
    members, records = [], []
    block_support = defaultdict(dict)
    for key, p in probes.items():
        block_support[key[:3]].setdefault(int(p[3]), []).append(int(p[5]))
    for key, ix in sorted(report_rows.items()):
        ix = sorted(ix, key=lambda i: links[i, 7])
        if len(ix) not in (1, 2):
            raise ValueError(f"Expected one or two EEG windows per report, found {len(ix)}")
        endpoints = (ix[0], ix[-1])
        records.append(
            (
                *key,
                int(probes[key][3]),
                int(probes[key][5]),
                int(links[ix[0], 9]),
                int(len(ix) == 2),
                *(int(events[(*key[:3], int(links[i, 7]))][6]) for i in endpoints),
            )
        )
        members.append(endpoints)
    records = np.asarray(records)
    people, visit, task, beh_row, block, sample, fold, _, _, _ = records.T
    sig = np.unique(records[:, 7:], axis=0, return_inverse=True)[1]
    members = np.asarray(members)
    progress = np.empty(len(records))
    for key, by_block in block_support.items():
        ordered = sorted(by_block, key=lambda b: min(by_block[b]))
        if len(ordered) != 3:
            raise ValueError(f"Expected three blocks per task and visit, found {len(ordered)}")
        take = np.flatnonzero(np.all(records[:, :3] == key, axis=1))
        schedule = np.sort(np.concatenate([by_block[b] for b in ordered]))
        progress[take] = np.searchsorted(schedule, sample[take]) / max(1, len(schedule) - 1)
    return members, records, progress, sig, links
