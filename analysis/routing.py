"""Post hoc CPU checks of routing and symbolic alternatives on the 16 graph teachers.

Run `python analysis/routing.py`. Both checkpoints used the same inferred source
practice. Their weights are frozen throughout. No external datasets are needed.
"""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from graph import Router, predict
from graph.tasks import D, H, K, W, T, make, possible, require

RESULTS = ROOT / "results"
CELLS = [("hidden", "inferred"), ("guided", "inferred")]


def parity_candidates(packed):
    """Enumerate cue tuples with constant parity on warm-up target inputs alone."""
    tuples = np.array(list(product(range(H), repeat=D - 1)))
    bits = (packed[:, :, None] >> np.arange(H)) & 1
    parity = np.zeros((len(packed), len(tuples)), dtype=bool)
    for d in range(D - 1):
        parity ^= bits[:, d, tuples[:, d]].astype(bool)
    return tuples[(parity == parity[0]).all(axis=0)]


@torch.no_grad()
def replay(seed, saved, scores, offers, test):
    """Cross the same two checkpoints with both evaluation masks."""
    prefixes = [f"{seed}_{v}_{s}_" for v, s in CELLS]
    net = Router(seed, CELLS, np.zeros(D, dtype=int)).eval()
    for name, param in net.named_parameters():
        param.copy_(torch.from_numpy(np.stack([saved[p + "weight_" + name] for p in prefixes])))
    net.restrict(CELLS, offers)
    np.testing.assert_array_equal(net.allowed.numpy(), np.stack([saved[p + "allowed"] for p in prefixes]))
    predictions = []
    for mode in ("hidden", "guided"):
        net.restrict([(mode, "inferred")] * 2, offers)
        predictions.append(predict(net, test[:, :-1], "cpu").argmax(axis=-1))
    # Original hidden predictions use no mask. Original guided predictions use it.
    for i, (variant, _) in enumerate(CELLS):
        native = predictions[i][i]
        np.testing.assert_array_equal(native, saved[prefixes[i] + "test"])
        np.testing.assert_allclose((native == test[:, -1]).mean(), scores[seed, variant], atol=1e-10)
    return (np.stack(predictions) == test[:, -1]).mean(axis=-1)


def complete_latin(tables):
    """Enforce permutations along both axes. The sentinel column stays unknown."""
    grid = tables[:, : K * K].reshape(-1, K, K)
    keep = np.ones(len(grid), dtype=bool)
    total = sum(range(K))
    while True:
        before = np.count_nonzero(grid < 0)
        for axis in (grid, grid.transpose(0, 2, 1)):
            ordered = np.sort(axis, axis=2)
            duplicates = (np.diff(ordered, axis=2) == 0) & (ordered[:, :, :-1] >= 0)
            keep &= ~duplicates.any(axis=(1, 2))
            missing = axis < 0
            forced = missing & (missing.sum(axis=2, keepdims=True) == 1) & keep[:, None, None]
            # Each incomplete row contains a single -1 in the sum.
            axis[:] = np.where(forced, total - 1 - axis.sum(axis=2, keepdims=True), axis)
        if np.count_nonzero(grid < 0) == before:
            return keep


def consensus(data, query, cues, latin=False):
    """Fit local tables to training labels. Abstain (-1) on unresolved predictions."""
    n = len(data)
    tags, y = data[:, 0], data[:, -1]
    features = np.vstack((data[:, :-1], query))
    x = features[:, 1 : D + 1]
    bits = (features[:, D + 2 :] >> cues) & 1
    state = np.full((len(features), W), -1, dtype=np.int8)
    for root in range(W):
        rows = np.flatnonzero(tags == root)
        table = np.full(K, -1, dtype=np.int8)
        table[x[rows, 0]] = y[rows]
        np.testing.assert_array_equal(table[x[rows, 0]], y[rows])
        state[:, root] = table[x[:, 0]]

    for d in range(1, D):
        out = np.full_like(state, -1)
        later = np.r_[np.flatnonzero(tags // W > d), np.arange(n, len(features))]
        branch = bits[:, d - 1]
        nodes = [T] if d == D - 1 else range(d * W, (d + 1) * W)
        for tag in nodes:
            rows = np.flatnonzero(tags == tag)
            pairs, tables = possible(state[rows], branch[rows], x[rows, d], y[rows])
            if latin:
                valid = complete_latin(tables)
                pairs, tables = pairs[valid], tables[valid]
            require(len(pairs) > 0, "No consistent parent pair")
            # Process candidates in chunks. Every candidate must give the same answer.
            answer = None
            for start in range(0, len(pairs), 8):
                parents = pairs[start : start + 8]
                ids = parents.T[branch[later]]
                previous = state[later[:, None], ids]
                cells = np.where(previous < 0, K * K, K * x[later, d, None] + previous)
                values = tables[start + np.arange(len(parents))[None, :], cells]
                if answer is None:
                    answer = values[:, 0].copy()
                answer[(values != answer[:, None]).any(axis=1)] = -1
                if (answer < 0).all():
                    break
            out[later, tag % W] = answer
        state = out
    return state[n:, T % W]


def evaluate(seed, saved, scores):
    teacher, streams, info, panels = make(seed)
    warm = streams[CELLS[0]][:96].reshape(-1, 2 * D + 2)
    test = panels["test"]
    offers = info["curricula"]["hidden"]["offers"]
    require(all(len(row) == 1 for row in offers), "Expected singleton cue masks")
    cues = np.asarray(offers)[:, 0]
    packed = warm[warm[:, 0] == T, D + 2 : -1]
    candidates = parity_candidates(packed)
    np.testing.assert_array_equal(candidates, cues[None, :])
    np.testing.assert_array_equal(cues, teacher.pos[1:])
    accuracy = replay(seed, saved, scores, offers, test)
    controls = {}
    for name in ("warm", "warm + Latin", "inferred", "permuted", "remote"):
        data = warm if name.startswith("warm") else streams["hidden", name].reshape(-1, warm.shape[1])
        pred = consensus(data, test[:, :-1], cues, latin=name == "warm + Latin")
        resolved = pred >= 0
        np.testing.assert_array_equal(pred[resolved], test[resolved, -1])
        controls[name] = int(resolved.sum())
    return accuracy, len(packed), len(test), controls


def main():
    torch.set_num_threads(1)
    with (RESULTS / "graph.csv").open(newline="") as f:
        scores = {(int(r["seed"]), r["variant"]): float(r["accuracy"])
                  for r in csv.DictReader(f) if r["schedule"] == "inferred"}
    seeds = sorted({seed for seed, _ in scores})
    require(seeds == list(range(210001, 210017)), "Expected the 16 main graph seeds")
    with np.load(RESULTS / "graph.npz", allow_pickle=False) as saved:
        rows = [evaluate(seed, saved, scores) for seed in seeds]

    acc, counts, sizes, resolved = zip(*rows)
    # Axes are teacher, test-time mask and checkpoint, respectively.
    values = 100 * np.stack(acc)
    print("Mean target accuracy       No mask     With mask")
    for idx, (variant, _) in enumerate(CELLS):
        unmasked, masked = values[:, :, idx].mean(axis=0)
        print(f"{variant:<24} {unmasked:8.2f}%     {masked:8.2f}%")
    gain = values[:, 1, 1] - values[:, 1, 0]
    print(f"Guided minus hidden with the same test mask  {gain.mean():+.2f} pp")
    print(f"Positive differences  {(gain > 0).sum()}/{len(seeds)}")
    print(f"Unique parity solution on all {len(seeds)} teachers ({min(counts)}–{max(counts)} inputs each)")
    print("\nSymbolic coverage (every resolved case correct)")
    for name in resolved[0]:
        hits = sum(r[name] for r in resolved)
        print(f"{name:<14} {hits:5d}/{sum(sizes)}   {hits / sum(sizes):.2%}")


if __name__ == "__main__":
    main()
