"""Post-hoc ListOps operator replacement using paired mixed fits at update 293.

For every subset of four operator types, take their learned evaluation rules
from the supplied-rank fit. Use the inferred-rank fit for the rest. Recompute
all descendants and propagate each hybrid's own predictions. Both fits now
have the correct ranks. No training or oracle rule substitution occurs.
Require exact agreement with archived decisions at both endpoints.

Each output row is one paired seed for one architecture. maskK is fresh
triple accuracy (fraction) with supplied-rank modules indicated by K, using
bit values MAX=1, MIN=2, MED=4 and SUM=8. The four named columns are exact
Shapley values in accuracy fractions. They sum to mask15 minus mask0, averaging
marginal contributions across all operator replacement orders. These are
attributions of differences in trained functions on this test, with no
inference about which optimization step or training example caused them.
"""
from pathlib import Path
import argparse
import csv
import math
import sys

import numpy as np
import torch

OPS = ("MAX", "MIN", "MED", "SUM")


@torch.no_grad()
def compute(weights, seed):
    from lists import evaluate, nets

    g = np.random.default_rng([seed, 19883])
    perm, ops = g.permutation(10), g.permutation(4)
    fresh = evaluate.generate(seed, 128)
    blocks, roots, n, y = evaluate.pack(fresh, ops)
    inverse_ops = torch.tensor(np.argsort(ops))
    ranks = torch.tensor(np.argsort(perm))
    out = []
    for family in ("legacy", "compact"):
        models, pred = [], []
        for suffix in ("_infer", "_known"):
            name = family + suffix
            model = nets.make(name, seed).eval()
            prefix = f"{seed}_{name}_mixed_"
            model.load_state_dict({
                k: torch.from_numpy(weights[prefix + "p_" + k]) for k in model.state_dict()
            })
            assert np.array_equal(weights[prefix + "ranks"], ranks.numpy())
            pred.append(weights[prefix + "deep"])
            models.append(model)

        # Columns index all 16 subsets of operator types at once.
        s = torch.empty((n, 16), dtype=torch.long)
        s[:10] = torch.tensor(perm)[:, None]
        switches = torch.arange(16)
        for jj, operator, children in blocks:
            use = (switches[None, :] >> inverse_ops[operator, None]) & 1
            # Score distinct local inputs once, using each hybrid's current children.
            x = torch.cat(
                [use[:, :, None], operator[:, None, None].expand(-1, 16, -1),
                 s[children].transpose(1, 2)], dim=2
            )
            base, lookup = np.unique(
                x.numpy().reshape(-1, x.shape[2]), axis=0, return_inverse=True
            )
            result = np.empty(len(base), dtype=np.int64)
            for k, model in enumerate(models):
                mask = base[:, 0] == k
                b = torch.from_numpy(base[mask])
                if len(b):
                    result[mask] = model(b[:, 1], b[:, 2:], ranks).argmax(1).numpy()
            s[jj] = torch.from_numpy(result[lookup].reshape(-1, 16))
        p = np.argsort(perm)[s[roots].numpy()]
        assert np.array_equal(p[:, :, 0], pred[0])
        assert np.array_equal(p[:, :, 15], pred[1])
        z = (p == y[:, :, None]).all(1).mean(0)
        r = dict(seed=seed, family=family)
        r.update({f"mask{k}": v for k, v in enumerate(z)})
        for k, op in enumerate(OPS):
            j = 1 << k
            r[op] = sum((z[i + j] - z[i]) / (4 * math.comb(3, i.bit_count()))
                        for i in range(16) if not i & j)
        assert np.isclose(sum(r[k] for k in OPS), z[15] - z[0])
        out.append(r)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=root / "runs")
    opt = parser.parse_args()
    sys.path.insert(0, str(root / "runtime"))
    torch.set_num_threads(1)
    opt.out.mkdir(parents=True, exist_ok=True)
    result = []
    with np.load(opt.results / "lists.npz", allow_pickle=False) as weights:
        for seed in range(110001, 110033):
            result.extend(compute(weights, seed))
    with (opt.out / "operator_swaps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print("All 128 endpoint predictions matched.")
    for model in ("legacy", "compact"):
        print(model, "metric, mean and median in points, positive and negative signs")
        for key in list(result[0])[2:]:
            x = np.array([r[key] for r in result if r["family"] == model]) * 100
            print(key, x.mean().round(3), np.median(x).round(3), sum(x > 0), sum(x < 0))


if __name__ == "__main__":
    main()
