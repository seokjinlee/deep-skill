"""Training-only exact search followed by a separate diagnostic evaluation.

Requires Python 3 and NumPy. No model or evaluation code is imported.
Run from any directory with python control.py. Output is JSON on stdout.
"""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from pathlib import Path
import hashlib
import io
import json
import math
import zipfile

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / "runtime" / "data.zip"
PAIRS = tuple(combinations_with_replacement(range(10), 2))
ROUTES = ("fold", "q0", "q25", "q50", "q75", "q100")
SEED = 41017


def load(key):
    with zipfile.ZipFile(ARCHIVE) as archive:
        blob = archive.read(key + ".npz")
    with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}, hashlib.sha256(blob).hexdigest()


def pair(i, j):
    return (i, j) if i <= j else (j, i)


def training():
    raw, digest = load("flat")
    rng = np.random.default_rng([SEED, 19883])
    digits, ops = rng.permutation(10).tolist(), rng.permutation(4).tolist()
    examples = []
    for rows in raw.values():
        for _, y, op, *xs in rows.tolist():
            examples.append((ops[op], tuple(digits[x] for x in xs), digits[y]))
    return examples, digits, ops, digest


def orders_from_binary(examples):
    # Infer a shared order by seeking a selective operator with a unique sort.
    # The winning operand sits above the losing operand in the implied order.
    for k in range(4):
        lower = {j: set() for j in range(10)}
        for op, x, y in examples:
            if op != k or len(x) != 2:
                continue
            if y not in x:
                break
            a, b = x
            if a != b:
                lower[y].add(a if b == y else b)
        else:
            ranks = {}
            while lower:
                eligible = [v for v in lower if not lower[v]]
                if len(eligible) != 1:
                    break
                v = eligible[0]
                ranks[v] = len(ranks)
                del lower[v]
                for children in lower.values():
                    children.discard(v)
            if len(ranks) == 10:
                yield k, ranks


def arguments(x, route, ranks):
    if len(x) == 2 or route == 0:
        return x
    ordered = sorted(x, key=ranks.__getitem__)
    p = (route - 1) * (len(x) - 1)
    return (ordered[p // 4], ordered[(p + 3) // 4])


def solve(table, equations):
    """Yield disjoint partial tables, each covering all fills of its free cells."""
    table = table.copy()
    while True:
        initial = len(table)
        blocked = Counter()
        for x, y in equations:
            v = x[0]
            for j, digit in enumerate(x[1:], 1):
                key = pair(v, digit)
                if key not in table:
                    if j == len(x) - 1:
                        table[key] = y  # The final lookup has a forced output.
                    else:
                        blocked[key] += 1
                        break
                v = table[key]
            else:
                if v != y:
                    return
        if len(table) == initial:
            break
    if not blocked:
        # Every example reached its label using assigned entries alone.
        yield table
        return
    key = min(blocked, key=lambda p: (-blocked[p], p))
    for digit in range(10):
        yield from solve({**table, key: digit}, equations)


def completions(partial):
    free = [p for p in PAIRS if p not in partial]
    for values in product(range(10), repeat=len(free)):
        t = {**partial, **dict(zip(free, values))}
        yield tuple(t[p] for p in PAIRS)


def expand(values):
    t = np.empty((10, 10), dtype=np.uint8)
    for (a, b), out in zip(PAIRS, values):
        t[a, b] = t[b, a] = out
    return t


def prove_route_equivalence(routes, table, ranks):
    # Binary outputs already separate distinct tables. If one table has more
    # than one route, certify equal outputs at *every* width by induction.
    if len(routes) == 1:
        return
    if routes not in ([0, 1], [0, 5]):
        raise ValueError("Need a further equivalence proof for this route set")
    for (a, b), out in zip(PAIRS, table):
        ordered = sorted((a, b), key=ranks.__getitem__)
        if out != ordered[0 if routes[1] == 1 else 1]:
            raise ValueError("Fold is not the corresponding rank endpoint")


def fit(examples):
    # This archive has exactly one qualifying source. Fail on an ambiguous
    # source rather than implicitly selecting a direction of the digit order.
    [(source, ranks)] = orders_from_binary(examples)
    models, audit = {}, {}
    for k in range(4):
        rows = sorted((x, y) for op, x, y in examples if op == k)
        binary = {}
        for x, y in rows:
            if len(x) == 2:
                key = pair(*x)
                out = binary.setdefault(key, y)
                assert out == y
        solutions, buckets = [], defaultdict(list)
        partials = []
        for route, name in enumerate(ROUTES):
            equations = [(arguments(x, route, ranks), y) for x, y in rows if len(x) > 2]
            for partial in solve(binary, equations):
                free = [p for p in PAIRS if p not in partial]
                partials.append(dict(route=name, free_encoded=free, count=10 ** len(free)))
                for t in completions(partial):
                    solutions.append((route, t))
                    buckets[t].append(route)
        for t, routes in buckets.items():
            prove_route_equivalence(routes, t, ranks)
        # Fixed tie break independent of evaluation. The first route is fold.
        selected = min(solutions)
        models[k] = [selected] + sorted((min(routes), t) for t, routes in buckets.items()
                                        if t != selected[1])
        audit[k] = dict(rows=len(rows), binary_cells=len(binary), consistent=partials,
                        parameterizations=len(solutions), functions=len(buckets),
                        selected_route=ROUTES[selected[0]],
                        encoded_upper_triangle="".join(map(str, selected[1])))
    return source, ranks, models, audit


def verify_training(examples, models, ranks):
    for k, (route, t) in ((k, m[0]) for k, m in models.items()):
        a = dict(zip(PAIRS, t))
        for op, x, y in examples:
            if op == k:
                args = arguments(x, route, ranks)
                v = args[0]
                for u in args[1:]:
                    v = a[pair(v, u)]
                assert v == y


# Evaluation starts here. Label meanings and inverse encodings are used only
# after selecting the training-consistent model, with no validation feedback.
NAMES = ("MAX", "MIN", "MED", "SM")


def decode(models, ranks, digits, ops):
    inverse = np.argsort(digits)
    rank = np.array([ranks[d] for d in digits])
    decoded = []
    for op in ops:
        decoded.append([(r, inverse[expand(t)[np.ix_(digits, digits)]].astype(np.uint8))
                        for r, t in models[op]])
    return decoded, rank


def predict(route, table, x, rank):
    n = x.shape[1]
    if n == 2 or route == 0:
        z = x[:, 0]
        for j in range(1, n):
            z = table[z, x[:, j]]
        return z
    ordered = np.take_along_axis(x, rank[x].argsort(axis=1), axis=1)
    p = (route - 1) * (n - 1)
    return table[ordered[:, p // 4], ordered[:, (p + 3) // 4]]


def exhaustive(models, rank, n):
    correct = np.zeros(4, dtype=np.int64)
    for begin in range(0, 10 ** n, 25000):
        ids = np.arange(begin, min(begin + 25000, 10 ** n), dtype=np.int64)
        x = ((ids[:, None] // 10 ** np.arange(n)) % 10).astype(np.uint8)
        answers = (x.max(1), x.min(1), np.floor(np.median(x, axis=1)), x.sum(1) % 10)
        for k, y in enumerate(answers):
            correct[k] += np.count_nonzero(predict(*models[k][0], x, rank) == y)
    return dict(total=4 * 10 ** n, correct=int(correct.sum()),
                by_operator=dict(zip(NAMES, correct.tolist())))


def all_width_certificate(models, rank):
    # This verifies sufficient conditions on the selected model for induction.
    a, b = np.indices((10, 10))
    binary = [np.maximum(a, b), np.minimum(a, b), (a + b) // 2, (a + b) % 10]
    assert all(np.array_equal(m[0][1], truth) for m, truth in zip(models, binary))
    assert [m[0][0] for m in models] == [0, 0, 3, 0]
    assert np.array_equal(rank, np.arange(10)) or np.array_equal(rank, np.arange(9, -1, -1))
    return True


def reference(models, rank):
    panel, digest = load("panel")
    roots, y = panel["roots"], panel["labels"]
    mask = panel["edit_depth"] > 4
    strict = mask & (panel["same_substitution"] == 1) & (panel["foil_parent_changed"] == 1)
    blocks = []
    for tag in sorted(k for k in panel if k.startswith("b")):
        for op in range(4):
            rows = panel[tag]
            subset = rows[rows[:, 1] == op]
            if len(subset):
                blocks.append((op, subset[:, 0], subset[:, 2:]))
    state = np.empty(int(panel["total"]), dtype=np.uint8)
    state[:10] = np.arange(10)
    for k, nodes, children in blocks:
        state[nodes] = predict(*models[k][0], state[children], rank)
    selected = state[roots]
    # Count invariance under *all* consistent functions, without selecting or
    # scoring alternatives against reference labels. Batch to bound memory.
    stable = np.ones_like(selected, dtype=bool)
    by_route = defaultdict(list)
    for combination in product(*models):
        routes, tables = zip(*combination)
        by_route[routes].append(tables)
    evaluated = 0
    for routes, candidates in by_route.items():
        for begin in range(0, len(candidates), 32):
            tables = np.stack(candidates[begin:begin + 32])
            batch = np.arange(len(tables))
            evaluated += len(batch)
            states = np.empty((len(state), len(batch)), dtype=np.uint8)
            states[:10] = np.arange(10)[:, None]
            for k, nodes, children in blocks:
                x = states[children].transpose(0, 2, 1)
                r = routes[k]
                width = x.shape[2]
                if r == 0 or width == 2:
                    out = x[:, :, 0]
                    for j in range(1, width):
                        out = tables[batch, k, out, x[:, :, j]]
                else:
                    ordered = np.take_along_axis(x, rank[x].argsort(axis=2), axis=2)
                    p = (r - 1) * (width - 1)
                    i, j = ordered[:, :, p // 4], ordered[:, :, (p + 3) // 4]
                    out = tables[batch, k, i, j]
                states[nodes] = out
            stable &= (states[roots] == selected[:, :, None]).all(2)
    assert evaluated == math.prod(len(m) for m in models)

    def counts(hits, invariant):
        return dict(total=int(hits.size), correct=int(hits.sum()),
                    invariant_across_all_functions=int(invariant.sum()))
    return dict(panel_sha256=digest, original=counts(selected[:, 0] == y[:, 0], stable[:, 0]),
                triples663=counts((selected[mask] == y[mask]).all(1), stable[mask].all(1)),
                strict245=counts((selected[strict] == y[strict]).all(1), stable[strict].all(1)))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain checks")
    examples, digits, ops, digest = training()
    source, ranks, models, audit = fit(examples)
    verify_training(examples, models, ranks)
    assert fit(examples[::-1]) == (source, ranks, models, audit)
    decoded, rank = decode(models, ranks, digits, ops)
    inverse = np.argsort(digits).tolist()
    for k in range(4):
        for item in audit[k]["consistent"]:
            item["free_decoded"] = sorted(sorted((inverse[i], inverse[j])) for i, j in item["free_encoded"])
    grids = {n: exhaustive(decoded, rank, n) for n in range(2, 7)}
    report = dict(flat_sha256=digest, seed=SEED, digit_permutation=digits, op_permutation=ops,
                  inferred_rank=rank.tolist(), inferred_from=NAMES[ops.index(source)],
                  rows_fitted=len(examples), reversed_training_agrees=True,
                  operators={name: audit[ops[k]] for k, name in enumerate(NAMES)},
                  parameterizations=math.prod(m["parameterizations"] for m in audit.values()),
                  functions=math.prod(len(m) for m in models.values()),
                  exhaustive=grids, correct_2_to_5=sum(grids[n]["correct"] for n in range(2, 6)),
                  total_2_to_5=sum(grids[n]["total"] for n in range(2, 6)),
                  all_width_conditions=all_width_certificate(decoded, rank),
                  reference=reference(decoded, rank))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
