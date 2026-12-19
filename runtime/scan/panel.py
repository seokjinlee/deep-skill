"""Minimal fixed-width stochastic composer, training-induced widths and lexical exceptions."""

import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

VARIANTS = ("shared", "local", "adaptive")
SCHEDULES = ("mixed", "early")
CELLS = [(v, o) for v in VARIANTS for o in SCHEDULES]
KEYS = ["paired", "transfer", "exception", "ordinary", "clean_paired", "all_test", "train"]
METRICS = KEYS + ["short_" + k for k in KEYS] + ["params", "backoff"]
WORDS = ("jump", "look", "run", "walk")
MODS = (
    (),
    ("left",),
    ("right",),
    ("opposite", "left"),
    ("opposite", "right"),
    ("around", "left"),
    ("around", "right"),
)
REP = ("twice", "thrice")
CON = ("and", "after")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


@lru_cache(maxsize=2)
def read(archive):
    sets = []
    hashes = []
    with ZipFile(archive) as z:
        for side, N in [("train", 16990), ("test", 3920)]:
            b = z.read("benchmarks/SCAN/length_split/tasks_" + side + "_length.txt")
            hashes.append(hashlib.sha256(b).hexdigest())
            rows = [
                (tuple(u.split()), tuple(v.split()))
                for line in b.decode().splitlines()
                for u, v in [line[4:].split(" OUT: ")]
                if line.startswith("IN: ")
            ]
            require(len(rows) == len(dict(rows)) == N, "unexpected length split")
            require(
                all((len(y) <= 22) == (side == "train") for x, y in rows),
                "unexpected length boundary",
            )
            sets.append(rows)
    require(not set(dict(sets[0])).intersection(dict(sets[1])), "input overlap")
    return (*sets, hashes)


def parse(x):
    cuts = [i for i, w in enumerate(x) if w in CON]
    require(len(cuts) <= 1, "outside supplied grammar")
    if cuts:
        i = cuts[0]
        return x[i], (x[:i], x[i + 1 :])
    return None, (x,)


def phrase(c):
    return (c[0], c[1:-1], c[-1]) if c[-1] in REP else (c[0], c[1:], None)


def compiler(tr, focal):
    # Only training commands without the focal verb can witness the fixed frame.
    src = {x: (y, j) for j, (x, y) in enumerate(tr) if "turn" not in x and focal not in x}
    witnesses = set()
    widths = {}
    repeats = {None: 1}
    reverse = {None: False}
    for m in MODS:
        vals = []
        for w in WORDS:
            if w == focal:
                continue
            y, j = src[(w,) + m]
            witnesses.add(j)
            vals.append(len(y))
        require(len(set(vals)) == 1, "ambiguous body width")
        widths[m] = vals[0]
    for r in REP:
        w = next(w for w in WORDS if w != focal)
        base, j = src[(w,)]
        y, k = src[(w, r)]
        witnesses.update([j, k])
        count = len(y) // len(base)
        require(y == base * count, "unidentified suffix")
        repeats[r] = count
    a, b = [w for w in WORDS if w != focal][:2]
    for op in CON:
        y, j = src[a, op, b]
        witnesses.add(j)
        left, k = src[a,]
        right, h = src[b,]
        witnesses.update([k, h])
        require(
            left + right != right + left and y in (left + right, right + left),
            "unidentified connector",
        )
        reverse[op] = y == right + left

    def frame(x):
        op, clauses = parse(x)
        if reverse[op]:
            clauses = clauses[::-1]
        body = []
        for c in clauses:
            w, m, r = phrase(c)
            # The frame knows which slots compose each clause, never their contents.
            body.append((w, m, widths[m], repeats[r]))
        return body

    return (
        frame,
        sorted(witnesses),
        dict(
            widths=[widths[m] for m in MODS],
            repetitions=[repeats[r] for r in REP],
            reverse=[reverse[o] for o in CON],
        ),
    )


def world(seed, archive):
    tr, te, hashes = read(str(archive))
    g = np.random.default_rng([seed, 711])
    focal = g.choice(WORDS).item()
    held = [1 + 2 * j + int(g.integers(2)) for j in range(3)]
    seen = [2 + 2 * j - (m - 1) % 2 for j, m in enumerate(held)]
    altered = sorted(map(int, g.choice(seen, size=2, replace=False)))
    # The generator uses the training lexicon to create two distinct exception meanings.
    # No identity of the affected rows or actions is fed to the network.
    bare = {x[0]: y[0] for x, y in tr if len(x) == len(y) == 1}
    repl = g.permutation([w for w in WORDS if w != focal])
    alt = {i: bare[w] for i, w in zip(altered, repl)}
    frame, witnesses, schema = compiler(tr, focal)

    # Exactly one focal occurrence at most. A single token substitution in the
    # returned action sequence then changes every copy of that verb and nothing else.
    def role(x):
        return MODS.index(next(m for w, m, _, _ in frame(x) if w == focal))

    def remap(x, y):
        if focal not in x:
            return y
        r = role(x)
        if r not in alt:
            return y
        require(bare[focal] in y and x.count(focal) == 1, "generator mismatch")
        return tuple(alt[r] if a == bare[focal] else a for a in y)

    src = []
    by = {m: [] for m in [0] + seen}
    for i, (x, y) in enumerate(tr):
        if "turn" in x or x.count(focal) > 1:
            continue
        if focal not in x:
            src.append(i)
        elif role(x) in by:
            by[role(x)].append(i)

    def take(pool, required, n):
        other = sorted(set(pool) - set(required))
        return np.array(
            required + list(g.choice(other, n - len(required), replace=False)), dtype=int
        )

    # Reserve frame witnesses. They are counted as prior observations and excluded
    # from the subsequent neural stream, so execution cannot double count them.
    sources = take(sorted(set(src) - set(witnesses)), [], 3072)
    roles = {
        m: take(pool, [next(i for i in pool if tr[i][0] == (focal,) + MODS[m])], 256)
        for m, pool in by.items()
    }
    require(all(not set(witnesses).intersection(p) for p in roles.values()), "role leak")
    # Eight batches each get 32 unmodified examples and 32 ordinary source examples.
    # All other batches are independently shuffled. Their final quarter is fixed.
    high = np.c_[g.permutation(roles[0]).reshape(8, 32), sources[:256].reshape(8, 32)]
    rest = g.permutation(np.concatenate([sources[256:], *[roles[m] for m in seen]])).reshape(56, 64)
    early = np.concatenate((high, rest))
    mixed = early.copy()
    mixed[:48] = g.permutation(early[:48], axis=0)
    schedules = dict(early=early, mixed=mixed)
    require(len(set(early.flatten())) == 4096, "repeated sample")
    require(
        sorted(map(tuple, early)) == sorted(map(tuple, mixed))
        and np.array_equal(early[48:], mixed[48:]),
        "batch mismatch",
    )
    ids = np.sort(early.flatten())
    train = [(tr[i][0], remap(*tr[i])) for i in ids]
    require(all(focal not in x or role(x) not in held for x, y in train), "unseen context leaked")
    # Long commands in matched pairs. Pair members differ in just the focal direction.
    test = []
    test_ids = []
    group = []
    test_lookup = {x: j for j, (x, y) in enumerate(te)}
    for i, (x, y) in enumerate(te):
        if "turn" in x or x.count(focal) != 1 or role(x) not in held:
            continue
        m = role(x)
        j = x.index(focal) + len(MODS[m])
        q = x[:j] + (("left" if x[j] == "right" else "right"),) + x[j + 1 :]
        h = test_lookup[q]
        qx, qy = te[h]
        require(len(y) == len(qy) and role(qx) == seen[(m - 1) // 2], "unmatched test pair")
        test.extend([(x, y), (qx, remap(qx, qy))])
        test_ids.extend((i, h))
        group.append((m - 1) // 2)
    require(
        Counter(group) == {0: 72, 1: 96, 2: 397} and len(set(test_ids)) == 1130,
        "wrong pair support",
    )
    group = np.array(group)
    changed = [j for j, m in enumerate(seen) if m in altered]
    # Enumerate all observable symbol IDs from the learning inventory.
    vocab = sorted({a for _, y in train for a in y})
    require(len(vocab) == 6, "action vocabulary mismatch")
    offsets = np.cumsum([0] + schema["widths"])
    lookup = np.array(
        [[i * int(offsets[-1]) + j for j in range(int(offsets[-1]))] for i in range(len(WORDS))]
    )

    def position_ids(x):
        positions = []
        for w, m, width, count in frame(x):
            k = MODS.index(m)
            v = lookup[WORDS.index(w), offsets[k] : offsets[k + 1]]
            positions.extend(v.tolist() * count)
        return positions

    def encode(rows, maxsize):
        src_ix = np.full((len(rows), maxsize), -1, np.int64)
        labels = np.full(src_ix.shape, -1, np.int64)
        for i, (x, y) in enumerate(rows):
            positions = position_ids(x)
            src_ix[i, : len(positions)] = positions
            require(
                len(positions) == len(y) <= maxsize, "frame disagreeing with gold output length"
            )
            labels[i, : len(y)] = [vocab.index(t) for t in y]
        return src_ix, labels

    a, b = encode(train, 22)
    c, d = encode(test, 48)
    # A symbolic check. Recover body templates from source witnesses, then use any
    # observed base command directly and fall back to the bare lexeme if absent.
    lex = {x: y for x, y in train}
    lex.update(tr[i] for i in witnesses)
    bases = [w for w in WORDS if w != focal]

    def predict(x):
        answer = ()
        for w, m, width, count in frame(x):
            if (w,) + m in lex:
                z = lex[(w,) + m]
            else:
                z0, z1 = (lex[(t,) + m] for t in bases[:2])
                z = tuple(u if u == v else lex[w,][0] for u, v in zip(z0, z1))
            answer += z * count
        return answer

    ceiling = sum(predict(x) == y for x, y in test) / len(test)
    audit = dict(
        focal=focal,
        held=held,
        seen=seen,
        changed=changed,
        alternative_actions={str(k): v for k, v in alt.items()},
        witness_rows=witnesses,
        frame=schema,
        vocabulary=vocab,
        source_hashes=hashes,
        schedule_sha256={p: digest(s) for p, s in schedules.items()},
        tail_sha256=digest(early[48:]),
        test_pairs=565,
        neural_rows=4096,
        lookup_exact=ceiling,
    )
    return dict(
        a=a,
        b=b,
        c=c,
        d=d,
        group=group,
        changed=changed,
        schedules=schedules,
        ids=ids,
        test_ids=np.array(test_ids),
        audit=audit,
        slot_mod=np.repeat(np.arange(7), schema["widths"]),
    )


class Lexical(nn.Module):
    def __init__(self, variant, seed, slot_mod):
        super().__init__()
        self.variant = variant
        rng = torch.Generator().manual_seed(int(seed))
        self.register_buffer(
            "selector", torch.tensor(np.eye(len(MODS))[slot_mod], dtype=torch.float32)
        )
        slots = 0.10 * torch.randn(len(slot_mod), 7, generator=rng)
        slots[:, -1] += 1.0
        self.slots = nn.Parameter(slots)
        common = 0.10 * torch.randn(4, 1, 6, generator=rng)
        self.lex = nn.Parameter(common.expand(-1, 7, -1).clone() if variant == "local" else common)
        if variant == "adaptive":
            self.delta = nn.Parameter(torch.zeros(4, 7, 6))

    def forward(self):
        # Shared lexical logits plus a zero-initialized local correction. Unseen
        # corrections receive no gradient and therefore remain exactly zero.
        u = self.lex + self.delta if self.variant == "adaptive" else self.lex
        q = self.selector[None, :, :] @ u.softmax(-1).expand(-1, 7, -1)
        s = self.slots.softmax(-1)
        return (s[None, :, :-1] + s[None, :, -1:] * q).flatten(0, 1)


def assess(z, train_pred, test_pred):
    def correct(p, y):
        return (p == y).all(1)

    tr = correct(train_pred, z["b"])
    ok = correct(test_pred, z["d"]).reshape(-1, 2)

    def rates(g):
        m = ok[z["group"] == g]
        return m[:, 0].mean(), m[:, 1].mean(), m.all(1).mean()

    per = np.array([rates(g) for g in range(3)])
    transfer, exception, paired = per[z["changed"]].mean(0)
    other = next(i for i in range(3) if i not in z["changed"])
    return {
        k: float(v)
        for k, v in dict(
            paired=paired,
            transfer=transfer,
            exception=exception,
            ordinary=per[other, 1],
            clean_paired=per[other, 2],
            all_test=ok.mean(),
            train=tr.mean(),
        ).items()
    }


def decode(p, positions):
    # Derive predicted positions and padding from the input alone.
    return np.where(positions < 0, -1, p[positions])


@torch.no_grad()
def invariant_probe(model, z):
    # All seen probabilities are kept fixed. Two alternative focal defaults are
    # initialized from random-world training evidence and require no test labels.
    import copy

    h = WORDS.index(z["audit"]["focal"])
    seen = [0] + z["audit"]["seen"]
    missing = z["audit"]["held"]
    baseline = model().detach().cpu().numpy()
    slots = z["a"][z["a"] >= 0]
    result = {}
    for name, source in [("bare", 0), ("exception", z["audit"]["seen"][z["changed"][0]])]:
        alt = copy.deepcopy(model)
        # Shift common logits by a seen residual and compensate on seen cells.
        shift = alt.delta[h, source].clone()
        alt.lex[h, 0].add_(shift)
        alt.delta[h, seen] = alt.delta[h, seen] - shift
        require(
            torch.equal(alt.delta[h, missing], model.delta[h, missing]), "held residual mismatch"
        )
        p = alt().detach().cpu().numpy()
        err = float(np.max(np.abs(p[slots] - baseline[slots])))
        require(err < 3e-6, "non-invariant observed slots")
        pred = p.argmax(1)
        m = assess(z, decode(pred, z["a"]), decode(pred, z["c"]))
        result[name] = dict(
            max_train_probability_error=err,
            transfer=m["transfer"],
            exception=m["exception"],
            paired=m["paired"],
        )
    return result


@torch.no_grad()
def local_default(model, z):
    # Identify all unavailable lexical rows from the training inputs alone.
    # Fill them from the corresponding head's observed bare row.
    import copy

    alt = copy.deepcopy(model)
    available = np.zeros((len(WORDS), len(MODS)), bool)
    slots = z["a"][z["a"] >= 0]
    h, slot = np.divmod(slots, len(z["slot_mod"]))
    available[h, z["slot_mod"][slot]] = True
    require(
        available[:, 0].all() and int((~available).sum()) == 3, "unexpected context availability"
    )
    for i, j in zip(*np.where(~available)):
        alt.lex[int(i), int(j)].copy_(model.lex[int(i), 0])
    before = model().detach().cpu().numpy()
    after = alt().detach().cpu().numpy()
    require(np.array_equal(before[slots], after[slots]), "backoff changed observed distributions")
    pred = after.argmax(1)
    return assess(z, decode(pred, z["a"]), decode(pred, z["c"]))["paired"]


def run(seed, device, directory, archive, smoke=False):
    out = Path(directory)
    z = world(seed, archive)
    n = 4 if smoke else 64
    short = 2 if smoke else 16
    rows = []
    states = {}
    result = {k: z[k] for k in ("ids", "test_ids", "group")}
    # Compress full output-token NLLs into exact (slot,action) histograms by batch.
    # No teacher alignment is carried into the prediction function.
    ix = z["a"].clip(0) * 6 + z["b"].clip(0)
    size = len(z["slot_mod"]) * 4 * 6
    first = None
    probes = {}
    for policy in SCHEDULES:
        ids = z["schedules"][policy]
        result["ids_" + policy] = ids
        indexes = np.searchsorted(z["ids"], ids)
        weights = (z["b"] >= 0).astype(np.float64)
        weights /= weights.sum(1, keepdims=True) * 64
        hist = np.stack(
            [
                np.bincount(ix[ii].ravel(), weights=weights[ii].ravel(), minlength=size)
                for ii in indexes
            ]
        )
        require(np.allclose(hist.sum(1), 1.0), "normalization error")
        counts = torch.tensor(hist, dtype=torch.float32, device=device)
        for variant in VARIANTS:
            model = Lexical(variant, seed, z["slot_mod"]).to(device)
            init = model().detach().cpu().numpy()
            if first is None:
                first = init
            require(np.array_equal(init, first), "unmatched initialization")
            opt = torch.optim.Adam(model.parameters(), lr=0.16, foreach=False)
            key = variant + "_" + policy
            metrics = {}
            losses = []
            start = {k: v.clone().detach() for k, v in model.state_dict().items()}
            for step in range(1, n + 1):
                loss = -(model().clamp_min(1e-30).log().flatten() * counts[step - 1]).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
                if step in (short, n):
                    with torch.no_grad():
                        p = model().argmax(1).cpu().numpy()
                        tx = decode(p, z["a"])
                        vx = decode(p, z["c"])
                        met = assess(z, tx, vx)
                        prefix = "short_" if step == short else ""
                        metrics.update({prefix + k: v for k, v in met.items()})
                        result[key + "_" + prefix + "decision"] = p
                        states[key + "_" + prefix + "state"] = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
            if variant == "adaptive":
                probes[policy] = invariant_probe(model, z)
            h = WORDS.index(z["audit"]["focal"])
            missing = z["audit"]["held"]
            for field in (
                ["lex"] if variant == "local" else ["delta"] if variant == "adaptive" else []
            ):
                require(
                    torch.equal(getattr(model, field)[h, missing], start[field][h, missing]),
                    "unobserved parameters changed",
                )
            ls = torch.stack(losses).cpu().numpy()
            require(np.isfinite(ls).all(), "non-finite objective")
            result[key + "_loss"] = ls
            metrics["params"] = sum(p.numel() for p in model.parameters())
            metrics["backoff"] = (
                local_default(model, z) if variant == "local" else metrics["paired"]
            )
            require(set(metrics) == set(METRICS), "metrics missing")
            rows.append(dict(variant=variant, schedule=policy, **metrics))
    # The short smoke is only an execution test. First and last prefix schedules
    # are unequal in smoke and the planned primary comparison requires all 64 steps.
    torch.save(states, out / "scan_models.pt")
    np.savez_compressed(out / "scan_rows.npz", **result)
    return dict(rows=rows, diagnostics=z["audit"] | dict(steps=n, short_step=short, probe=probes))
