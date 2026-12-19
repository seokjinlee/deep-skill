"""DeepSkill | editable models and curricula from the Skill Depth Project.

Run "python deepskill.py" for a complete, offline graph fit. Import this file
with just NumPy and PyTorch. There are three separately trained task families.

1. DeepSkill                            infer_graph -> graph_curriculum -> fit_graph
2. DeepSkillC, DeepSkillP, DeepSkillF    infer_ranks + list_curriculum -> fit_lists
3. DeepSkillL                           scan_schedule -> fit_scan
4. Graph teacher, single-condition experiments and command line

Only the ListOps and SCAN study commands need the repository data adapters.
The original paper names and experiment IDs are mapped in algorithm/README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

# 1. DeepSkill (Skill Router) and the curriculum computed from warm-up observations.


@dataclass(frozen=True)
class GraphSpec:
    """A task is a slot in a stage. Task IDs are stage * width + slot."""

    stages: int = 8
    width: int = 12
    states: int = 6
    bits: int = 4

    def __post_init__(self):
        if min(self.stages, self.width, self.states) < 2 or not 1 <= self.bits <= 62:
            raise ValueError("Use at least two stages, slots and states, and 1–62 bits.")

    @property
    def target(self):
        return self.stages * self.width - 1

    def unpack(self, rows):
        """Labelled rows: task, one symbol per stage, one bit mask per stage, label."""
        rows = np.asarray(rows)
        d = self.stages
        if (
            rows.ndim != 2
            or rows.shape[1] != 2 * d + 2
            or len(rows) == 0
            or not np.issubdtype(rows.dtype, np.integer)
        ):
            raise ValueError(f"Expected integer rows with {2 * d + 2} columns.")
        rows = rows.astype(np.int64, copy=False)
        tags, x, bits, y = rows[:, 0], rows[:, 1 : d + 1], rows[:, d + 1 : -1], rows[:, -1]
        if (
            rows.min() < 0
            or tags.max() > self.target
            or bits.max() >= 2**self.bits
            or max(x.max(), y.max()) >= self.states
        ):
            raise ValueError("Task, symbol, packed bits or label outside GraphSpec.")
        return tags, x, bits, y


class DeepSkill(nn.Module):
    """Maintain a categorical state per task (six outcomes in the study).

    A shared cue at each stage mixes two learned parent distributions. The
    current symbol indexes a learned stochastic transition for the selected
    incoming state. The same state supplies a supervised answer and can be
    reused by children, with no intermediate labels needed on that example.
    """

    def __init__(self, seed=210001, spec=GraphSpec()):
        super().__init__()
        self.spec = spec
        d, w, k, h = spec.stages, spec.width, spec.states, spec.bits
        rng = torch.Generator().manual_seed(seed * 113 + 7)
        # Keep the draw order and parameter layout of one published condition.
        self.routes = nn.Parameter(0.1 * torch.randn(d - 1, 2, w, w, generator=rng))
        self.root = nn.Parameter(0.15 * torch.randn(k, w, k, generator=rng) + 0.7 * torch.eye(k)[0])
        self.laws = nn.Parameter(
            0.15 * torch.randn(d - 1, k, w, k, k, generator=rng) + 0.7 * torch.eye(k)
        )
        self.choice = nn.Parameter(torch.zeros(d - 1, h))
        self.register_buffer("allowed", torch.ones(d - 1, h, dtype=torch.bool))
        self.register_buffer("shifts", torch.arange(h), persistent=False)

    def restrict(self, offers):
        """Apply a Boolean mask without replacing parameters or optimiser state."""
        if len(offers) != self.spec.stages - 1:
            raise ValueError("Supply one collection of allowed bits per non-root stage.")
        mask = torch.zeros_like(self.allowed)
        for i, positions in enumerate(offers):
            if not len(positions) or any(p not in range(self.spec.bits) for p in positions):
                raise ValueError("Each stage needs at least one valid cue.")
            mask[i, list(positions)] = True
        self.allowed.copy_(mask)

    def forward(self, features: Tensor, *, return_states=False):
        """Read [batch, 1+2*stages] integer features, excluding the answer."""
        d, w, k = self.spec.stages, self.spec.width, self.spec.states
        if features.ndim != 2 or features.shape[1] != 1 + 2 * d:
            raise ValueError("Expected task IDs, symbols and packed bits without labels.")
        if features.is_floating_point() or features.is_complex():
            raise TypeError("Expected integer task IDs, symbols and packed bits.")
        features = features.long()
        tags, x = features[:, 0], features[:, 1 : d + 1]
        bits = (features[:, d + 2 :, None] >> self.shifts) & 1  # root cue unused
        attention = self.choice.masked_fill(~self.allowed, -torch.inf).softmax(-1)
        q = (bits * attention).sum(-1)
        routes = self.routes.softmax(-1)
        # One-hot matrix products preserve the study's gradient accumulation order.
        symbols = nn.functional.one_hot(x, k).to(self.root.dtype).transpose(0, 1)
        root = symbols[0] @ self.root.softmax(-1).flatten(1)
        laws = symbols[1:] @ self.laws.softmax(-1).flatten(2)
        laws = laws.reshape(d - 1, len(tags), w, k, k)
        states = [root.reshape(len(tags), w, k)]
        for j in range(d - 1):
            left, right = (torch.bmm(p.expand(len(tags), -1, -1), states[-1]) for p in routes[j])
            incoming = torch.lerp(left, right, q[:, j, None, None])
            states.append((incoming.unsqueeze(-2) @ laws[j]).squeeze(-2))
        bank = torch.cat(states, dim=1)
        answer = bank.gather(1, tags[:, None, None].expand(-1, 1, k)).squeeze(1)
        return (answer, bank) if return_states else answer


def _consistent_pairs(previous, branch, symbol, label, states):
    """Retain each pair whose determined input cells have consistent labels."""
    width = previous.shape[1]
    pairs = np.indices((width, width)).reshape(2, -1).T
    incoming = previous[np.arange(len(label))[:, None], pairs.T[branch]]
    # The last cell stands for unknown. An unknown state never rules out a pair.
    cells = np.where(incoming < 0, states**2, states * symbol[:, None] + incoming)
    tables = np.full((len(pairs), states**2 + 1), -1, dtype=np.int64)
    index = np.arange(len(pairs))[None, :]
    tables[index, cells] = label[:, None]
    tables[:, -1] = -1
    # Check every write against the final value. Any conflicting writes fail.
    keep = ((incoming < 0) | (tables[index, cells] == label[:, None])).all(0)
    return pairs[keep], tables[keep]


def infer_graph(warmup, spec=GraphSpec(), *, known_cues=None):
    """Infer candidate source pools and cue positions from labelled rows alone.

    Only propagate a state on which every remaining local rule agrees. Each
    non-root stage shares one cue across all its tasks. The last stage only
    needs the target. Optional known_cues lists the non-root bits for a control.
    """
    ids, x, packed, y = spec.unpack(warmup)
    d, w, k = spec.stages, spec.width, spec.states
    if known_cues is not None and (
        len(known_cues) != d - 1 or any(h not in range(spec.bits) for h in known_cues)
    ):
        raise ValueError("Expected one valid cue per non-root stage.")
    previous = np.full((len(ids), w), -1, dtype=np.int64)
    for tag in range(w):
        seen = ids == tag
        table = np.full(k, -1, dtype=np.int64)
        table[x[seen, 0]] = y[seen]
        if not np.array_equal(table[x[seen, 0]], y[seen]):
            raise ValueError("Root labels violate determinism.")
        previous[:, tag] = table[x[:, 0]]

    parents, offers = {}, []
    for stage in range(1, d):
        tags = [spec.target] if stage == d - 1 else range(stage * w, (stage + 1) * w)
        positions = range(spec.bits) if known_cues is None else [known_cues[stage - 1]]
        candidates = {}
        for h in positions:
            branch = (packed[:, stage] >> h) & 1
            rules = {}
            for tag in tags:
                seen = ids == tag
                pairs, tables = _consistent_pairs(
                    previous[seen], branch[seen], x[seen, stage], y[seen], k
                )
                if not len(pairs):
                    break
                rules[tag] = pairs, tables
            else:
                candidates[h] = rules
        if not candidates:
            raise ValueError(f"No deterministic cue fits stage {stage}.")
        offers.append(list(candidates))
        later = np.flatnonzero(ids // w > stage)
        following = np.full_like(previous, -1)
        for tag in tags:
            parents[tag] = (stage - 1) * w + np.unique(
                np.vstack([rules[tag][0] for rules in candidates.values()])
            )
            agreed = None
            for h, rules in candidates.items():
                pairs, tables = rules[tag]
                branch = (packed[later, stage] >> h) & 1
                # Work in blocks to bound memory when many parents survive.
                for start in range(0, len(pairs), w):
                    block = pairs[start : start + w]
                    parent = block.T[branch]
                    state = previous[later[:, None], parent]
                    cell = np.where(state < 0, k * k, k * x[later, stage, None] + state)
                    values = tables[start + np.arange(len(block))[None, :], cell]
                    if agreed is None:
                        agreed = values[:, 0].copy()
                    agreed[(values != agreed[:, None]).any(1)] = -1
                    if (agreed < 0).all():
                        break
            following[later, tag % w] = agreed
        previous = following

    # A conservative backwards traversal retains every candidate parent.
    pools = [np.array([spec.target])]
    for _ in range(d - 1):
        pools.insert(0, np.unique(np.concatenate([parents[i] for i in pools[0]])))
    return pools[:-1], offers


@dataclass
class GraphPlan:
    batches: np.ndarray
    warmup: int
    pools: list
    offers: list
    spec: GraphSpec
    known: bool


def graph_curriculum(
    sample: Callable,
    *,
    spec=GraphSpec(),
    seed=210001,
    schedule="inferred",
    steps=960,
    warmup=96,
    batch_size=128,
    known_cues=None,
    source_pools=None,
):
    """Build matched source and target practice. sample(task_ids, stream) returns
    labelled rows in task order. Stream numbers separate independent samples.

    Use 'inferred' or 'permuted' with optional '_ordered'. Explicit source_pools
    are a research control, e.g. oracle ancestors or unrelated replacements.
    """
    d, w = spec.stages, spec.width
    if not 0 < warmup < steps or batch_size < 4 or batch_size % 4:
        raise ValueError("Require 0 < warmup < steps and a batch size divisible by four.")
    policy = schedule.removesuffix("_ordered")
    if policy not in ("inferred", "permuted"):
        raise ValueError("Unknown graph schedule.")

    def rng(i):
        return np.random.default_rng([seed, 24541, i])

    def draw(ids, stream):
        rows = np.asarray(sample(ids, stream))
        if not np.array_equal(spec.unpack(rows)[0], ids):
            raise ValueError("Sampler must preserve task IDs and order.")
        return rows.astype(np.int64, copy=False)

    pre = draw(rng(2).integers(spec.target + 1, size=batch_size * warmup), 3)
    pools, offers = infer_graph(pre, spec, known_cues=known_cues)
    if source_pools is not None:
        pools = [np.asarray(a, dtype=int) for a in source_pools]
        if len(pools) != d - 1 or any(
            a.ndim != 1 or not len(a) or (a // w != j).any() for j, a in enumerate(pools)
        ):
            raise ValueError("Supply a nonempty set of task IDs per source stage.")
    if policy == "permuted":
        for j, pool in enumerate(pools):
            generator = rng(60 + j)
            perm = generator.permutation(w)
            while (perm == np.arange(w)).any():
                perm = generator.permutation(w)
            pools[j] = j * w + perm[pool % w]

    # Source-heavy first three quarters, then target-heavy consolidation.
    count = steps - warmup
    cut = 3 * count // 4
    levels = np.arange(count) % (d - 1)
    rng(4).shuffle(levels[:cut])
    rng(5).shuffle(levels[cut:])
    sizes = np.where(np.arange(count) < cut, 3 * batch_size // 4, batch_size // 4)
    stage = np.repeat(levels, sizes)
    u = rng(7).random(len(stage))
    tags = np.empty(len(stage), dtype=int)
    for j, pool in enumerate(pools):
        mask = stage == j
        tags[mask] = pool[(u[mask] * len(pool)).astype(int)]
    target_sizes = batch_size - sizes
    targets = draw(np.full(target_sizes.sum(), spec.target), 6)
    target_blocks = np.split(targets, np.cumsum(target_sizes)[:-1])
    sources = np.split(draw(tags, 8), np.cumsum(sizes)[:-1])
    order = np.arange(count)
    if schedule.endswith("_ordered"):
        movable = np.flatnonzero(np.arange(cut) % 5 != 0)
        order[movable] = movable[np.argsort(levels[movable], kind="stable")]
    # Only source blocks move. Each target remains at its original update.
    post = np.stack([np.vstack((sources[i], t)) for i, t in zip(order, target_blocks)])
    batches = np.concatenate((pre.reshape(warmup, batch_size, -1), post))
    return GraphPlan(batches, warmup, pools, offers, spec, known_cues is not None)


def fit_graph(model, plan, *, access="guided", lr=0.06):
    """Train one model. Hidden and guided can use the identical GraphPlan."""
    if model.spec != plan.spec or access not in ("hidden", "guided", "known"):
        raise ValueError("Check model dimensions and access condition.")
    if (access == "known") != plan.known:
        raise ValueError("Only the known control should supply cue positions.")
    model.train()
    model.allowed.fill_(True)
    if access == "known":
        model.restrict(plan.offers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    losses = []
    for i, batch in enumerate(plan.batches):
        if i == plan.warmup and access == "guided":
            model.restrict(plan.offers)  # retain all weights and Adam moments
        rows = torch.as_tensor(batch, device=model.root.device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        p = model(rows[:, :-1])
        loss = -p.gather(1, rows[:, -1:]).clamp_min(1e-30).log().mean()
        loss.backward()
        # Per-model gradient clipping, as in the vectorised study.
        gradients = [p.grad for p in model.parameters()]
        norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt()
        scale = (norm + 1e-6).reciprocal().clamp_max(1.0)
        for grad in gradients:
            grad.mul_(scale)
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).cpu().tolist()


# 2. Parsed ListOps. Learn flat reductions and reuse them at each node of a supplied tree.


class _ListReducer(nn.Module):
    """Inputs, labels and ranks all refer to the same ten encoded symbols."""

    @torch.no_grad()
    def reduce(self, op, children, ranks, hard=False):
        """Return one encoded digit. Soft execution still rounds at each node."""
        if op not in range(4) or len(children) < 2 or any(a not in range(10) for a in children):
            raise ValueError("Expected an operator 0..3 and at least two digits 0..9")
        device = self.table.device
        order = torch.as_tensor(ranks, dtype=torch.long, device=device)
        if hard:
            return self._hard(op, children, order)
        ops = torch.tensor([op], dtype=torch.long, device=device)
        x = torch.tensor([children], dtype=torch.long, device=device)
        return int(self(ops, x, order).argmax(1).item())

    def evaluate_tree(self, tree, ranks, hard=False):
        """Evaluate a digit or (op, child, ...) iteratively in postorder."""
        todo, values = [(tree, False)], []
        while todo:
            node, expanded = todo.pop()
            if isinstance(node, (int, np.integer)):
                if node not in range(10):
                    raise ValueError("Leaf outside 0..9")
                values.append(int(node))
            elif len(node) < 3:
                raise ValueError("Expected a node with at least two children")
            elif not expanded:
                todo.append((node, True))
                todo.extend((child, False) for child in reversed(node[1:]))
            else:
                n = len(node) - 1
                value = self.reduce(node[0], values[-n:], ranks, hard)
                values[-n:] = [value]
        return values[0]


class _RankMixer(_ListReducer):
    """Mix a left fold with rank-pair lookups, sharing the same binary law."""

    def forward(self, op, x, ranks):
        """B operator IDs, B x n children, ten ranks -> B x 10 probabilities."""
        n = x.shape[1]
        if not 2 <= n <= self.max_width:
            raise ValueError(f"Expected widths 2..{self.max_width}")
        a = self.law()
        z = a[op, x[:, 0], x[:, 1]]
        for j in range(2, n):
            # Average the lookup over all incoming states of the fold.
            z = (z[:, None] @ a[op, x[:, j]]).squeeze(1)
        if n == 2 or ranks is None:
            return z
        ordered = x.gather(1, ranks[x].argsort(1))
        left, right = ordered[:, getattr(self, f"choices{n}")].unbind(1)
        routes = torch.cat((z[:, None], a[op[:, None], left, right]), 1)
        weights = self._gate(n).softmax(-1)[op, None]
        return (weights @ routes).squeeze(1)

    def _hard(self, op, children, ranks):
        # Commit both to a single route and to a digit at every table call.
        n = len(children)
        route = 0 if n == 2 else int(self._gate(n)[op].argmax())
        winners = self._logits()[op].argmax(-1)
        if route == 0:
            state = children[0]
            for digit in children[1:]:
                state = winners[state, digit]
            return int(state)
        ordered = sorted(children, key=ranks.tolist().__getitem__)
        i, j = self._pair(n, route - 1)
        return int(winners[ordered[i], ordered[j]])


class DeepSkillP(_RankMixer):
    """Separate fold and all rank pairs with repetition for each width."""

    max_width = 5

    def __init__(self, seed=110001):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(0.15 * torch.randn(4, 10, 10, 10, generator=rng))
        self.gates = nn.ParameterList()
        for n in range(3, self.max_width + 1):
            pairs = torch.tensor(list(combinations_with_replacement(range(n), 2))).T.contiguous()
            self.register_buffer(f"choices{n}", pairs)
            self.gates.append(nn.Parameter(torch.zeros(4, pairs.size(1) + 1)))

    def _gate(self, n):
        if n > self.max_width:
            raise ValueError("DeepSkillP has no gate above width five")
        return self.gates[n - 3]

    def _pair(self, n, k):
        return getattr(self, f"choices{n}")[:, k].tolist()

    def _logits(self):
        return (self.table + self.table.transpose(1, 2)) * 0.5

    def law(self):
        return self._logits().softmax(-1)


class DeepSkillC(_RankMixer):
    """Share a fold and five bracketing rank pairs across widths."""

    max_width = 10

    def __init__(self, seed=110001):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        base = 0.15 * torch.randn(4, 10, 10, 10, generator=rng)
        x, y = torch.triu_indices(10, 10)
        pair = torch.empty(10, 10, dtype=torch.long)
        pair[x, y] = pair[y, x] = torch.arange(55)
        self.register_buffer("pair", pair)
        self.table = nn.Parameter(((base + base.transpose(1, 2)) * 0.5)[:, x, y])
        self.gates = nn.Parameter(torch.zeros(4, 6))
        for n in range(3, self.max_width + 1):
            self.register_buffer(f"choices{n}", torch.stack(self._pair(n, torch.arange(5))))

    def _gate(self, n):
        return self.gates

    def _pair(self, n, k):
        # Integer arithmetic extends the hard decoder to arbitrary finite widths.
        t = k * (n - 1)
        return t // 4, (t + 3) // 4

    def _logits(self):
        return self.table[:, self.pair]

    def law(self):
        return self.table.softmax(-1)[:, self.pair]


class DeepSkillF(_ListReducer):
    """Learn two mixtures of the previous state and next child, ignoring rank."""

    def __init__(self, seed=110001):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.route = nn.Parameter(0.1 * torch.randn(2, 2, generator=rng))
        base = 0.15 * torch.randn(4, 10, 10, 10, generator=rng)
        self.table = nn.Parameter(base + 0.7 * torch.eye(10))
        self.register_buffer("I", torch.eye(10))

    def forward(self, op, x, ranks):
        z = self.I[x[:, 0]]
        r = self.route.softmax(-1)
        law = self.table.softmax(-1).reshape(4, 100, 10)[op]
        for token in x.T[1:]:
            u, v = (r @ torch.stack((z, self.I[token]), 1)).unbind(1)
            joint = (v[:, :, None] * u[:, None, :]).flatten(1)
            z = (joint[:, None] @ law).squeeze(1)
        return z

    def _hard(self, op, children, ranks):
        # Optional projection of the baseline, outside the mixer certificate.
        i, j = self.route.argmax(-1).tolist()
        state = children[0]
        for digit in children[1:]:
            pair = (state, digit)
            state = int(self.table[op, pair[j], pair[i]].argmax())
        return state


def list_curriculum(by_width, seed=110001, schedule="early", replay=0):
    """Return training batches and the step before balanced replay begins."""
    if schedule not in ("early", "mixed", "late") or replay < 0:
        raise ValueError("Choose early/mixed/late and a nonnegative replay count")
    rng = np.random.default_rng([seed, 456])
    binary, wider = [], []
    for n in range(2, 6):
        rows = np.asarray(by_width[n])
        if (
            rows.ndim != 2
            or rows.shape[1] != n + 3
            or not len(rows)
            or rows.dtype.kind not in "iu"
            or rows[:, 1:].min() < 0
            or rows[:, 1:].max() >= 10
            or rows[:, 2].max() >= 4
        ):
            raise ValueError(f"Width {n} needs nonempty rows [id, answer, op, digits...]")
        order = rng.permutation(len(rows))
        for j in range(0, len(rows), 64):
            (binary if n == 2 else wider).append(rows[order[j : j + 64]])
    rng.shuffle(wider)
    # Move binary batches within the prefix, leaving the last quarter unchanged.
    total = len(binary) + len(wider)
    end = max(len(binary), total - total // 4)
    count = len(binary)
    slots = {
        "early": range(count),
        "late": range(end - count, end),
        "mixed": rng.choice(end, count, replace=False),
    }[schedule]
    positions = set(slots)
    small, large = iter(binary), iter(wider)
    batches = [next(small if i in positions else large) for i in range(total)]
    rng = np.random.default_rng([seed, 2993])
    repeats = replay // 4 + (np.arange(4) < replay % 4)
    for n in rng.permutation(np.repeat([2, 3, 4, 5], repeats)):
        rows = np.asarray(by_width[n])
        batches.append(rows[rng.integers(len(rows), size=64)])
    return batches, total


def infer_ranks(observations):
    """Infer encoded ranks from a collection of (answer, op, left, right)."""
    observations = tuple(observations)
    for k in range(4):
        before = {i: set() for i in range(10)}
        for y, op, a, b in observations:
            if op != k:
                continue
            if y not in (a, b):
                break
            if a != b:
                before[y].add(a if y == b else b)
        else:
            order = []
            while before:
                ready = [v for v, parents in before.items() if not parents]
                if len(ready) != 1:
                    break
                order.append(ready[0])
                del before[ready[0]]
                for parents in before.values():
                    parents.discard(ready[0])
            if len(order) == 10:
                return np.argsort(order)
    return None


@dataclass
class ListFit:
    model: nn.Module
    ranks: torch.Tensor
    recovered_at: int | None
    losses: list[float]
    primary_steps: int


def fit_lists(
    model,
    by_width,
    *,
    seed=110001,
    schedule="early",
    access="inferred",
    supplied_ranks=None,
    replay=0,
    lr=0.08,
):
    """Fit in place on rows [id, answer, op, digits...], grouped by width 2..5.

    Until evidence determines rank, inferred uses the encoded digit order and
    defer uses only the fold. Scrambled keeps that arbitrary order throughout.
    Supplied accepts a permutation mapping each encoded symbol to its rank.
    """
    if access not in ("inferred", "supplied", "scrambled", "defer"):
        raise ValueError("Unknown rank access")
    device = next(model.parameters()).device
    ranks = torch.arange(10, device=device)
    if access == "supplied":
        if supplied_ranks is None or sorted(map(int, supplied_ranks)) != list(range(10)):
            raise ValueError("Provide a permutation of the ten ranks")
        ranks = torch.as_tensor(supplied_ranks, dtype=torch.long, device=device)
    batches, primary_steps = list_curriculum(by_width, seed, schedule, replay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001, foreach=False)
    observations, recovered_at, losses = set(), None, []
    model.train()
    for step, rows in enumerate(batches, 1):
        if recovered_at is None and rows.shape[1] == 5:
            observations.update(map(tuple, rows[:, 1:].tolist()))
            solution = infer_ranks(observations)
            if solution is not None:
                recovered_at = step
                if access in ("inferred", "defer"):
                    ranks = torch.as_tensor(solution, device=device)
        b = torch.as_tensor(rows, dtype=torch.long, device=device)
        defer = access == "defer" and recovered_at is None
        probs = model(b[:, 2], b[:, 3:], None if defer else ranks)
        loss = -probs.gather(1, b[:, 1:2]).clamp_min(1e-24).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        optimizer.step()
        losses.append(loss.detach())
    return ListFit(model, ranks, recovered_at, torch.stack(losses).tolist(), primary_steps)


# 3. SCAN derivative. A grammar supplies the output positions for each command.
class DeepSkillL(nn.Module):
    """Each output slot emits a fixed action or copies the verb's action.

    slot_mod[j] gives the zero-based modifier for template position j.
    A verb v at position j has slot ID v * len(slot_mod) + j.
    """

    def __init__(self, slot_mod, *, variant="residual", seed=310001, verbs=4, actions=6):
        super().__init__()
        if variant not in ("shared", "local", "residual"):
            raise ValueError("Choose shared, local or residual")
        mods = np.asarray(slot_mod)
        if (
            mods.ndim != 1
            or mods.size == 0
            or mods.dtype.kind not in "iu"
            or mods.min() < 0
            or verbs < 1
            or actions < 1
        ):
            raise ValueError("Use nonnegative integer modifier IDs and positive vocabulary sizes")
        self.variant = variant
        n_mods = int(mods.max()) + 1
        selector = torch.tensor(np.eye(n_mods)[mods], dtype=torch.float32)
        self.register_buffer("selector", selector)

        # All variants start with identical predictions. Unseen residuals stay zero.
        rng = torch.Generator().manual_seed(int(seed))
        slots = 0.10 * torch.randn(len(mods), actions + 1, generator=rng)
        slots[:, -1] += 1.0
        self.slots = nn.Parameter(slots)
        common = 0.10 * torch.randn(verbs, 1, actions, generator=rng)
        self.lex = nn.Parameter(common.expand(-1, n_mods, -1).clone() if variant == "local" else common)
        if variant == "residual":
            self.delta = nn.Parameter(torch.zeros(verbs, n_mods, actions))

    def forward(self):
        """Return a probability vector for every (verb, position) combination."""
        logits = self.lex + self.delta if self.variant == "residual" else self.lex
        by_modifier = logits.softmax(-1).expand(-1, self.selector.size(1), -1)
        copied = self.selector[None] @ by_modifier
        direct = self.slots.softmax(-1)
        return (direct[None, :, :-1] + direct[None, :, -1:] * copied).flatten(0, 1)

    @torch.no_grad()
    def predict(self, slots):
        """Map encoded command rows to action IDs, preserving -1 padding."""
        positions = np.asarray(slots)
        choices = self().argmax(-1).cpu().numpy()
        if (
            positions.dtype.kind not in "iu"
            or (positions < -1).any()
            or (positions >= len(choices)).any()
        ):
            raise ValueError("Unknown slot ID")
        return np.where(positions == -1, -1, choices[positions.clip(0)])


def scan_schedule(sources, bare, modified, *, seed=310001, batch_size=64):
    """Build two matched schedules from three disjoint groups of row indices.

    Pair each bare occurrence of the focal verb with an ordinary source row.
    Shuffle the remaining sources with modified focal examples. The mixed
    condition permutes whole batches while preserving the final quarter.
    Pass an existing NumPy Generator as seed to continue a sampling stream.
    """
    groups = [np.asarray(g) for g in (sources, bare, modified)]
    if any(g.ndim != 1 or (g.size and g.dtype.kind not in "iu") for g in groups):
        raise ValueError("Each group must be a vector of row indices")
    sources, bare, modified = [g.astype(np.int64) for g in groups]
    ids = np.concatenate([sources, bare, modified])
    if (ids < 0).any() or np.unique(ids).size != ids.size:
        raise ValueError("Rows must be distinct and nonnegative")
    n = len(bare)
    if (
        batch_size <= 0
        or batch_size % 2
        or not 0 < n <= len(sources)
        or (2 * n) % batch_size
        or len(ids) % batch_size
    ):
        raise ValueError("Use an even batch size, full batches and one source per bare row")
    rng = np.random.default_rng(seed)
    half = batch_size // 2
    first = np.c_[rng.permutation(bare).reshape(-1, half), sources[:n].reshape(-1, half)]
    rest = rng.permutation(np.concatenate([sources[n:], modified])).reshape(-1, batch_size)
    early = np.concatenate([first, rest])
    mixed = early.copy()
    cut = len(early) - len(early) // 4
    mixed[:cut] = rng.permutation(early[:cut], axis=0)
    return {"early": early, "mixed": mixed}


def fit_scan(model, slots, labels, batches, *, lr=0.16):
    """Fit in place on aligned slot/action rows, returning one loss per batch.

    slots and labels have shape [rows, length], with matching -1 padding.
    batches holds zero-based row indices, one minibatch per row.
    """
    slots, labels, batches = (np.asarray(x) for x in (slots, labels, batches))
    if (
        any(x.ndim != 2 or not x.size or x.dtype.kind not in "iu" for x in (slots, labels, batches))
        or slots.shape != labels.shape
    ):
        raise ValueError("Expected integer matrices and aligned slot/action rows")
    if batches.min() < 0 or batches.max() >= len(slots):
        raise ValueError("Unknown training row")
    verbs, _, actions = model.lex.shape
    n_slots = verbs * len(model.slots)
    if (
        slots.min() < -1
        or labels.min() < -1
        or slots.max() >= n_slots
        or labels.max() >= actions
        or not np.array_equal(slots < 0, labels < 0)
    ):
        raise ValueError("Out-of-range IDs or mismatched padding")

    # Average within a command first, giving short and long commands equal weight.
    # Aggregate by (slot, action) so repeated occurrences share a single lookup.
    weights = (labels >= 0).astype(np.float64)
    lengths = weights.sum(1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Each command must contain an action")
    weights /= lengths * batches.shape[1]
    indices = np.maximum(slots.astype(np.int64), 0) * actions + np.maximum(labels.astype(np.int64), 0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
    model.train()
    losses = []
    for rows in batches:
        counts = np.bincount(indices[rows].ravel(), weights[rows].ravel(), minlength=n_slots * actions)
        mass = model.slots.new_tensor(counts)
        loss = -(model().clamp_min(1e-30).log().flatten() * mass).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).cpu().tolist()


# Long spellings for readers who prefer descriptive imports.
DeepSkillCompact = DeepSkillC
DeepSkillPair = DeepSkillP
DeepSkillFold = DeepSkillF
DeepSkillLexicon = DeepSkillL


# 4. Reproducible examples. The teacher is a data generator, never a model layer.


class GraphTeacher:
    """The paper's eight-stage graph. Supply only sample() to a new learner.

    The target split holds out one path parity while keeping every local edge
    represented. Group multiplication and the true paths are private to the
    generator. The training code above has access only to sampled rows.
    """

    spec = GraphSpec()

    def __init__(self, seed=210004):
        self.seed = seed
        d, w, k = self.spec.stages, self.spec.width, self.spec.states
        target = self.spec.target
        group = list(permutations(range(3)))
        self.product = np.array([[group.index(tuple(a[i] for i in b)) for b in group] for a in group])
        cues = np.array([(0, *p) for p in product((0, 1), repeat=d - 1)])
        odd = cues.sum(1) % 2 == 1

        def edges(paths, mask):
            return set(zip(paths[mask, 1:].ravel(), cues[mask, 1:].ravel()))

        for attempt in range(1000):
            rng = self._rng(1 + 1000 * attempt)
            self.families = np.concatenate(
                [rng.permutation(np.repeat(np.arange(3), 4)) for _ in range(d)]
            )
            self.parents = np.full((target + 1, 2), -1, dtype=int)
            for tag in range(w, target + 1):
                first = (tag // w - 1) * w
                candidates = np.arange(first, first + w)
                same = self.families[candidates] == self.families[tag]
                self.parents[tag] = rng.choice(candidates[same], 2, replace=False)
            paths = self._paths(np.full(len(cues), target), cues)

            if edges(paths, odd) == edges(paths, ~odd):
                break
        else:
            raise RuntimeError("Could not draw an edge-matched teacher.")
        maps = np.array(list(permutations(range(k))))
        self.maps = np.vstack([maps[rng.choice(len(maps), w, replace=False)] for _ in range(d)])
        self.positions = rng.integers(self.spec.bits, size=d)

    def _rng(self, stream):
        return np.random.default_rng([self.seed, 24541, stream])

    def _paths(self, ids, cues):
        d, w = self.spec.stages, self.spec.width
        paths = np.full((len(ids), d), -1, dtype=int)
        paths[np.arange(len(ids)), ids // w] = ids
        for j in range(d - 1, 0, -1):
            live = paths[:, j] >= 0
            paths[live, j - 1] = self.parents[paths[live, j], cues[live, j]]
        return paths

    def sample(self, ids, stream, held=False):
        """Generate independent rows, restricting parity only on target tasks."""
        ids = np.asarray(ids, dtype=np.int64)
        rng = self._rng(stream)
        spec = self.spec
        x = rng.integers(spec.states, size=(len(ids), spec.stages))
        packed = rng.integers(2**spec.bits, size=x.shape)
        cues = (packed >> self.positions) & 1
        flip = ((cues[:, 1:].sum(1) + self.seed % 2 + int(held)) % 2) * (ids == spec.target)
        packed[:, 1] ^= flip << self.positions[1]
        cues[:, 1] ^= flip
        paths = self._paths(ids, cues)
        y = np.zeros(len(ids), dtype=int)
        for j, tags in enumerate(paths.T):
            active = tags >= 0
            symbol = self.maps[tags[active], x[active, j]]
            y[active] = self.product[y[active], symbol]
        return np.column_stack((ids, x, packed, y))

    def test(self):
        return self.sample(np.full(4096, self.spec.target), 10, held=True)

    def control_pools(self, schedule):
        """Privileged source selection for the oracle and remote controls only."""
        if schedule not in ("oracle", "remote"):
            raise ValueError("Expected oracle or remote")
        target, w = self.spec.target, self.spec.width
        pools = [np.array([target])]
        for _ in range(self.spec.stages - 1):
            pools.insert(0, np.unique(self.parents[pools[0]]))
        if schedule == "remote":
            for j in range(3):
                tags = np.arange(j * w, (j + 1) * w)
                other = tags[self.families[tags] == (self.families[target] + 1) % 3]
                pools[j] = self._rng(40 + j).choice(other, len(pools[j]), replace=False)
        return pools[:-1]


def study_plan(teacher, access="guided", schedule="inferred"):
    """Translate study condition names into the inputs visible to the controller."""
    if access not in ("guided", "hidden", "known"):
        raise ValueError("Expected guided, hidden or known")
    control = schedule in ("oracle", "remote")
    return graph_curriculum(
        teacher.sample,
        seed=teacher.seed,
        spec=teacher.spec,
        schedule="inferred" if control else schedule,
        known_cues=teacher.positions[1:] if access == "known" else None,
        source_pools=teacher.control_pools(schedule) if control else None,
    )


@torch.no_grad()
def predict_graph(model, features, batch_size=128):
    """Predict integer labels from unlabelled features, in bounded batches."""
    model.eval()
    x = torch.as_tensor(features, dtype=torch.long)
    return torch.cat(
        [model(chunk.to(model.root.device)).argmax(1).cpu() for chunk in x.split(batch_size)]
    ).numpy()


@torch.no_grad()
def load_graph(path, seed=210004, access="guided"):
    """Read a saved inferred-practice model from results/graph.npz on CPU."""
    key = f"{seed}_{access}_inferred_"
    model = DeepSkill(seed)
    with np.load(path, allow_pickle=False) as weights:
        for name, param in model.named_parameters():
            param.copy_(torch.from_numpy(weights[key + "weight_" + name]))
        model.allowed.copy_(torch.from_numpy(weights[key + "allowed"]))
    return model.eval()


@torch.no_grad()
def load_compact(path, seed=110025, schedule="mixed", step=453):
    """Read analysis/proofs/trees.npz. Return model, ranks, digit and operator maps."""
    model = DeepSkillC(seed)
    with np.load(path, allow_pickle=False) as saved:
        match = (saved["seed"] == seed) & (saved["step"] == step) & (saved["schedule"] == schedule)
        if match.sum() != 1:
            raise ValueError("Expected a single saved seed, schedule and step.")
        i = np.flatnonzero(match)[0]
        model.table.copy_(torch.from_numpy(saved["table"][i]))
        model.gates.copy_(torch.from_numpy(saved["gates"][i]))
        ranks = torch.as_tensor(saved["ranks"][i], dtype=torch.long)
        return model.eval(), ranks, saved["digits"][i], saved["ops"][i]


def _run_graph(args):
    teacher = GraphTeacher(args.seed)
    plan = study_plan(teacher, args.access, args.schedule)
    model = DeepSkill(args.seed).to(args.device)
    losses = fit_graph(model, plan, access=args.access)
    test = teacher.test()
    predictions = predict_graph(model, test[:, :-1])
    return {
        "model": "DeepSkill",
        "access": args.access,
        "updates": len(losses),
        "offers": plan.offers,
        "held_out": len(test),
        "accuracy": float((predictions == test[:, -1]).mean()),
    }


def _run_lists(args, archive):
    from runtime.lists import data, evaluate

    models = {"DeepSkillC": DeepSkillC, "DeepSkillP": DeepSkillP, "DeepSkillF": DeepSkillF}
    by_width, digits, ops = data.stream(archive, args.seed)
    model = models[args.model](args.seed).to(args.device)
    fit = fit_lists(
        model,
        by_width,
        seed=args.seed,
        schedule=args.schedule,
        access=args.access,
        replay=args.replay,
        lr=args.lr,
        supplied_ranks=np.argsort(digits) if args.access == "supplied" else None,
    )
    panel = evaluate.pack(evaluate.generate(args.seed, 128), ops)
    _, correct = evaluate.trees(model.cpu().eval(), fit.ranks.cpu(), digits, *panel)
    return {
        "model": args.model,
        "updates": len(fit.losses),
        "lr": args.lr,
        "access": "unused" if args.model == "DeepSkillF" else args.access,
        "order_identified_at": fit.recovered_at,
        "triples": len(correct),
        "triple": float(correct.all(1).mean()),
    }


def _run_scan(args, archive):
    from runtime.scan import panel

    world = panel.world(args.seed, archive)
    # Original schedule IDs refer to the full corpus. Convert them to row offsets.
    batches = np.searchsorted(world["ids"], world["schedules"][args.schedule])
    model = DeepSkillL(world["slot_mod"], variant=args.variant, seed=args.seed).to(args.device)
    losses = fit_scan(model, world["a"], world["b"], batches)
    scores = panel.assess(world, model.predict(world["a"]), model.predict(world["c"]))
    return {"model": "DeepSkillL", "variant": args.variant, "updates": len(losses), **scores}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="task", required=True)
    graph = commands.add_parser("graph", help="train one graph model offline (default)")
    lists = commands.add_parser("lists", help="train one parsed ListOps model")
    scan = commands.add_parser("scan", help="train one SCAN lexicon")
    for cmd, seed in ((graph, 210004), (lists, 110001), (scan, 310001)):
        cmd.add_argument("--seed", type=int, default=seed)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    graph.add_argument("--access", choices=("guided", "hidden", "known"), default="guided")
    graph.add_argument(
        "--schedule",
        default="inferred",
        choices=("inferred", "permuted", "inferred_ordered", "permuted_ordered", "oracle", "remote"),
    )
    lists.add_argument(
        "--model", choices=("DeepSkillC", "DeepSkillP", "DeepSkillF"), default="DeepSkillC"
    )
    lists.add_argument("--schedule", choices=("early", "mixed", "late"), default="early")
    lists.add_argument(
        "--access", choices=("inferred", "supplied", "scrambled", "defer"), default="inferred"
    )
    lists.add_argument("--replay", type=int, choices=(0, 160), default=0)
    lists.add_argument("--lr", type=float, default=0.08)
    scan.add_argument("--variant", choices=("shared", "local", "residual"), default="residual")
    scan.add_argument("--schedule", choices=("early", "mixed"), default="mixed")
    args = parser.parse_args((sys.argv[1:] if argv is None else argv) or ["graph"])
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(1)
    if args.task == "graph":
        result = _run_graph(args)
    else:
        root = Path(__file__).resolve().parent.parent
        archive = root / "runtime" / "data.zip"
        if not archive.is_file():
            parser.error(
                "Use the repository copy and first run python tools/prepare_data.py "
                "from the repository root. The graph experiment runs standalone."
            )
        sys.path.insert(0, str(root))
        try:
            result = (_run_lists if args.task == "lists" else _run_scan)(args, archive)
        finally:
            sys.path.pop(0)
    record = {"seed": args.seed, "schedule": args.schedule, "device": args.device, **result}
    print(json.dumps(record, indent=2, default=int))


if __name__ == "__main__":
    main()
