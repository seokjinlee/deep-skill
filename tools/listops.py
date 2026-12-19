"""Compile the single-operator training rows and matched ListOps reference edits."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


DIGITS = tuple(range(10))
OPERATORS = ("MAX", "MIN", "MED", "SM")


def reduce_op(op, args):
    if op == "MAX":
        return max(args)
    if op == "MIN":
        return min(args)
    if op == "SM":
        return sum(args) % 10
    if op == "MED":
        a = sorted(args)
        return (a[(len(a) - 1) // 2] + a[len(a) // 2]) // 2
    raise ValueError(op)


def examples(raw):
    for idx, row in enumerate(raw.decode("utf-8").splitlines()):
        label, expression = row.split("\t")
        yield idx, int(label), expression.split()


def training(raw):
    groups = {str(k): [] for k in range(2, 6)}
    for i, label, words in examples(raw):
        if words.count("]") != 1:
            continue
        op, *items, _ = (w for w in words if w not in ("(", ")"))
        args = list(map(int, items))
        if reduce_op(op[1:], args) != label:
            raise ValueError(f"Wrong training label on row {i}")
        groups[str(len(args))].append((i, label, OPERATORS.index(op[1:]), *args))
    return groups


@dataclass
class Node:
    tag: str
    pos: int
    children: tuple
    value: int
    depth: int
    idx: int


def parse(words, buckets, counter):
    """Assign digits IDs 0–9 and operators consecutive postorder IDs across trees."""
    stack = []
    for i, word in enumerate(words):
        if word in ("(", ")"):
            continue
        if word.startswith("["):
            stack.append((word[1:], i, []))
            continue
        if word == "]":
            tag, pos, children = stack.pop()
            result = reduce_op(tag, [k.value for k in children])
            height = 1 + max(k.depth for k in children)
            idx = next(counter)
            buckets[height, len(children)].append(
                (idx, OPERATORS.index(tag), *(k.idx for k in children)))
            node = Node(tag, pos, tuple(children), result, height, idx)
        else:
            node = Node("digit", i, (), int(word), 0, int(word))
        if stack:
            stack[-1][2].append(node)
    return node


@lru_cache(None)
def image(tag, inputs):
    if (tag == "SM" and DIGITS in inputs) or all(v == DIGITS for v in inputs):
        return DIGITS
    values = set()
    for args in product(*inputs):
        values.add(reduce_op(tag, args))
        if len(values) == 10:
            return DIGITS
    return tuple(sorted(values))


def feasible(node, depth):
    """Allow each subtree beyond the cutoff to take any digit independently."""
    if node.depth <= depth:
        return (node.value,)
    if depth == 0:
        return DIGITS
    return image(node.tag, tuple(sorted(feasible(k, depth - 1) for k in node.children)))


@lru_cache(25_000)
def context(tag, siblings):
    return tuple(reduce_op(tag, siblings + (d,)) for d in DIGITS)


def candidates(node, depth, action, groups):
    """Compose each possible digit change with its ancestors' response maps."""
    for j, child in enumerate(node.children):
        if depth + 1 + child.depth < 4:
            continue
        siblings = tuple(sorted(c.value for i, c in enumerate(node.children) if i != j))
        local = context(node.tag, siblings)
        root = tuple(action[y] for y in local)
        if child.children:
            candidates(child, depth + 1, root, groups)
        else:
            old = child.value
            for new in DIGITS:
                if new != old:
                    change = child.pos, old, new, root[new], int(local[new] != node.value)
                    groups[depth + 1][int(root[new] != root[old])].append(change)


def choose(root):
    """Prefer deep edits with the same substitution and a changed immediate parent."""
    groups = defaultdict(lambda: [[], []])
    candidates(root, 0, DIGITS, groups)
    for depth in sorted(groups, reverse=True):
        foils, flips = groups[depth]
        if not foils or not flips:
            continue
        best = {}
        for g in foils:
            k = g[1:3]
            if k not in best or g[4] > best[k][4]:
                best[k] = g
        matched = [(f, best[f[1:3]]) for f in flips if f[1:3] in best]
        if matched:
            f, g = max(matched, key=lambda x: x[1][4])
        else:
            f, g = max(product(flips, foils), key=lambda x: (
                x[1][4], x[0][0] != x[1][0],
                -abs((x[0][2] - x[0][1]) - (x[1][2] - x[1][1]))))
        return depth, f, g
    return -1, None, None


def evaluation(raw):
    from itertools import count

    counter = count(10)
    buckets = defaultdict(list)
    roots, labels, root_ops = [], [], []
    columns = {k: [] for k in ("depth", "tokens", "n2", "n4", "edit_depth",
                               "foil_parent_changed", "same_substitution")}
    for i, label, words in examples(raw):
        root = parse(words, buckets, counter)
        if root.value != label:
            raise ValueError(f"Wrong test label on row {i}")
        ids, answers = [root.idx], [label]
        depth, f, g = choose(root)
        for edit in (f, g):
            node = root
            if edit:
                pos, old, new, expected, _ = edit
                copy = words.copy()
                copy[pos] = str(new)
                node = parse(copy, buckets, counter)
                if node.value != expected or int(words[pos]) != old:
                    raise ValueError(f"Invalid edit on row {i}")
            ids.append(node.idx)
            answers.append(node.value)
        roots.append(ids)
        labels.append(answers)
        root_ops.append(root.tag)
        info = (root.depth, len(words), len(feasible(root, 2)), len(feasible(root, 4)),
                depth, g[4] if g else -1, int(f[1:3] == g[1:3]) if f else -1)
        for key, val in zip(columns, info):
            columns[key].append(val)
    blocks = {f"b{h:02d}_{n}": v for (h, n), v in sorted(buckets.items())}
    return dict(roots=roots, labels=labels, total=next(counter), **columns,
                **blocks, rootops=root_ops)
