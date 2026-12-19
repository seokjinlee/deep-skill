"""Certify the selected guided/inferred checkpoint in world 210004.

The claim covers every valid target input in real arithmetic with the saved
logits and cue mask. It does not cover hardware roundoff or other task tags.
The checkpoint was chosen after inspecting the results.
"""

from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from runpy import run_path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
# Load the frozen teacher directly to avoid importing the PyTorch trainer.
task = run_path(str(ROOT / "runtime/graph/tasks.py"))
D, W, K, H = (task[key] for key in ("D", "W", "K", "H"))
MUL = task["MUL"]
SEED = 210004
CELL = "guided_inferred"
SCALE = 10**9


@lru_cache(maxsize=None)
def exp_upper(hundredths):
    """Upper bound exp(-d) for d >= hundredths / 100 >= 0."""
    gap = Fraction(hundredths, 100)
    term = total = Fraction(1)
    for i in range(1, 25):
        term *= gap / i
        total += term
    # The omitted terms of exp(gap) are nonnegative.
    return 1 / total


def winner(logits):
    """Return the maximizing index and a rational floor on its softmax mass."""
    index = int(np.argmax(logits))
    # Conversion through binary64 is exact for each stored binary32 logit.
    peak = Fraction(float(logits[index]))
    gaps = (peak - Fraction(float(v)) for v in logits)
    denominator = sum(exp_upper(int(100 * d)) for d in gaps)
    return index, Fraction(SCALE // denominator, SCALE)


def certify(path):
    teacher = task["Teacher"](SEED)
    prefix = f"{SEED}_{CELL}_"
    shapes = {
        "root": (K, W, K),
        "routes": (D - 1, 2, W, W),
        "laws": (D - 1, K, W, K, K),
        "choice": (D - 1, H),
    }
    with np.load(path, allow_pickle=False) as data:
        mask = data[prefix + "allowed"]
        weights = {k: data[prefix + "weight_" + k] for k in shapes}
    for key, shape in shapes.items():
        a = weights[key]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} logits")
    # With finite logits and a singleton mask, the surviving cue has mass one.
    expected = np.eye(H, dtype=bool)[teacher.pos[1:]]
    if mask.dtype != np.bool_ or not np.array_equal(mask, expected):
        raise ValueError("Expected the correct singleton cue at every depth")

    bounds = {}
    minima = []
    root_pairs = []
    relabellings = {}
    for depth in range(1, D):
        for node in teacher.anc[depth]:
            slot = node % W
            candidates = []
            for bit, parent in enumerate(teacher.parents[node]):
                route = weights["routes"][depth - 1, bit, slot]
                selected, route_mass = winner(route)
                if depth == 1:
                    root_pairs.append((int(node), bit, int(parent), selected))
                elif selected != parent % W:
                    raise ValueError(f"Unexpected upper route at node {node}, bit {bit}")

                for value in range(K):
                    if depth == 1:
                        # All roots read the same symbol. The chosen root can
                        # encode it differently if the next law compensates.
                        state, incoming = winner(weights["root"][value, selected])
                        truth = teacher.maps[parent, value]
                        mapping = relabellings.setdefault(int(node), {})
                        if mapping.setdefault(int(truth), int(state)) != state:
                            raise ValueError("Branches disagree on the root code")
                    else:
                        # Check every possible incoming teacher state.
                        state = truth = value
                        incoming = bounds[parent]
                    for symbol in range(K):
                        law = weights["laws"][depth - 1, symbol, slot, state]
                        output, law_mass = winner(law)
                        if output != MUL[truth, teacher.maps[node, symbol]]:
                            raise ValueError(f"Incorrect composition at node {node}, bit {bit}")
                        # Keep one contribution in the soft mixture. Every
                        # other route and state contributes nonnegative mass.
                        candidates.append(incoming * route_mass * law_mass)
            bounds[node] = min(candidates)
        minima.append(min(bounds[u] for u in teacher.anc[depth]))

    target = bounds[task["T"]]
    if target <= Fraction(1, 2):
        raise ValueError("Lower bound does not certify a unique correct class")
    if any(parent == selected for _, _, parent, selected in root_pairs):
        raise ValueError("Expected every target-reachable root choice to disagree")

    print(f"World {SEED}, {CELL}. Root IDs are zero-based.")
    print("node  bit  teacher_root  argmax_root")
    for node, bit, parent, selected in root_pairs:
        print(f"{node:4}  {bit:3}  {parent:12}  {selected:11}")
    for node, mapping in relabellings.items():
        images = [mapping[x] for x in range(K)]
        if sorted(images) != list(range(K)):
            raise ValueError("Root code is not a permutation")
        print("Root relabelling for child", node, images)
    print("Minimum correct-class mass by depth, rounded down in billionths")
    print(*(int(SCALE * v) for v in minima))
    whole, digits = divmod(int(target * SCALE), SCALE)
    print(f"All target inputs certified. Correct-class mass >= {whole}.{digits:09d}")
    return target


if __name__ == "__main__":
    certify(ROOT / "results/graph.npz")
