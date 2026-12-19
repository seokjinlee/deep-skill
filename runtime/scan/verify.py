"""Run stand-alone with python -m scan.verify data.zip from the runtime root."""

from pathlib import Path
import argparse
import tempfile
import numpy as np
import torch
from .panel import (
    Lexical,
    run,
    world,
    CELLS,
    MODS,
    read,
    require,
    assess,
    decode,
    local_default,
    invariant_probe,
    METRICS,
)


def validate_world(z, archive):
    """Check the frame against an independent SCAN implementation used only for QA."""
    tr, te, _ = read(str(archive))
    roles = z["audit"]["seen"]
    aliases = z["audit"]["alternative_actions"]
    focal = z["audit"]["focal"]
    require(len(z["audit"]["witness_rows"]) == 25, "frame source count")
    require(not set(z["ids"]) & set(z["audit"]["witness_rows"]), "double counted witnesses")
    for j in z["audit"]["witness_rows"]:
        require(focal not in tr[j][0], "focal lexical leakage")

    def independent(x):
        for sep in ("and", "after"):
            if sep in x:
                cut = x.index(sep)
                a = independent(x[:cut])
                b = independent(x[cut + 1 :])
                return a + b if sep == "and" else b + a
        copies = {"twice": 2, "thrice": 3}.get(x[-1], 1)
        term = x if copies == 1 else x[:-1]
        w = term[0]
        m = MODS.index(term[1:])
        a = "I_" + w.upper()
        if w == focal:
            a = aliases.get(str(m), a)
        if len(term) == 1:
            body = (a,)
        else:
            turn = "I_TURN_" + term[-1].upper()
            body = (
                (turn, turn, a)
                if term[1] == "opposite"
                else (turn, a) * 4
                if term[1] == "around"
                else (turn, a)
            )
        return body * copies

    for data, k, y in ((tr, "ids", "b"), (te, "test_ids", "d")):
        for j, v in zip(z[k], z[y]):
            outputs = tuple(z["audit"]["vocabulary"][a] for a in v if a >= 0)
            require(independent(data[j][0]) == outputs, "reference target mismatch")
    for a, b in z["test_ids"].reshape(-1, 2):
        x = te[a][0]
        y = te[b][0]
        diffs = [i for i, (s, t) in enumerate(zip(x, y)) if s != t]
        require(len(diffs) == 1 and len(x) == len(y), "unpaired commands")
        k = diffs[0]
        require({x[k], y[k]} == {"left", "right"} and k > x.index(focal), "wrong edit")
        require(MODS.index(y[y.index(focal) + 1 : k + 1]) in roles, "missing seen counterpart")
    require(z["audit"]["lookup_exact"] == 1.0, "symbolic control failed")
    sch = z["schedules"]
    require(np.array_equal(sch["mixed"][48:], sch["early"][48:]), "mismatched tails")


def verify(archive, directory, seed, res=None, smoke=False):
    folder = Path(directory)
    states = torch.load(folder / "scan_models.pt", map_location="cpu", weights_only=True)
    z = world(seed, archive)
    validate_world(z, archive)
    if res is not None:
        require(all(res["diagnostics"][k] == v for k, v in z["audit"].items()), "audit mismatch")
        by = {(r["variant"], r["schedule"]): r for r in res["rows"]}
        require(len(res["rows"]) == len(CELLS) and set(by) == set(CELLS), "cells missing")
    with torch.no_grad(), np.load(folder / "scan_rows.npz") as arr:
        for k in ["ids", "test_ids", "group"]:
            require(np.array_equal(z[k], arr[k]), "panel mismatch")
        for v, s in CELLS:
            ids = arr["ids_" + s]
            require(np.array_equal(z["schedules"][s], ids), "order mismatch")
            name = v + "_" + s
            losses = arr[name + "_loss"]
            require(
                len(losses) == (4 if smoke else 64) and np.all(np.isfinite(losses)), "bad losses"
            )
            model = Lexical(v, seed, z["slot_mod"])
            # Check compressed histogram loss against literal token loss at initialization.
            ix = np.searchsorted(z["ids"], ids[0])
            pos = z["a"][ix]
            y = z["b"][ix]
            p = model().numpy()
            literal = np.mean([-np.log(p[t[t >= 0], u[t >= 0]]).mean() for t, u in zip(pos, y)])
            require(abs(literal - losses[0]) < 1e-5, "compressed objective mismatch")
            obs = {}
            for pref in ("short_", ""):
                key = name + "_" + pref
                model.load_state_dict(states[key + "state"])
                p = model().numpy()
                rows = arr[key + "decision"]
                require(np.allclose(p.sum(1), 1, rtol=1e-5, atol=1e-6), "unnormalized")
                require(np.all(p.max(1) - p[np.arange(len(p)), rows] < 3e-6), "bad decisions")
                # Reconstruct every predicted string from the 108 saved slot choices.
                m = assess(z, decode(rows, z["a"]), decode(rows, z["c"]))
                obs.update({pref + k: value for k, value in m.items()})
            obs["params"] = sum(p.numel() for p in model.parameters())
            obs["backoff"] = local_default(model, z) if v == "local" else obs["paired"]
            if v == "adaptive":
                invariant_probe(model, z)
            if res is not None:
                for k in METRICS:
                    require(abs(obs[k] - by[v, s][k]) < 1e-7, f"metric mismatch {v} {s} {k}")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--seed", type=int, default=8057)
    p.add_argument("--directory", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.directory is None:
        with tempfile.TemporaryDirectory(prefix="scan_qa_") as tmp:
            r = run(a.seed, torch.device("cpu"), Path(tmp), a.archive, a.smoke)
            verify(a.archive, tmp, a.seed, r, a.smoke)
    else:
        verify(a.archive, a.directory, a.seed, smoke=a.smoke)
    print(
        "SCAN source, schedules, parser, counterfactuals, first losses, saved weights and predictions verified."
    )
