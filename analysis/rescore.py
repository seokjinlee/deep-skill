"""Check all main endpoints against archived decisions and regenerated labels."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from summarize import ROOT, records

from graph.tasks import Teacher, T
from lists.evaluate import generate
from scan import panel as scan


def verify(actual, expected, label):
    if not np.isclose(actual, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Score mismatch {label} ({actual} vs {expected})")


def check(group, arrays):
    panel, seed = group["panel"], group["seed"]
    if panel == "graph":
        teacher = Teacher(seed)
        labels = teacher.sample(np.full(4096, T), 10, held=True)[:, -1]
    elif panel == "lists":
        labels = generate(seed, 128)["labels"]
    else:
        z = scan.world(seed, ROOT / "runtime" / "data.zip")
    for row in group["rows"]:
        key = f"{seed}_{row['variant']}_{row['schedule']}_"
        if panel == "graph":
            p = arrays[key + "test"]
            verify(np.mean(p == labels), row["accuracy"], key)
        elif panel == "lists":
            for stage in ("", "replay_"):
                p = arrays[key + stage + "deep"]
                ok = (p == labels).all(1)
                verify(ok.mean(), row[stage + "triple"], key + stage)
                for d, section in zip((5, 8, 12), np.split(ok, 3)):
                    verify(section.mean(), row[stage + "d" + str(d)], key + stage + str(d))
        else:
            p = arrays[key + "decision"].astype(np.int64)
            scores = scan.assess(z, scan.decode(p, z["a"]), scan.decode(p, z["c"]))
            for metric, value in scores.items():
                verify(value, row[metric], key + metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    groups = records(args.results)
    with ExitStack() as stack:
        for panel in ("graph", "lists", "scan"):
            arrays = stack.enter_context(np.load(args.results / (panel + ".npz"), allow_pickle=False))
            count = 0
            for group in groups.values():
                if group["panel"] == panel:
                    check(group, arrays)
                    count += len(group["rows"])
            print(f"{panel} verified for {count} fits", flush=True)


if __name__ == "__main__":
    main()
