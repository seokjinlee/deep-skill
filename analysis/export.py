"""Build the public tables and compact numerical evidence from a complete run."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import report


def selected_weights(archive, panel, key, r, out):
    prefix = f"units/{key}/"
    seed = r["seed"]
    if panel == "graph":
        with np.load(io.BytesIO(archive.read(prefix + "graph.npz"))) as w:
            for cell, predictions in zip(w["cells"], w["test"]):
                out[f"{seed}_{cell}_test"] = predictions.astype(np.uint8)
            for cell in ("guided_inferred", "hidden_inferred"):
                i = w["cells"].tolist().index(cell)
                for name in ("weight_root", "weight_routes", "weight_choice",
                             "weight_laws", "allowed"):
                    out[f"{seed}_{cell}_{name}"] = w[name][i]
    if panel == "lists":
        for v, schedule in report.PLAN["units"]["lists"]["cells"]:
            name = f"{v}-{schedule}.npz"
            with np.load(io.BytesIO(archive.read(prefix + name))) as w:
                for field in ("deep", "replay_deep"):
                    out[f"{seed}_{v}_{schedule}_{field}"] = w[field]
                if schedule == "mixed" and v in ("legacy_infer", "legacy_known",
                                                  "compact_infer", "compact_known"):
                    for k in w.files:
                        if k.startswith("p_") or k == "ranks":
                            out[f"{seed}_{v}_{schedule}_{k}"] = w[k]
    if panel == "scan":
        with np.load(io.BytesIO(archive.read(prefix + "scan_rows.npz"))) as w:
            for v, schedule in report.PLAN["units"]["scan"]["cells"]:
                name = f"{v}_{schedule}_decision"
                out[f"{seed}_{name}"] = w[name].astype(np.uint8)


def details(r):
    d = r["diagnostics"]
    if r["panel"] == "lists":
        return {"schedules": {k: {"at": v["at"]} for k, v in d["schedules"].items()}}
    if r["panel"] == "scan":
        return {"probe": d["probe"], "lookup_exact": d["lookup_exact"]}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path, help="A new directory")
    args = parser.parse_args()
    records = report.read_zip(args.archive, "main")
    if set(records) != set(report.expected("main")):
        raise ValueError("All 72 units are required")
    dst = args.destination
    dst.mkdir(exist_ok=False, parents=True)
    meta = dict(study_id=report.version(),
                archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                environment={k: v for k, v in next(iter(records.values()))["env"].items()
                             if k != "worker"}, diagnostics={})
    with ZipFile(args.archive) as z:
        for panel, seeds in report.PLAN["modes"]["main"].items():
            rows, weights = [], {}
            for seed in seeds:
                key = f"{panel}-{seed}"
                r = records[key]
                if panel != "graph":
                    meta["diagnostics"][key] = details(r)
                rows.extend(dict(seed=seed, **row) for row in r["rows"])
                selected_weights(z, panel, key, r, weights)
            header = ["seed", "variant", "schedule"]
            header += sorted({k for row in rows for k in row} - set(header))
            with (dst / (panel + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, header, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            if weights:
                np.savez_compressed(dst / (panel + ".npz"), **weights)
            print(panel, len(rows), "fits")
    (dst / "run.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
