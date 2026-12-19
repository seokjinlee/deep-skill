"""Rebuild the run's report and every contrast from the compact CSV release."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import report


def records(folder):
    meta = json.loads((folder / "run.json").read_text())
    manifest = (ROOT / "runtime/MANIFEST.json").read_bytes()
    if meta["study_id"] != hashlib.sha256(manifest).hexdigest():
        raise ValueError("Unknown runtime version")
    for name, sha in json.loads(manifest)["files"].items():
        if name != "data.zip" and report.sha((ROOT / "runtime" / name).read_bytes()) != sha:
            raise ValueError("Runtime changed " + name)
    groups = {}
    for key, (panel, seed) in report.expected("main").items():
        groups[key] = dict(panel=panel, seed=seed, rows=[],
                           diagnostics=meta["diagnostics"].get(key, {}))
    for panel, config in report.PLAN["units"].items():
        with (folder / (panel + ".csv")).open(newline="") as f:
            for row in csv.DictReader(f):
                key = panel + "-" + row.pop("seed")
                fit = dict(variant=row.pop("variant"), schedule=row.pop("schedule"))
                for name, val in row.items():
                    if val:
                        x = float(val)
                        if not math.isfinite(x):
                            raise ValueError(f"Nonfinite metric in {key}")
                        fit[name] = x
                groups[key]["rows"].append(fit)
        for key, r in groups.items():
            if r["panel"] == panel:
                cells = [[x["variant"], x["schedule"]] for x in r["rows"]]
                if sorted(cells) != sorted(config["cells"]):
                    raise ValueError("Missing or duplicate cell in " + key)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/summary")
    args = parser.parse_args()
    data = records(args.results)
    files = report.analyze(data, "main")
    args.out.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        (args.out / name).write_bytes(content)
    print(files["REPORT.md"].decode().split("## Main results")[0].replace("→", "->"))
    print("All condition means and per-unit differences saved to", args.out)


if __name__ == "__main__":
    main()
