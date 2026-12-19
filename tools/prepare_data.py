"""Rebuild the exact input archive from six pinned public source files."""
import argparse
import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from listops import evaluation, training

LISTOPS = ("https://raw.githubusercontent.com/nyu-mll/spinn/"
           "1e2805c7b0b327db5d9d78e9b7792ad31678edfa/python/spinn/data/listops/")
SCAN = ("https://raw.githubusercontent.com/brendenlake/SCAN/"
        "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/")
SOURCES = {
    "train_d20s.tsv": "655a1ffd18e1044e3bd0b1d891825a8d7c1502ab3dc053452f2491094dbfe65c",
    "test_d20s.tsv": "71335416e6896e8dd8dc69281c8ed9b37316382d05d3705d660461564e843840",
    "length_split/tasks_train_length.txt": "b034212dc7cf87ce62f3a067dd6ad49c4d5cd18d51d615d13825516bcb1ebbc2",
    "length_split/tasks_test_length.txt": "0760752ed34a75116ae11dcc1ee17526b7500060da1366540730fa24894d7db3",
    "LICENSE": "5caff9408d400e1d9b271bf48b967154cdf6a37c16c965f91775da3af9291f67",
    "README.md": "a383edc2fcc023202b12cafcf937754a681637afbb4ac930ac577d2fa2036c53",
}
EXPECTED = "f9a3540a035e2e6f37479a502ea9e515689d62bbf98de6eacd0bbacc2e634f6e"
TARGET = Path(__file__).resolve().parents[1] / "runtime" / "data.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(name, local):
    if local:
        data = (local / Path(name).name).read_bytes()
    else:
        base = LISTOPS if name.endswith(".tsv") else SCAN
        with urlopen(base + name, timeout=90) as f:
            data = f.read(32_000_000)
    data = data.replace(b"\r\n", b"\n")
    if digest(data) != SOURCES[name]:
        raise ValueError(f"Unexpected source hash for {name}")
    return data


def npz(arrays):
    """Fix byte order, timestamps and host flags to match the study inputs."""
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for key, values in arrays.items():
            a = np.array(values, dtype="<U5" if key == "rootops" else "<i8")
            entry = ZipInfo(key + ".npy")
            entry.create_system = 3
            entry.external_attr = 0o600 << 16
            with archive.open(entry, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, a, version=(1, 0), allow_pickle=False)
    return buf.getvalue()


def build(local):
    sources = {k: read_source(k, local) for k in SOURCES}
    inputs = {f"benchmarks/SCAN/{k}": raw.replace(b"\n", b"\r\n")
              for k, raw in sources.items() if not k.endswith(".tsv")}
    inputs["flat.npz"] = npz(training(sources["train_d20s.tsv"]))
    inputs["panel.npz"] = npz(evaluation(sources["test_d20s.tsv"]))
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, value in inputs.items():
            entry = ZipInfo(name, (2026, 12, 18, 17, 45, 8))
            entry.create_system = 3
            entry.external_attr = (0o100644 if name.endswith(".npz") else 0o600) << 16
            archive.writestr(entry, value, compress_type=ZIP_DEFLATED, compresslevel=6)
    result = buf.getvalue()
    if digest(result) != EXPECTED:
        raise ValueError(f"Rebuilt ZIP differs from the study ({digest(result)}). "
                         "Use the documented Python, zlib and NumPy versions.")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="offline folder with the six original files")
    p.add_argument("--output", type=Path, default=TARGET, help="destination ZIP")
    args = p.parse_args()
    path = args.output
    if path.exists():
        if digest(path.read_bytes()) != EXPECTED:
            p.error(f"Existing file differs. Move it or select another --output: {path}")
    else:
        result = build(args.source)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "archive"
            stage.write_bytes(result)
            stage.replace(path)
    print(f"Verified {path}  SHA-256 {EXPECTED}")


if __name__ == "__main__":
    main()
