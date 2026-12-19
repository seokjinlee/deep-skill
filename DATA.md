# Rebuilding the study inputs

Run `python tools/prepare_data.py` from the repository root. The script fetches six files at fixed Git commits, verifies SHA-256 after newline normalization, and writes `runtime/data.zip`. An existing valid archive is reused offline. The study's archive hash is `f9a3540a035e2e6f37479a502ea9e515689d62bbf98de6eacd0bbacc2e634f6e`.

| Source | Files and use |
|---|---|
| [Nangia and Bowman, ListOps (2018)](https://aclanthology.org/N18-4013/) | The [d20s release](https://github.com/nyu-mll/spinn/tree/1e2805c7b0b327db5d9d78e9b7792ad31678edfa/python/spinn/data/listops) supplies `train_d20s.tsv` and `test_d20s.tsv`. The builder keeps 18,609 single-operator training examples and compiles the 10,000 test trees with matched edits where possible. The primary deep edit triples are generated separately for each seed. |
| [Lake and Baroni, SCAN (2018)](https://proceedings.mlr.press/v80/lake18a.html) | The [length split](https://github.com/brendenlake/SCAN/tree/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/length_split) supplies `tasks_train_length.txt` and `tasks_test_length.txt`. The builder also retains the [source README](https://github.com/brendenlake/SCAN/blob/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/README.md) and [LICENSE](https://github.com/brendenlake/SCAN/blob/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/LICENSE). Training and evaluation use a custom exception task derived from these commands. |

The branching task is generated locally from seeds. No external data are needed to define its teachers.

For offline preparation put all six original files in one directory, using their basenames, and run `python tools/prepare_data.py --source PATH_TO_DIRECTORY`. The two SCAN metadata files must be named `README.md` and `LICENSE`. Preserve case. The byte-identical rebuild was tested on Python 3.12.16 (NumPy 2.3.5, zlib 1.4) and Python 3.13.5 (NumPy 2.2.4, zlib 1.3.1).

Upstream notices remain with their respective projects. The [NYU release](https://github.com/nyu-mll/spinn/blob/1e2805c7b0b327db5d9d78e9b7792ad31678edfa/LICENSE.txt) contains an MIT software notice. SCAN includes a three-clause BSD notice for CommAI-env. The public repository omits the original benchmark files and the compiled archive.
