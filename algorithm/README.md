# DeepSkill

[deepskill.py](deepskill.py) contains the models, curriculum builders, training loops and decoders. Copy that file to use the Python API or run the graph experiment on its own. The ListOps and SCAN study commands also use the repository's data and scoring code.

## Run a complete graph fit

Use Python 3.12 or 3.13. From the repository root, run

```sh
python -m pip install -r requirements.txt
python algorithm/deepskill.py
```

The standalone equivalent is `python deepskill.py` with NumPy and PyTorch installed. The default run generates teacher 210004 locally, trains for 960 updates on CPU and scores 4,096 examples with held-out paths. This is the paper's worked example. A single teacher cannot establish the average curriculum effect.

## Which model should I use?

| Python class | Long name | Paper name | Original identifier |
|---|---|---|---|
| `DeepSkill` | DeepSkill | Skill Router (COC-R) | `graph.Router` |
| `DeepSkillC` | DeepSkillCompact | Quantile Mixer | `compact_*` |
| `DeepSkillP` | DeepSkillPair | Pair Mixer | `legacy_*` |
| `DeepSkillF` | DeepSkillFold | Tree Fold baseline | `tree` |
| `DeepSkillL` | DeepSkillLexicon | Residual lexicon and controls | `adaptive`, `shared`, `local` |

Each long name is also importable. The graph, tree and command tasks have different inputs and separately fitted parameters. DeepSkillC compresses the tree reducer by sharing quantile choices across widths and storing each unordered pair once. It cannot load graph weights.

## Study the architecture and curriculum together

In **DeepSkill**, a task reads two learned mixtures of earlier tasks. A cue selects between them. A learned transition then combines the resulting state with the current symbol. The state predicts the answer and can feed later tasks.

The controller uses the first 96 batches to eliminate cue positions and parent pairs inconsistent with the observed labels. It traces possible parents backwards from the target to select practice tasks. The guided model masks eliminated cue positions after warm-up, retaining the weights and optimiser state. The hidden model keeps all positions available. Both train on the same examples.

```python
import torch
from algorithm.deepskill import DeepSkill, GraphTeacher, study_plan, fit_graph, predict_graph

torch.set_num_threads(1)
teacher = GraphTeacher(seed=210004)
plan = study_plan(teacher, schedule="inferred")
test = teacher.test()
for access in ("guided", "hidden"):
    model = DeepSkill(seed=teacher.seed)
    losses = fit_graph(model, plan, access=access)
    pred = predict_graph(model, test[:, :-1])
    print(access, len(losses), (pred == test[:, -1]).mean())
```

Repeat with `schedule="permuted"` to compare the guided-minus-hidden accuracy gap under the two practice sets. For each teacher the paper subtracts the permuted gap from the inferred gap. Use `graph --help` for ordered practice and the privileged controls. Only `known` supplies true cue positions. Only `oracle` and `remote` use the teacher's ancestry to select sources.

**Adapt to another graph.** Construct a `GraphSpec` and pass it to both `DeepSkill` and `graph_curriculum(sample, spec=spec, ...)`. The callback `sample(task_ids, stream)` returns an integer matrix in the requested order. A row contains a task ID, one input symbol per stage, one packed cue mask per stage and the answer. The root mask is unused. The task ID is `stage * width + slot`, starting at zero. The final slot is the target. The controller assumes deterministic labels, adjacent stages and one common cue position per non-root stage. Inspect `plan.pools` and `plan.offers` to see the inferred sources and cue positions. Call `model(features, return_states=True)` on a tensor without the answer column to inspect every intermediate distribution.

## Run the benchmark variants

Prepare the external inputs once using the [data instructions](../DATA.md). The commands below train one condition each.

```sh
python tools/prepare_data.py
python algorithm/deepskill.py lists --model DeepSkillC --schedule early
python algorithm/deepskill.py lists --model DeepSkillP --schedule mixed --access supplied
python algorithm/deepskill.py lists --model DeepSkillF --schedule late
python algorithm/deepskill.py lists --model DeepSkillC --seed 110025 --schedule mixed --replay 160
python algorithm/deepskill.py scan --variant residual --schedule mixed
```

- **Parsed ListOps.** `fit_lists` takes a dictionary keyed by width 2 through 5. Each row contains an ID, answer, operator and encoded digits. The learner sees flat examples. Binary comparisons can reveal the digit order, which the two mixers use on wider lists. The default is 293 updates. Pass `--replay 160` on the command line or `replay=160` in Python for the second endpoint. The score is the fraction of 384 supplied tree triples for which all three answers are correct.
- **SCAN derivative.** `fit_scan` takes aligned matrices of slot and action IDs padded with −1, plus batches of row indices. `scan_schedule` builds paired early and mixed batches for new data. The CLI uses the exact row IDs from the study's grammar and sampling procedure. The paired score requires both transfer and exception commands to be correct in the changed contexts.

## Inspect a checkpoint without training

```python
import numpy as np
from algorithm.deepskill import load_compact, load_graph

router = load_graph("results/graph.npz", seed=210004, access="guided")
model, ranks, digits, ops = load_compact("analysis/proofs/trees.npz", 110025, "mixed", 453)
minimum = int(ops[1])  # Original operator order is MAX, MIN, MED, SUM.
tree = (minimum,) + (int(digits[9]),) * 5
for hard in (False, True):
    answer = model.evaluate_tree(tree, ranks, hard=hard)
    print(hard, np.argsort(digits)[answer])  # Soft gives 8. Hard gives 9.
```

The soft decoder rounds at tree nodes. The hard decoder also commits to one route and one digit at every binary lookup inside a fold. Only the soft decoder was used for the main comparison.

## Check reproducibility

Run `python algorithm/test_parity.py` from the repository root. Seven tests work offline with the distributed files. Preparing the external data enables two more. They check training streams, the graph mask and parameter updates, saved predictions, local rules, order recovery, the repeated-digit example and the SCAN fit.

Use the [original study runner](../README.md#reproduce-the-experiment) for all 1,360 fits, including GRU and DeltaProduct competitors, verification and paired statistics. This folder is for changing one condition at a time. Hardware and numerical precision can affect a fresh fit. The published results and checkpoint files retain their original identifiers.
