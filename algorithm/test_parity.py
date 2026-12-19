"""Check the editable implementation against the frozen study and saved fits.

Run python algorithm/test_parity.py from the repository root. The two tests
that need reconstructed external datasets skip until runtime/data.zip exists.
"""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runtime" / "data.zip"
sys.path.insert(0, str(ROOT))

from algorithm import deepskill as ds
from runtime import graph
from runtime.lists import data, nets
from runtime.scan import panel


class GraphParity(unittest.TestCase):
    seed = 210004

    def test_teacher_and_schedules(self):
        teacher = ds.GraphTeacher(self.seed)
        _, streams, details, panels = graph.tasks.make(self.seed)
        np.testing.assert_array_equal(teacher.test(), panels["test"])
        for access, schedule in [("guided", s) for s in graph.SCHEDULES] + [("known", "inferred")]:
            with self.subTest(access=access, schedule=schedule):
                plan = ds.study_plan(teacher, access, schedule)
                expected = details["curricula"][access]
                self.assertEqual(plan.offers, expected["offers"])
                self.assertEqual(
                    [p.tolist() for p in plan.pools],
                    expected["pools"][schedule.removesuffix("_ordered")],
                )
                np.testing.assert_array_equal(plan.batches, streams[access, schedule])

    def test_mask_and_updates(self):
        # Compare the same CPU condition on both sides of the warm-up boundary.
        teacher = ds.GraphTeacher(self.seed)
        plan = ds.study_plan(teacher)
        plan = replace(plan, batches=plan.batches[: plan.warmup + 14])
        cells = [("guided", "inferred")]
        frozen = graph.Router(self.seed, cells, teacher.positions)
        opt = torch.optim.AdamW(frozen.parameters(), lr=graph.RATE, weight_decay=0.01, foreach=False)
        for i, rows in enumerate(torch.from_numpy(plan.batches)):
            if i == plan.warmup:
                frozen.restrict(cells, plan.offers)
            graph.update(frozen, opt, rows[None])
        model = ds.DeepSkill(self.seed)
        ds.fit_graph(model, plan)
        torch.testing.assert_close(model.allowed, frozen.allowed[0])
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, getattr(frozen, name)[0], rtol=1e-5, atol=1e-6)

    def test_archived_predictions(self):
        path = ROOT / "results" / "graph.npz"
        test = ds.GraphTeacher(self.seed).test()
        model = ds.load_graph(path, self.seed, "guided")
        predictions = ds.predict_graph(model, test[:, :-1])
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(predictions, archive[f"{self.seed}_guided_inferred_test"])


class ListParity(unittest.TestCase):
    @torch.no_grad()
    def test_local_rules(self):
        rng = torch.Generator().manual_seed(42)
        ranks = torch.randperm(10, generator=rng)
        op = torch.arange(4).repeat(8)
        for cls, name in (
            (ds.DeepSkillP, "legacy_infer"),
            (ds.DeepSkillC, "compact_infer"),
            (ds.DeepSkillF, "tree"),
        ):
            model, reference = cls(seed=110001), nets.make(name, 110001)
            with self.subTest(model=name):
                torch.testing.assert_close(model.state_dict(), reference.state_dict())
                if name != "tree":
                    torch.testing.assert_close(model.law(), reference.law())
                for n in range(2, 6):
                    x = torch.randint(10, (len(op), n), generator=rng)
                    torch.testing.assert_close(model(op, x, ranks), reference(op, x, ranks))

    @torch.no_grad()
    def test_repeated_nines(self):
        # This fitted model fails a wider minimum call despite perfect binary calls.
        path = ROOT / "analysis" / "proofs" / "trees.npz"
        model, ranks, digits, ops = ds.load_compact(path, 110025, "mixed", 453)
        minimum = int(ops[1])
        tree = (minimum,) + (int(digits[9]),) * 5
        self.assertEqual(model.evaluate_tree(tree, ranks), digits[8])
        self.assertEqual(model.evaluate_tree(tree, ranks, hard=True), digits[9])

    @unittest.skipUnless(DATA.is_file(), "Prepare the original ListOps data to check schedules")
    def test_curriculum_and_rank_recovery(self):
        seed = 110001
        by_width, _, _ = data.stream(DATA, seed)
        for schedule in ("early", "mixed", "late"):
            with self.subTest(schedule=schedule):
                expected, _ = data.schedule(by_width, seed, schedule)
                actual, steps = ds.list_curriculum(by_width, seed, schedule, replay=160)
                self.assertEqual(steps, len(expected))
                expected.extend(data.replay(by_width, seed))
                self.assertEqual(len(actual), len(expected))
                for left, right in zip(actual, expected):
                    np.testing.assert_array_equal(left, right)
                step, (_, ranks) = data.evidence(expected)
                fit = ds.fit_lists(
                    ds.DeepSkillC(seed=seed), by_width, seed=seed, schedule=schedule, replay=0
                )
                self.assertEqual(fit.recovered_at, step)
                np.testing.assert_array_equal(fit.ranks.cpu().numpy(), ranks)


class ScanParity(unittest.TestCase):
    def test_matched_batches(self):
        batches = ds.scan_schedule(range(3072), range(3072, 3328), range(3328, 4096))
        early, mixed = batches["early"], batches["mixed"]
        self.assertEqual(early.shape, (64, 64))
        np.testing.assert_array_equal(np.sort(early.ravel()), np.arange(4096))
        np.testing.assert_array_equal(np.sort(early[:8, :32].ravel()), np.arange(3072, 3328))
        self.assertCountEqual(map(tuple, early), map(tuple, mixed))
        np.testing.assert_array_equal(early[48:], mixed[48:])
        self.assertFalse(np.array_equal(early[:48], mixed[:48]))

    def test_initial_distributions(self):
        slot_mod = np.repeat(np.arange(7), [1, 2, 2, 3, 3, 8, 8])
        for name, ref in (("shared", "shared"), ("local", "local"), ("residual", "adaptive")):
            with self.subTest(variant=name):
                model = ds.DeepSkillL(slot_mod, variant=name, seed=310001)
                frozen = panel.Lexical(ref, 310001, slot_mod)
                torch.testing.assert_close(model(), frozen(), rtol=0, atol=0)

    @unittest.skipUnless(DATA.is_file(), "Prepare runtime/data.zip for the full SCAN comparison")
    def test_residual_mixed(self):
        from tempfile import TemporaryDirectory

        seed = 310001
        z = panel.world(seed, DATA)
        batches = np.searchsorted(z["ids"], z["schedules"]["mixed"])
        model = ds.DeepSkillL(z["slot_mod"], variant="residual", seed=seed)
        losses = ds.fit_scan(model, z["a"], z["b"], batches)
        with TemporaryDirectory() as folder:
            panel.run(seed, "cpu", folder, DATA)
            with np.load(Path(folder) / "scan_rows.npz", allow_pickle=False) as result:
                np.testing.assert_array_equal(losses, result["adaptive_mixed_loss"])
                expected = panel.decode(result["adaptive_mixed_decision"], z["c"])
                np.testing.assert_array_equal(model.predict(z["c"]), expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
