"""CPU-only policy and AST regression tests; no GPU or model imports."""
import ast
import unittest
from pathlib import Path

from research_best import best_dice_eligible, validate_best_dice_threshold
from research_topn import better, admits


class BestDiceThreshold(unittest.TestCase):
    def test_strict_percentage_gate(self):
        for value in (0, .70, .749999, .75):
            self.assertFalse(best_dice_eligible(value, "dice", 75))
        self.assertTrue(best_dice_eligible(.750001, "dice", 75))
        self.assertTrue(best_dice_eligible(.784901, "dice", 75))
        self.assertFalse(best_dice_eligible(1, "dice", 100))
        self.assertTrue(best_dice_eligible(0, "dice", 0))
        self.assertTrue(best_dice_eligible(.72, "dice", 70))
        for value in (None, -1, 1.01, float("nan"), float("inf")):
            self.assertFalse(best_dice_eligible(value, "dice", 0))

    def test_invalid_threshold_and_loss(self):
        for value in (-1, 101, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_best_dice_threshold(value)
        self.assertTrue(best_dice_eligible(.9, "loss", 75))

    def test_history_and_topn_independence(self):
        best = None
        saved = []
        for epoch, value in enumerate([.65, .74, .75, .76, .755, .78, .78, .77], 1):
            if better(value, best, "dice"):
                best = value
                if best_dice_eligible(value, "dice", 75):
                    saved.append(epoch)
        self.assertEqual(best, .78)
        self.assertEqual(saved, [4, 6])
        self.assertFalse(admits(.78, [], 5, 80))
        self.assertTrue(admits(.72, [], 5, 70))
        self.assertFalse(best_dice_eligible(.72, "dice", 75))

    def test_training_integration(self):
        source = (Path(__file__).resolve().parents[1] / "research_run.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        loop = next(n for n in main.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch")
        update = next(n for n in loop.body if isinstance(n, ast.If) and isinstance(n.test, ast.Call)
                      and isinstance(n.test.func, ast.Name) and n.test.func.id == "better")
        gate = next(n for n in update.body if isinstance(n, ast.If))
        self.assertEqual(ast.unparse(gate.test) if hasattr(ast, "unparse") else ast.dump(gate.test),
                         "best_dice_eligible(select, mode, a.best_dice_threshold)" if hasattr(ast, "unparse")
                         else ast.dump(ast.parse("best_dice_eligible(select,mode,a.best_dice_threshold)", mode="eval").body))
        self.assertTrue(any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "best" for t in n.targets)
                            for n in update.body[:update.body.index(gate)]))
        self.assertTrue(any(isinstance(n, ast.Constant) and n.value == "best.pth" for n in ast.walk(gate)))
        self.assertIn('run/"best_observed.json"', source)
        candidate = next(n for n in loop.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "candidate" for t in n.targets))
        self.assertNotIn("best_dice_threshold", ast.dump(candidate))
        self.assertIn("if not best_saved:", source)


if __name__ == "__main__":
    unittest.main()
