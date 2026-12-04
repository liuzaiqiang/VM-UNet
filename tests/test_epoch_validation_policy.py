"""Static AST regression: every epoch evaluates once, before Best/TopN selection.
This test needs no PyTorch, Mamba, GPU or dataset.
"""
import ast
import unittest
from pathlib import Path

class EpochValidationPolicy(unittest.TestCase):
    def test_unconditional_single_evaluation_per_epoch(self):
        source = (Path(__file__).resolve().parents[1] / "research_run.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        loop = next(n for n in main.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch")
        def calls(node, name):
            return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name]
        evals = calls(loop, "evaluate")
        self.assertEqual(len(evals), 1)
        # The assignment must be a direct loop child, not nested in an if.
        ev = next(n for n in loop.body if isinstance(n, ast.Assign) and n.value is evals[0])
        self.assertEqual(ast.dump(ev.value), ast.dump(ast.parse("evaluate(model,vl,a,criterion,full=syn)", mode="eval").body))
        selected = next(n for n in loop.body if isinstance(n, ast.Assign) and calls(n, "selection_value"))
        candidate = next(n for n in loop.body if isinstance(n, ast.Assign) and calls(n, "admits"))
        best = next(n for n in loop.body if isinstance(n, ast.If) and calls(n.test, "better"))
        self.assertLess(loop.body.index(ev), loop.body.index(selected))
        self.assertLess(loop.body.index(selected), loop.body.index(candidate))
        self.assertLess(loop.body.index(candidate), loop.body.index(best))
        history = [n for n in loop.body if isinstance(n,ast.Expr) and calls(n,"row")
                   and any(isinstance(x,ast.Constant) and x.value=="validation_history.csv" for x in ast.walk(n))]
        self.assertEqual(len(history),1)
        self.assertNotIn("needs_evaluation", source)
        self.assertFalse(any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mod) and isinstance(n.left,ast.Name) and n.left.id=="epoch" for n in ast.walk(loop)))
