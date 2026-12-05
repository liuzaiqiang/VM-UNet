"""CPU-only AST checks for optional timing and resource diagnostics."""
import ast
import unittest
from pathlib import Path


class CompactLoggingPolicy(unittest.TestCase):
    def test_optional_diagnostics_and_single_synapse_eval_log(self):
        source = (Path(__file__).resolve().parents[1] / "research_run.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        evaluate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate")
        self.assertNotIn("reset_peak_memory_stats", source)
        self.assertNotIn("max_memory_allocated", source)
        self.assertNotIn("peak_mib", source)
        self.assertNotIn("peak=%.1f MiB", source)
        self.assertIn('os.environ.get("BATCH_LOG_INTERVAL","0")', source)
        self.assertIn('os.environ.get("CASE_LOG_ENABLED","0" if a.mode=="train" else "1")', source)
        self.assertIn("trace_batch=batch_log_interval>0 and i%batch_log_interval==0", source)
        for node, marker, guard in [
            (main, "TRAIN_BATCH_START", "trace_batch"),
            (main, "TRAIN_BATCH_DONE", "trace_batch"),
            (evaluate, "SYNAPSE_CASE_START", "a.case_log_enabled"),
            (evaluate, "SYNAPSE_CASE_DONE", "a.case_log_enabled"),
            (evaluate, "SYNAPSE_DISTANCE_START", "a.case_log_enabled"),
            (main, "EVAL epoch=", "not syn"),
        ]:
            guarded = [n for n in ast.walk(node) if isinstance(n, ast.If)
                       and ast.dump(n.test) == ast.dump(ast.parse(guard, mode="eval").body)]
            self.assertTrue(any(isinstance(c, ast.Constant) and isinstance(c.value, str)
                                and c.value.startswith(marker)
                                for n in guarded for stmt in n.body for c in ast.walk(stmt)), marker)
        for name in ("batch_start", "case_start"):
            node = main if name == "batch_start" else evaluate
            guard = "trace_batch" if name == "batch_start" else "a.case_log_enabled"
            assignments = [n for n in ast.walk(node) if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
            self.assertEqual(len(assignments), 1)
            self.assertTrue(any(assignments[0] in n.body for n in ast.walk(node)
                                if isinstance(n, ast.If)
                                and ast.dump(n.test) == ast.dump(ast.parse(guard, mode="eval").body)))


if __name__ == "__main__":
    unittest.main()
