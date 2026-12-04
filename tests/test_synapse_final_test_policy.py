"""Static regression: Synapse returns before the ISIC automatic final test."""
import ast
import unittest
from pathlib import Path

class FinalTestPolicy(unittest.TestCase):
    def test_synapse_returns_before_best_reload_and_final_evaluation(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "research_run.py").read_text(encoding="utf-8"))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        gate = next(i for i,n in enumerate(main.body) if isinstance(n,ast.If)
                    and ast.dump(n.test)==ast.dump(ast.parse('a.dataset == "synapse"',mode="eval").body)
                    and any(isinstance(c,ast.Return) for c in n.body))
        last = next(i for i,n in enumerate(main.body) if isinstance(n,ast.If)
                    and ast.dump(n.test)==ast.dump(ast.parse("a.save_last == 1",mode="eval").body))
        reload = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Expr)
                      and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
                      and n.value.func.attr=="load_state_dict"
                      and any(isinstance(c,ast.Constant) and c.value=="best.pth" for c in ast.walk(n)))
        final = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Expr)
                     and any(isinstance(c,ast.Constant) and c.value=="FINAL %s" for c in ast.walk(n)))
        self.assertLess(last,gate)
        self.assertLess(gate,reload)
        self.assertLess(reload,final)

if __name__ == "__main__":
    unittest.main()
