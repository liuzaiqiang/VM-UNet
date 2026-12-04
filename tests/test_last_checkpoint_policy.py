"""Static regression for final-only last.pth policy; does not require CUDA."""
import ast
import unittest
from pathlib import Path

class LastCheckpointPolicy(unittest.TestCase):
    def test_last_saved_once_after_epoch_loop_before_best_reload(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/"research_run.py").read_text(encoding="utf-8"))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        def last_save(node):
            return [n for n in ast.walk(node) if isinstance(n,ast.Call)
                    and isinstance(n.func,ast.Name) and n.func.id=="save_state"
                    and any(isinstance(c,ast.Constant) and c.value=="last.pth" for c in ast.walk(n))]
        self.assertEqual(len(last_save(main)),1)
        epoch_index=next(i for i,n in enumerate(main.body) if isinstance(n,ast.For)
                         and isinstance(n.target,ast.Name) and n.target.id=="epoch")
        self.assertFalse(last_save(main.body[epoch_index]))
        last_index=next(i for i,n in enumerate(main.body) if last_save(n))
        self.assertGreater(last_index,epoch_index)
        gate=main.body[last_index]
        self.assertIsInstance(gate,ast.If)
        self.assertEqual(ast.dump(gate.test),ast.dump(ast.parse("a.save_last == 1",mode="eval").body))
        reload_index=next(i for i,n in enumerate(main.body)
                          if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                          and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=="load_state_dict"
                          and any(isinstance(c,ast.Constant) and c.value=="best.pth" for c in ast.walk(n)))
        self.assertLess(last_index,reload_index)

if __name__=="__main__":
    unittest.main()
