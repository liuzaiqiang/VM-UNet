"""CPU-only data split, metrics selection, and optional tensor tests."""
import tempfile
import unittest
from pathlib import Path
from research_colondb import split_records, read_sample, scale_sizes, selection_value

class ColonDB(unittest.TestCase):
    def test_splits_and_sample(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,split in enumerate(("train","val","test")):
                (root/split/"images").mkdir(parents=True)
                (root/split/"masks").mkdir()
                image=np.full((13,19,3),20+i,dtype=np.uint8)
                mask=np.zeros((13,19),dtype=np.uint8); mask[2:6,4:9]=255
                Image.fromarray(image).save(root/split/"images"/f"case{i}.png")
                Image.fromarray(mask).save(root/split/"masks"/f"case{i}.png")
            records,meta=split_records(root)
            self.assertTrue(meta["independent_test"])
            for ids,pairs in records.values():
                x,y,im,gt=read_sample(pairs[0],32,True)
                self.assertEqual(x.shape,(3,32,32))
                self.assertEqual(y.shape,(1,32,32))
                self.assertEqual(gt.shape,(13,19))
                self.assertTrue(np.isin(y,[0,1]).all())
            (root/"test"/"masks"/"case2.png").unlink()
            with self.assertRaises(ValueError): split_records(root)
    def test_sizes_and_selection(self):
        self.assertEqual(scale_sizes(352,[.75,1,1.25]),[256,352,448])
        self.assertEqual(selection_value("colondb","dice",.1,{"dice":.7,"author_global_dice":.9}),.7)
        self.assertEqual(selection_value("colondb","loss",.1,{"loss":.4}),.4)
        with self.assertRaises(ValueError): scale_sizes(352,[0])
    def test_structure_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        from research_colondb import structure_loss
        logits=torch.randn(2,1,32,32,requires_grad=True)
        target=(torch.rand_like(logits)>.5).float()
        loss=structure_loss(logits,target); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_parser_defaults_and_checkpoint_restore(self):
        # Extract only pure configuration functions: no torch/model dependencies.
        import argparse, ast, json, os
        from research_colondb import PROTOCOL, scale_sizes
        from research_best import validate_best_dice_threshold
        from research_isic import author_isic_root
        from research_topn import validate_topn
        tree=ast.parse((Path(__file__).resolve().parents[1]/"research_run.py").read_text())
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("arg_parser","resolve")]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ns=dict(argparse=argparse,Path=Path,DATA_ROOT=root,PROJECT_ROOT=root,PRETRAINED_WEIGHT=root/"pretrain.pth",
                    json=json,os=os,COLON_PROTOCOL=PROTOCOL,scale_sizes=scale_sizes,
                    validate_best_dice_threshold=validate_best_dice_threshold,validate_topn=validate_topn,author_isic_root=author_isic_root)
            exec(compile(ast.Module(body=functions,type_ignores=[]),"<config>","exec"),ns)
            parse=lambda args:ns["resolve"](ns["arg_parser"]().parse_args(args))
            a=parse(["train","colondb","--pretrain","0"])
            self.assertEqual((a.batch_size,a.epochs,a.img_size,a.lr,a.weight_decay,a.selection_metric,a.best_dice_threshold),(16,200,352,.0001,.0001,"dice",0))
            self.assertEqual(a.colon_root,root/"polyp/target/ColonDB")
            a=parse(["train","colondb","--pretrain","0","--batch-size","2","--scale-rates","1","--colon-scheduler","cosine"])
            self.assertEqual((a.batch_size,a.scale_rates,a.colon_scheduler),(2,[1.0],"cosine"))
            checkpoint=root/"best.pth"; checkpoint.touch()
            saved=vars(a).copy()
            saved.update(protocol=PROTOCOL,colon_train_sha256="t",colon_val_sha256="v",colon_test_sha256="e")
            (root/"config.json").write_text(json.dumps(saved,default=str))
            b=parse(["test","colondb","--checkpoint",str(checkpoint)])
            self.assertEqual((b.batch_size,b.scale_rates,b.colon_scheduler),(2,[1.0],"cosine"))
            self.assertEqual(b.saved_split_hashes["colon_test_sha256"],"e")
            for ds,sz,tmax in (("synapse",224,100),("isic17",256,50),("isic18",256,50)):
                original=parse(["train",ds,"--pretrain","0"])
                self.assertEqual((original.batch_size,original.epochs,original.img_size,original.t_max,original.lr),(32,300,sz,tmax,.001))
