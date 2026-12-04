import unittest
from research_topn import admits, insert, better, selection_value, selection_split, validate_topn, topn_checkpoint_name

class TopN(unittest.TestCase):
    def test_threshold(self):
        self.assertFalse(admits(.7999, [], 2, 80))
        self.assertTrue(admits(.8, [], 2, 80))
        self.assertTrue(admits(.3, [], 2, .3, "loss"))
        self.assertFalse(admits(.3001, [], 2, .3, "loss"))
        self.assertTrue(admits(1.5, [], 2, None, "loss"))
    def test_dice_full_and_tie(self):
        board=[{"epoch":1,"dice":.82},{"epoch":2,"dice":.81}]
        self.assertFalse(admits(.81,board,2,80))
        self.assertTrue(admits(.83,board,2,80))
        kept,removed=insert(board,{"epoch":3,"dice":.83},2)
        self.assertEqual([x["epoch"] for x in kept],[3,1])
        self.assertEqual(removed[0]["epoch"],2)
    def test_loss_full_and_tie(self):
        board=[{"epoch":1,"selection_metric":"loss","selection_value":.1},{"epoch":2,"selection_metric":"loss","selection_value":.2}]
        self.assertFalse(admits(.2,board,2,None,"loss"))
        self.assertFalse(admits(.21,board,2,None,"loss"))
        self.assertTrue(admits(.09,board,2,None,"loss"))
        kept,removed=insert(board,{"epoch":3,"selection_metric":"loss","selection_value":.09},2,"loss")
        self.assertEqual([x["epoch"] for x in kept],[3,1])
        self.assertEqual(removed[0]["epoch"],2)
        kept,_=insert([],{"epoch":3,"loss":.1},2,"loss")
        kept,_=insert(kept,{"epoch":1,"loss":.1},2,"loss")
        self.assertEqual([x["epoch"] for x in kept],[1,3])
    def test_best_direction_and_invalid(self):
        for mode in ("loss","dice"):
            self.assertTrue(better(.5,None,mode))
            self.assertFalse(better(.5,.5,mode))
            for value in (float("nan"),float("inf"),-1,None):
                self.assertFalse(better(value,None,mode))
                self.assertFalse(admits(value,[],2,None,mode))
        self.assertTrue(better(.3,.4,"loss"))
        self.assertTrue(better(.4,.3,"dice"))
        self.assertFalse(better(1.01,None,"dice"))
        for n,t,m in ((0,None,"loss"),(1,-1,"loss"),(1,101,"dice"),(1,float("nan"),"loss")):
            with self.assertRaises(ValueError):
                validate_topn(n,t,m)
        with self.assertRaises(ValueError):
            admits(.3,[{"selection_metric":"dice","selection_value":.8}],2,None,"loss")
    def test_sources(self):
        val={"loss":.2,"dice":.8,"author_global_dice":.9}
        self.assertEqual(selection_value("synapse","loss",.1,None),.1)
        self.assertEqual(selection_value("synapse","dice",.1,val),.8)
        for ds in ("isic17","isic18"):
            self.assertEqual(selection_value(ds,"loss",.1,val),.2)
            self.assertEqual(selection_value(ds,"dice",.1,val),.9)
        self.assertEqual(selection_split("synapse","dice"),"test_vol")
    def test_checkpoint_filename(self):
        self.assertEqual(topn_checkpoint_name(210, .8423, 18.45), "epoch_210_dice_84.23_hd95_18.45.pth")
        self.assertEqual(topn_checkpoint_name(1, .8, 0.0), "epoch_001_dice_80.00_hd95_0.00.pth")
        self.assertEqual(topn_checkpoint_name(300, .84326, 18.456), "epoch_300_dice_84.33_hd95_18.46.pth")
        for epoch, dice, hd95 in ((0,.8,1), (1,80,1), (1,.8,None), (1,.8,float("nan")), (1,.8,-1)):
            with self.assertRaises(ValueError):
                topn_checkpoint_name(epoch, dice, hd95)
