import unittest
from research_topn import evaluated_checkpoint_name

class OrganFilename(unittest.TestCase):
    def test_name(self):
        full=dict(cases=12,dice=.85,hd95=16.5,organ_dice=[.81,.82,.83,.84,.85,.86,.87,.88])
        self.assertEqual(evaluated_checkpoint_name(99,full), 'epoch_099_dice_85.00_hd95_16.50_Aorta81.00_GB82.00_KL83.00_KR84.00_Liver85.00_PC86.00_SP87.00_SM88.00.pth')
        self.assertTrue(evaluated_checkpoint_name(99,full,'last').startswith('last_epoch_099_'))
        full['cases']=11
        with self.assertRaises(ValueError): evaluated_checkpoint_name(99,full)
