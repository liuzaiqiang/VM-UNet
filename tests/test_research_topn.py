import unittest
from research_topn import admits, insert

class TopN(unittest.TestCase):
    def test_threshold(self):
        self.assertFalse(admits(.7999, [], 2, 80))
        self.assertTrue(admits(.8, [], 2, 80))
    def test_strict_full_and_earlier_tie(self):
        board=[{"epoch":1,"dice":.82},{"epoch":2,"dice":.81}]
        self.assertFalse(admits(.81,board,2,80))
        self.assertTrue(admits(.83,board,2,80))
        kept, removed=insert(board,{"epoch":3,"dice":.83},2)
        self.assertEqual([x["epoch"] for x in kept],[3,1])
        self.assertEqual(removed[0]["epoch"],2)
