import tempfile
import unittest
from pathlib import Path
from research_isic import load_author_pairs, assert_disjoint, pair_digest, author_isic_root

class AuthorISIC(unittest.TestCase):
    def test_pairs_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split,key in (("train","a"),("val","b")):
                for folder in ("images","masks"):
                    p=root/split/folder
                    p.mkdir(parents=True)
                    (p/(key+("_segmentation" if folder=="masks" else "")+".png")).write_bytes(b"example")
            tr,tp=load_author_pairs(root,"train")
            va,vp=load_author_pairs(root,"val")
            self.assertEqual((tr,va),(["a"],["b"]))
            assert_disjoint(tr,va)
            first=pair_digest(va,vp)
            vp[0][1].write_bytes(b"changed")
            self.assertNotEqual(first,pair_digest(va,vp))
            with self.assertRaises(ValueError): load_author_pairs(root,"test")
            (root/"test").mkdir()
            with self.assertRaises(ValueError): load_author_pairs(root,"train")
    def test_overlap_and_default(self):
        with self.assertRaises(ValueError): assert_disjoint(["a"],["a"])
        self.assertEqual(author_isic_root(Path("/data"),"isic17"),Path("/data/isic/vmunet/ISIC2017"))

    def test_author_directory_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            short=root/"isic17"; short.mkdir()
            self.assertEqual(author_isic_root(root,"isic17"),short)
            long=root/"isic2017"; long.mkdir()
            with self.assertRaises(ValueError): author_isic_root(root,"isic17")
            canonical=root/"isic/vmunet/ISIC2017"; canonical.mkdir(parents=True)
            self.assertEqual(author_isic_root(root,"isic17"),canonical)
