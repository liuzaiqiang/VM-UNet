"""CPU-only report and original foreground protocol regression checks."""
import ast
import unittest
from pathlib import Path
from research_synapse_report import metric_means, format_metrics


class SynapseReport(unittest.TestCase):
    def test_means_and_missing(self):
        a = dict(dice=.8, hd95=10., iou=.7, assd_grid=2.)
        b = dict(dice=0., hd95=0., iou=0., assd_grid=None)
        self.assertEqual(metric_means([a,b]), dict(dice=.4,hd95=5.,iou=.35,assd_grid=2.))
        self.assertIsNone(metric_means([b])["assd_grid"])
        self.assertIn("dice_percent=80.0000%", format_metrics(a))
        self.assertIn("assd_grid=N/A", format_metrics(b))

    def test_standalone_only_and_foreground_exclusion(self):
        source = (Path(__file__).resolve().parents[1]/"research_run.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn('detailed = a.dataset=="synapse" and full and output is not None and a.mode in ("test","val")',source)
        self.assertIn('if c != 0:\n                    case.append(d)',source)
        self.assertIn('if c != 0:\n                        hd.append(h)',source)
        self.assertIn('if output and c != 0:',source)
        for marker in ("SYNAPSE_CASE_CLASS", "SYNAPSE_CASE_METRICS", "SYNAPSE_CLASS_MEAN", "SYNAPSE_TEST_SUMMARY"):
            self.assertIn(marker,source)


if __name__ == "__main__":
    unittest.main()
