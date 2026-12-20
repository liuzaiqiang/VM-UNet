"""Protected baseline only. Deliberate architecture research branches must update this guard transparently."""
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
LOCKED = {
    "models/vmunet/vmamba.py": "c3c98c97a4cc1c0b6fde8feb30b883d21c2d22a8d62cc2c998fef9c41f6b4637",
    "models/vmunet/vmunet.py": "cac00660c71e43b20dd8ee29b51b3a4b2776a5ffb33409a60a01c96507623187",
    "research_topn.py": "5c48d95e18dc793e55d3787aba08b6a6fcdba30700bfd3ee482eafc78696021a",
}

class BaselineIntegrity(unittest.TestCase):
    def test_protected_sources(self):
        for name,expected in LOCKED.items():
            with self.subTest(name=name):
                # Normalize CRLF only; retain all other source bytes.
                actual=hashlib.sha256((ROOT/name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                self.assertEqual(actual,expected,"Protected baseline changed: "+name)
