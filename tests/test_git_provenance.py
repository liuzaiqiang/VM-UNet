import logging
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_provenance import get_git_commit


class GitProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.log = logging.getLogger("test.provenance")

    def test_copy_without_git(self):
        with patch("research_provenance.subprocess.check_output") as call:
            with self.assertLogs(self.log, level="WARNING"):
                self.assertEqual(get_git_commit(self.root, self.log), "unknown")
            call.assert_not_called()

    def test_clone_and_worktree(self):
        for kind in ("directory", "file"):
            with self.subTest(kind=kind):
                marker = self.root / ".git"
                if kind == "directory":
                    marker.mkdir()
                else:
                    marker.write_text("gitdir: /example/worktree")
                with patch("research_provenance.subprocess.check_output", return_value="a"*40+"\n") as call:
                    self.assertEqual(get_git_commit(self.root, self.log), "a"*40)
                    self.assertEqual(call.call_args[0][0], ["git", "-C", str(self.root.resolve()), "rev-parse", "--verify", "HEAD"])
                if kind == "directory":
                    marker.rmdir()
                else:
                    marker.unlink()

    def test_git_failure_is_nonfatal(self):
        (self.root / ".git").mkdir()
        for error in (FileNotFoundError("git"), PermissionError("git"), subprocess.CalledProcessError(128, "git"), subprocess.TimeoutExpired("git", 5)):
            with self.subTest(error=error):
                with patch("research_provenance.subprocess.check_output", side_effect=error):
                    with self.assertLogs(self.log, level="WARNING"):
                        self.assertEqual(get_git_commit(self.root, self.log), "unknown")

    def test_invalid_output_is_nonfatal(self):
        (self.root / ".git").mkdir()
        with patch("research_provenance.subprocess.check_output", return_value="HEAD\n"):
            with self.assertLogs(self.log, level="WARNING"):
                self.assertEqual(get_git_commit(self.root, self.log), "unknown")


if __name__ == "__main__":
    unittest.main()
