"""Tests for check_main_version.py."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_main_version as cmv  # noqa: E402


class CheckMainVersion(unittest.TestCase):
    def test_final_passes(self):
        self.assertEqual(cmv.main(["--version", "0.3.0"]), 0)

    def test_prereleases_fail(self):
        for v in ("0.3.0a1", "0.3.0b2", "0.3.0rc1"):
            self.assertEqual(cmv.main(["--version", v]), 1, v)

    def test_dev_post_not_final(self):
        for v in ("0.3.0.dev1", "0.3.0.post1", "0.3.0rc1.dev2"):
            self.assertEqual(cmv.main(["--version", v]), 1, v)

    def test_reads_package_version(self):
        self.assertTrue(cmv.read_version())


if __name__ == "__main__":
    unittest.main()
