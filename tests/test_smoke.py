import unittest

from pyfocal import __version__


class SmokeTests(unittest.TestCase):
    def test_version_present(self) -> None:
        self.assertIsInstance(__version__, str)
        self.assertTrue(__version__)
