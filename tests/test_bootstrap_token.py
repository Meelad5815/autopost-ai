import unittest

from app.core.bootstrap import is_valid_first_setup_token


class FirstSetupTokenTests(unittest.TestCase):
    def test_matching_token_is_accepted(self):
        self.assertTrue(is_valid_first_setup_token("long-secret-token", "long-secret-token"))

    def test_mismatched_token_is_rejected(self):
        self.assertFalse(is_valid_first_setup_token("wrong-token", "long-secret-token"))

    def test_empty_or_unconfigured_token_is_rejected(self):
        self.assertFalse(is_valid_first_setup_token("", "configured-token"))
        self.assertFalse(is_valid_first_setup_token("provided-token", ""))


if __name__ == "__main__":
    unittest.main()
