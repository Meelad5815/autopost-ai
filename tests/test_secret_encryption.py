import unittest
from unittest.mock import patch

from app.core.config import settings
from app.core.secrets import decrypt_secret, encrypt_secret, is_encrypted_secret


class SiteSecretEncryptionTests(unittest.TestCase):
    def setUp(self):
        self.key = "test-only-encryption-key-with-more-than-32-chars"
        self.patch = patch.object(settings, "site_secret_encryption_key", self.key)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_secret_round_trip(self):
        original = "wp-app-password-1234"
        encrypted = encrypt_secret(original)
        self.assertTrue(is_encrypted_secret(encrypted))
        self.assertNotIn(original, encrypted)
        self.assertEqual(decrypt_secret(encrypted), original)

    def test_empty_secret_remains_empty(self):
        self.assertEqual(encrypt_secret(""), "")
        self.assertEqual(decrypt_secret(""), "")

    def test_legacy_plaintext_is_readable_for_upgrade(self):
        legacy = "legacy-plaintext-secret"
        self.assertFalse(is_encrypted_secret(legacy))
        self.assertEqual(decrypt_secret(legacy), legacy)

    def test_encrypted_value_requires_correct_key(self):
        encrypted = encrypt_secret("sensitive")
        with patch.object(settings, "site_secret_encryption_key", "different-key-with-more-than-32-chars"):
            with self.assertRaisesRegex(RuntimeError, "could not be decrypted"):
                decrypt_secret(encrypted)


if __name__ == "__main__":
    unittest.main()
