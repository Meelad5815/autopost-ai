"""Authenticated encryption for credentials stored per WordPress site.

SITE_SECRET_ENCRYPTION_KEY must be a long, random value in production.
Legacy unprefixed values are returned as plaintext for backward compatibility
and are upgraded to encrypted values the next time their site runs a job.
"""
import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import settings


_PREFIX = "enc:v1:"


def _fernet() -> Fernet:
    master_key = settings.site_secret_encryption_key or settings.jwt_secret_key
    if not master_key or master_key == "change-me":
        raise RuntimeError(
            "Configure SITE_SECRET_ENCRYPTION_KEY (or a strong JWT_SECRET_KEY) before saving site credentials."
        )
    derived_key = base64.urlsafe_b64encode(hashlib.sha256(master_key.encode("utf-8")).digest())
    return Fernet(derived_key)


def encrypt_secret(value: str) -> str:
    if not value:
        return ""
    if value.startswith(_PREFIX):
        # Avoid accidental double encryption.
        decrypt_secret(value)
        return value
    token = _fernet().encrypt(value.encode("utf-8")).decode("ascii")
    return _PREFIX + token


def is_encrypted_secret(value: str) -> bool:
    return bool(value) and value.startswith(_PREFIX)


def decrypt_secret(value: str) -> str:
    if not value or not is_encrypted_secret(value):
        return value or ""
    token = value[len(_PREFIX):]
    try:
        return _fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError, UnicodeError) as exc:
        raise RuntimeError("Stored site credential could not be decrypted; check SITE_SECRET_ENCRYPTION_KEY.") from exc
