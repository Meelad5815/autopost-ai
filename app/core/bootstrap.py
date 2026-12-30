"""Validation helpers for the one-time administrator bootstrap."""
import hmac


def is_valid_first_setup_token(supplied: str, configured: str) -> bool:
    """Compare bootstrap tokens without leaking timing information."""
    return bool(supplied and configured) and hmac.compare_digest(supplied, configured)
