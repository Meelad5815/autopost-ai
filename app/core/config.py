import os

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    app_name: str = 'Autopost SaaS Platform'
    environment: str = 'development'
    debug: bool = False

    database_url: str = 'sqlite:///./saas.db'
    jwt_secret_key: str = 'change-me'
    jwt_algorithm: str = 'HS256'
    jwt_expire_minutes: int = 60 * 24
    jwt_refresh_expire_minutes: int = 60 * 24 * 30
    site_secret_encryption_key: str = ''
    first_setup_token: str = ''
    google_client_id: str = ''
    google_client_secret: str = ''
    auth_frontend_success_url: str = ''
    auth_base_url: str = ''
    password_reset_expire_minutes: int = 30
    email_verify_expire_minutes: int = 60 * 24

    worker_poll_seconds: int = 15

    stripe_secret_key: str = ''
    stripe_webhook_secret: str = ''

    # Plan limits per month
    free_posts_limit: int = 10
    pro_posts_limit: int = 200
    agency_posts_limit: int = 2000

    @model_validator(mode='after')
    def validate_production_security(self):
        if self.environment.strip().lower() in {'production', 'prod'}:
            if len(self.jwt_secret_key) < 32 or self.jwt_secret_key == 'change-me':
                raise ValueError('Production requires a strong JWT_SECRET_KEY (at least 32 characters).')
            if self.debug:
                raise ValueError('DEBUG must be false in production.')
            if len(self.site_secret_encryption_key) < 32:
                raise ValueError('Production requires SITE_SECRET_ENCRYPTION_KEY (at least 32 characters).')
            if len(self.first_setup_token) < 32:
                raise ValueError('Production requires FIRST_SETUP_TOKEN (at least 32 characters).')
        return self


def _resolve_database_url() -> str:
    explicit = os.getenv("DATABASE_URL", "").strip()
    is_serverless = any(
        os.getenv(k, "").strip()
        for k in ["VERCEL", "VERCEL_ENV", "AWS_REGION", "NOW_REGION"]
    )
    if explicit:
        # In serverless runtimes, relative sqlite paths are read-only.
        if is_serverless and explicit.startswith("sqlite:///./"):
            return "sqlite:////tmp/saas.db"
        return explicit
    if is_serverless:
        return "sqlite:////tmp/saas.db"
    return "sqlite:///./saas.db"


settings = Settings(database_url=_resolve_database_url())
