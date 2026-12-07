"""Deployment settings of the API, from the environment or a ``.env`` file (pydantic-settings).

Every variable starts with ``LUNGRISK_`` (see ``.env.example``). Model choices and every
threshold stay in the YAML serving config (``LUNGRISK_SERVING_CONFIG``), where each needs
a cited source; ``.env`` only says where things are and who may call the API.

* ``LUNGRISK_SERVING_CONFIG``: the serving config (default ``configs/serving.yaml``).
* ``LUNGRISK_DATABASE_URL``: SQLAlchemy URL of the assessments database. Default: SQLite
  in the config's ``paths.api_dir`` (``data/api/lungrisk.db``; gitignored).
* ``LUNGRISK_CT_JOBS_DIR``: where CT jobs keep each nodule's patch and Grad-CAM map (per
  patient, so never under reports/). Default: ``<paths.explanations_dir>/api_ct_jobs``.
* ``LUNGRISK_CORS_ORIGINS``: browser origins allowed to call the API, comma-separated or a
  JSON list (default ``http://localhost:3000``, the Next.js dashboard in development).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_CONFIG = "configs/serving.yaml"
DEFAULT_CORS_ORIGINS = ("http://localhost:3000",)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LUNGRISK_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    serving_config: str = DEFAULT_CONFIG
    database_url: str | None = None
    ct_jobs_dir: Path | None = None
    cors_origins: Annotated[list[str], NoDecode] = list(DEFAULT_CORS_ORIGINS)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return json.loads(text)
            return [o.strip() for o in text.split(",") if o.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard(cls, value: list[str]) -> list[str]:
        for origin in value:
            if origin == "*" or not origin.startswith(("http://", "https://")):
                raise ValueError(f"CORS origins must be http(s) origins, not {origin!r}")
        return [o.rstrip("/") for o in value]
