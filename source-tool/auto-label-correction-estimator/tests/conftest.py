"""Tests never read the developer's real `.env` (API keys, CVAT credentials)."""

import os

os.environ["ALCE_SKIP_ENV_FILE"] = "1"
