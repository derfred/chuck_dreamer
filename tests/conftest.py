"""Suite-wide fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_personal_config_dirs(monkeypatch):
  """Tests compose from the repository's configs only, whatever the shell exports."""
  from chuck_dreamer.config_compose import ENV_PATH

  monkeypatch.delenv(ENV_PATH, raising=False)
