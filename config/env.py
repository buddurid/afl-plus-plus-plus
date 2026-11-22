"""Environment loading for the agent's configuration.

Values come from environment variables, which are loaded from the .env file
at the package root via python-dotenv. Precedence:

    real environment > agent/.env > built-in defaults

Keeping the loading here (rather than in the settings dataclass) means the
dotenv side effect happens exactly once, at import of `agent.config`, and the
settings module stays a pure description of the knobs.
"""

from __future__ import annotations

import os
from pathlib import Path

# The package root (agent/), where .env lives.
PACKAGE_DIR = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is optional
    load_dotenv = None


def load_env_file() -> None:
    """Load agent/.env into os.environ without overriding the real env."""
    if load_dotenv is None:
        return
    dotenv_path = PACKAGE_DIR / ".env"
    if dotenv_path.is_file():
        load_dotenv(dotenv_path, override=False)


def env(name: str, default: str = "") -> str:
    """Read one environment variable as a string."""
    return os.environ.get(name, default)


def env_int(name: str, default: int) -> int:
    """Read an int. A malformed value is an error, not a silent default.

    Failing loudly at import beats quietly running a whole campaign with a
    default because an env var had a typo in it.
    """
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"{name}={raw!r} is not a valid integer") from None


def env_float(name: str, default: float) -> float:
    """Read a float. A malformed value is an error (see `env_int`)."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"{name}={raw!r} is not a valid number") from None
