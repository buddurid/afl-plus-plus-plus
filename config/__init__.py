"""Agent configuration.

Importing this package loads agent/.env (once) and exposes the singleton
`CONFIG`. Everything else in the codebase reads knobs from `CONFIG`; nothing
reads os.environ directly, so the full set of tunables is the one dataclass in
`settings.py`.

    from ..config import CONFIG
"""

from __future__ import annotations

from .env import PACKAGE_DIR, env, env_float, env_int, load_env_file

# Load the .env file BEFORE the dataclass defaults are evaluated: the field
# defaults call env() at class-definition time.
load_env_file()

from .settings import Config  # noqa: E402 - must follow load_env_file()

CONFIG = Config()

__all__ = ["CONFIG", "Config", "PACKAGE_DIR", "env", "env_int", "env_float"]
