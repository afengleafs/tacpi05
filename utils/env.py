import os
from pathlib import Path


def load_local_env(env_path: str | Path | None = None, *, override: bool = False) -> None:
    """Load simple KEY=VALUE entries from a local .env file into os.environ."""
    path = Path(env_path) if env_path is not None else Path.cwd() / ".env"
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()

        key, separator, value = line.partition("=")
        if not separator:
            continue

        key = key.strip()
        value = value.strip().strip("'\"")
        if key and (override or key not in os.environ):
            os.environ[key] = value
