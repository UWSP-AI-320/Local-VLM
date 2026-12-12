"""Read the file locations of this computer from config.yml.

Copy config.example.yml to config.yml and write your paths in it. Git ignores
config.yml, thus each person keeps their own paths. A key that is not in the
file, or that has no value, keeps its default value in config.Settings.

This module only reads and validates the file. config.Settings decides the
defaults and the order of precedence.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config.yml"
EXAMPLE_FILE = PROJECT_ROOT / "config.example.yml"
PATHS_SECTION = "paths"


def portable_path(path: Path | str, name: str = "path") -> str:
    """The path in a form that does not show the folders of this computer.

    A path in the project folder becomes relative to it (for example "results/run.csv").
    A path outside the project folder (a photo folder from config.yml) becomes
    "<name from config.yml>". Result files and printed output use this function.
    """
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return f"<{name} from config.yml>"


class ConfigError(ValueError):
    """config.yml has a value that this project cannot use."""


@dataclass(frozen=True)
class LocalPaths:
    """The file locations in config.yml. None means: use the default path."""

    images_root: Path | None = None
    own_images_root: Path | None = None
    output_dir: Path | None = None


def load_local_paths(path: Path = CONFIG_FILE) -> LocalPaths:
    """The paths in the config file. If the file does not exist, all paths are None."""
    if not path.is_file():
        return LocalPaths()
    with path.open(encoding="utf-8") as stream:
        try:
            document = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ConfigError(f"{path}: the YAML is not correct. {_WINDOWS_HINT}\n{error}") from error
    return parse_local_paths(document, base=path.parent, source=str(path))


def parse_local_paths(document: object, base: Path, source: str = "config.yml") -> LocalPaths:
    """Validate the parsed YAML and make the paths. A relative path starts at `base`."""
    if document is None:
        return LocalPaths()
    _require_mapping(document, source, "the file")
    _reject_unknown(document.keys(), {PATHS_SECTION}, source, "top-level key")

    section = document.get(PATHS_SECTION) or {}
    _require_mapping(section, source, f"'{PATHS_SECTION}'")
    _reject_unknown(section.keys(), {f.name for f in fields(LocalPaths)}, source,
                    f"key under '{PATHS_SECTION}'")

    return LocalPaths(**{name: _to_path(value, base, f"{source}: {PATHS_SECTION}.{name}")
                         for name, value in section.items()})


_WINDOWS_HINT = ("For Windows paths, use single quotes ('C:\\data') "
                 "or forward slashes (C:/data), not double quotes.")


def _require_mapping(value: object, source: str, what: str) -> None:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{source}: {what} must contain 'key: value' lines.")


def _reject_unknown(keys, allowed: set[str], source: str, what: str) -> None:
    unknown = sorted(set(keys) - allowed)
    if unknown:
        raise ConfigError(f"{source}: unknown {what} {unknown}. "
                          f"Permitted: {sorted(allowed)} (see {EXAMPLE_FILE.name}).")


def _to_path(value: object, base: Path, where: str) -> Path | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{where}: the value must be a path in quotes. {_WINDOWS_HINT}")
    path = Path(os.path.expandvars(value.strip())).expanduser()
    return path if path.is_absolute() else base / path
