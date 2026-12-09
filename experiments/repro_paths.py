"""Locations of external benchmark toolchains."""

import os
from pathlib import Path
import shutil


def dependencies() -> Path:
    return Path(os.environ.get("DIBS_DEPS", ".deps")).resolve()


def java_tool(name: str) -> Path:
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        return Path(java_home).resolve() / "bin" / name
    path = shutil.which(name)
    return Path(path).resolve() if path else Path(name)
