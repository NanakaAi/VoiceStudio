"""MOSS-SoundEffect v2.0 install probe (issue #3577).

For standard installs, the one-click installer (``services.sidecar_install``, engine id
``moss-soundeffect``) owns the venv and the weights; this module only answers
"where are they" without importing torch or spawning anything, so a status
poll stays cheap.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

#: Absolute path to the sidecar entrypoint.
SFX_SIDECAR_SCRIPT: Path = Path(__file__).resolve().parent / "main.py"

#: Install directory variable the installer persists (see SPECS).
SFX_ENV_VAR = "OMNIVOICE_MOSS_SFX_DIR"

#: Weights directory inside the install (SidecarSpec.weights_subdir).
SFX_WEIGHTS_SUBDIR = "checkpoints"


def uses_rocm_bundle() -> bool:
    return os.environ.get(SFX_ENV_VAR) == "/opt/moss"


def rocm_ready() -> bool:
    try:
        from .rocm import ready

        return ready()
    except (OSError, ValueError):
        return False


def venv_python() -> Optional[Path]:
    """The interpreter for the model process, or None when not installed."""
    if uses_rocm_bundle():
        return Path(sys.executable)
    from services.sidecar_install import engine_venv_python

    return engine_venv_python(SFX_ENV_VAR)


def sfx_weights_present() -> bool:
    """The pinned checkpoints are complete on disk (local check, no network)."""
    if uses_rocm_bundle():
        return rocm_ready()
    from services.sidecar_install import SPECS, _weights_present

    return _weights_present(SPECS["moss-soundeffect"])


def is_sfx_installed() -> bool:
    """Cheap file probe: venv interpreter, install marker and the pinned weights.

    Missing weights count as not installed so the page offers Install/Repair
    (the installer resumes the weights download) instead of a dead Generate.
    """
    return venv_python() is not None and sfx_weights_present()


__all__ = [
    "SFX_ENV_VAR",
    "SFX_SIDECAR_SCRIPT",
    "SFX_WEIGHTS_SUBDIR",
    "is_sfx_installed",
    "sfx_weights_present",
    "venv_python",
]
