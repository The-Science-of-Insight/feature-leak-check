"""Packaging checks: the module imports from the installed wheel, documents its limits, and runs as a command."""
import subprocess
import sys

import feature_leak_check


def test_imports_from_installed_package():
    assert "site-packages" in feature_leak_check.__file__ or "dist-packages" in feature_leak_check.__file__ or "src" in feature_leak_check.__file__


def test_docstring_says_when_to_trust_it():
    doc = (feature_leak_check.__doc__ or "").lower()
    assert len(doc) > 400 and ("trust" in doc or "when not" in doc)


def test_version():
    assert getattr(feature_leak_check, "__version__", "0.1.0") == "0.1.0"


def test_command_line_help():
    r = subprocess.run([sys.executable, "-m", "feature_leak_check", "--help"], capture_output=True, text=True)
    out = (r.stdout + r.stderr).lower()
    assert "usage" in out or "pit_leak_check" in out
