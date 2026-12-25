"""The version is written in two places, and must be the same in both."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vexel_cli.core import PRUNER_VERSION  # noqa: E402


def test_the_pruner_version_is_the_package_version():
    declared = re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert declared and PRUNER_VERSION == declared[1]
