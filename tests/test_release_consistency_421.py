from __future__ import annotations

import re
import tomllib
from pathlib import Path


def test_release_versions_are_consistent() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as handle:
        version = str(tomllib.load(handle)["project"]["version"])

    init_text = (root / "src/dlt_analyzer_pro/__init__.py").read_text(encoding="utf-8")
    package_version = re.search(r'__version__\s*=\s*"([^"]+)"', init_text).group(1)

    installer_text = (root / "installer/DLTAnalyzerPro.iss").read_text(encoding="utf-8")
    installer_version = re.search(r'#define MyAppVersion "([^"]+)"', installer_text).group(1)

    assert version == "5.2.0"
    assert package_version == version
    assert installer_version == version
    assert f"OutputBaseFilename=DLT_Analyzer_Pro_{version}_3Games_Setup_x64" in installer_text

    workflow_text = (root / ".github/workflows/build-windows.yml").read_text(
        encoding="utf-8"
    )
    assert "permissions:\n  contents: read" in workflow_text.replace("\r\n", "\n")
    assert "pull_request:\n    branches:\n      - main" in workflow_text.replace("\r\n", "\n")
    assert (
        "github.event_name == 'workflow_dispatch' && "
        "github.ref == 'refs/heads/main' && inputs.publish_release"
    ) in workflow_text
    assert "actions: read" in workflow_text
    assert "contents: write" in workflow_text
    assert "Release assets are immutable" in workflow_text
    assert "Tag $tag points to $tagCommit" in workflow_text
    assert "--target $expectedSha" in workflow_text
    assert "--clobber" not in workflow_text
    assert '"release/DLT_Analyzer_Pro_5.2.0_3Games_Setup_x64.exe"' in workflow_text
    assert "release/VERSION.txt\n            RELEASE_NOTES" not in workflow_text
