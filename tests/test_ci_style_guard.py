from pathlib import Path

import pytest

from ci_style_guard import check_contracts, check_style


@pytest.mark.contract
def test_live_project_passes_style_and_contracts() -> None:
    root = Path(__file__).resolve().parent.parent
    assert check_style(root) == []
    assert check_contracts(root) == []


def test_style_guard_catches_bom_bare_except_print_and_cloud_sdk(tmp_path: Path) -> None:
    core_dir = tmp_path / "core"
    core_dir.mkdir()

    # 1. BOM + bare except + print() в core/ + облачный SDK + pd.Timedelta
    bad_file = core_dir / "bad_mod.py"
    bad_code = (
        "import openai\n"
        "import pandas as pd\n"
        "def f():\n"
        "    try:\n"
        "        print(pd.Timedelta(days=1))\n"
        "    except:\n"
        "        pass\n"
    )
    bad_file.write_bytes(b"\xef\xbb\xbf" + bad_code.encode("utf-8"))

    errs = check_style(tmp_path)
    joined = "\n".join(errs)
    assert "BOM" in joined
    assert "pd.Timedelta" in joined
    assert "except:" in joined
    assert "print()" in joined
    assert "облачного LLM SDK" in joined
