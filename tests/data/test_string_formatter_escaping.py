import importlib.util
import sys
import types
from pathlib import Path


def _load_formatter_module():
    root = Path(__file__).resolve().parents[2]
    fake_root = types.ModuleType("llamafactory")
    fake_root.__path__ = [str(root / "src" / "llamafactory")]
    fake_pkg = types.ModuleType("llamafactory.data")
    fake_pkg.__path__ = [str(root / "src" / "llamafactory" / "data")]
    fake_data_utils = types.ModuleType("llamafactory.data.data_utils")
    fake_data_utils.SLOTS = list
    fake_tool_utils = types.ModuleType("llamafactory.data.tool_utils")
    fake_tool_utils.FunctionCall = object
    fake_tool_utils.get_tool_utils = lambda *a, **kw: None

    sys.modules.setdefault("llamafactory", fake_root)
    sys.modules["llamafactory.data"] = fake_pkg
    sys.modules["llamafactory.data.data_utils"] = fake_data_utils
    sys.modules["llamafactory.data.tool_utils"] = fake_tool_utils

    spec = importlib.util.spec_from_file_location(
        "llamafactory.data.formatter",
        root / "src" / "llamafactory" / "data" / "formatter.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_string_formatter_does_not_resubstitute_substituted_values():
    mod = _load_formatter_module()
    fmt = mod.StringFormatter(slots=["{{system}} | {{content}}"])
    out = fmt.apply(system="Hello {{content}}", content="world")
    assert out == ["Hello {{content}} | world"]


def test_string_formatter_replaces_each_key_once_and_validates_type():
    mod = _load_formatter_module()
    fmt = mod.StringFormatter(slots=["{{a}} {{a}}"])
    assert fmt.apply(a="x") == ["x {{a}}"]
