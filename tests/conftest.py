"""Load this checkout; keep input-dependent and costly compiled tests opt-in."""
import ast
import importlib.util
from pathlib import Path
import sys
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--with-data", action="store_true",
        help="Collect and run requires_data tests using installed input tables.",
    )
    parser.addoption(
        "--with-slow", action="store_true",
        help="Run expensive compiled integration checks as well.",
    )


class _OptInModule(pytest.Module):
    def collect(self):
        pytest.skip(self.skip_reason, allow_module_level=True)


def pytest_pycollect_makemodule(module_path, parent):
    """Skip marked modules before import, including explicitly selected files."""
    disabled = {mark: option for mark, option in
                (("requires_data", "--with-data"), ("slow", "--with-slow"))
                if not parent.config.getoption(option)}
    if not disabled:
        return None
    tree = ast.parse(module_path.read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "pytestmark"
                   for target in node.targets):
            continue
        options = sorted({disabled[mark.attr] for mark in ast.walk(node.value)
                          if isinstance(mark, ast.Attribute) and mark.attr in disabled})
        if options:
            module = _OptInModule.from_parent(parent, path=module_path)
            module.skip_reason = "opt in with " + " ".join(options)
            return module
    return None


def pytest_collection_modifyitems(config, items):
    for mark, option in (("requires_data", "--with-data"), ("slow", "--with-slow")):
        if not config.getoption(option):
            skip = pytest.mark.skip(reason=f"opt in with {option}")
            for item in items:
                if item.get_closest_marker(mark) is not None:
                    item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def lightweight_plot_rendering():
    """Render plot tests with MathText, without external LaTeX processes."""
    import matplotlib
    matplotlib.use("Agg")
    import style  # Load the paper defaults before overriding TeX for this process.
    with matplotlib.rc_context({"text.usetex": False}):
        yield


@pytest.fixture(params=["python", pytest.param("compiled", marks=pytest.mark.slow)])
def rate_execution(request):
    """Check the same numerical identity in Python and, on opt-in, Numba."""
    if request.param == "python":
        request.getfixturevalue("python_rate_kernels")


@pytest.fixture
def python_rate_kernels(monkeypatch):
    """Run real small-sample bodies without recompiling large outer kernels.

    API, category, and archive tests use this fixture. Dedicated slow tests
    retain the actual parallel dispatchers and check nopython compilation.
    """
    import fast_rates
    import numpy as np
    state = np.random.get_state()
    np.random.seed(12345)
    for name in ("_detection_rate_tot_single", "_detection_rate_Mtot_q_single"):
        monkeypatch.setattr(fast_rates, name, getattr(fast_rates, name).py_func)
    yield
    np.random.set_state(state)


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cloud_capture", ROOT / "scripts/__init__.py",
                                            submodule_search_locations=[str(ROOT / "scripts")])
module = importlib.util.module_from_spec(spec)
sys.modules["cloud_capture"] = module
spec.loader.exec_module(module)
