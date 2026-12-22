"""The package itself: what is in it, its stubs, its docstrings and their examples."""

import doctest
import importlib.metadata
import inspect
import os
import subprocess
import sys

import cv_native
import pytest

MODULES = [name for name in cv_native.__all__ if name != "__version__"]


def public_functions():
    """Every public function and method, as (qualified name, object)."""
    for name in MODULES:
        module = getattr(cv_native, name)
        for attribute in module.__all__:
            obj = getattr(module, attribute)
            yield f"{name}.{attribute}", obj


def run_python(code, **env):
    """Run code in a fresh interpreter, away from the source tree."""
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd="/",
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_version_comes_from_cargo():
    assert cv_native.__version__ == importlib.metadata.version("cv-native")


def test_the_package_has_no_other_public_modules():
    package = os.path.dirname(cv_native.__file__)
    files = {f[:-3] for f in os.listdir(package) if f.endswith(".py")}
    assert files == {"__init__", *MODULES}
    assert os.path.exists(os.path.join(package, "py.typed"))
    for name in files:
        assert os.path.exists(os.path.join(package, f"{name}.pyi"))


def test_objects_know_their_public_module():
    # Tracebacks, pickle and doctest all read __module__.
    for name, obj in public_functions():
        if name.startswith("dnn."):
            continue  # dnn.rs does not follow the conventions yet
        assert obj.__module__ == f"cv_native.{name.split('.')[0]}", name


def test_import_does_not_start_a_gpu():
    code = """
import sys
import cv_native
from cv_native import runtime
assert runtime.get_device() == "auto" and runtime.num_threads() >= 1
if sys.platform == "linux":
    maps = open("/proc/self/maps").read()
    assert "libvulkan" not in maps and "libEGL" not in maps, "a GPU driver was loaded"
"""
    run_python(code)


def test_stubs_match_the_module(tmp_path):
    pytest.importorskip("mypy")
    done = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "cv_native"],
        cwd=tmp_path,  # mypy writes its cache here
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = getattr(cv_native, name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for test in finder.find(module, name):
        runner.run(test)
    assert runner.failures == 0, "see the captured output"


def test_everything_public_is_documented():
    for name, obj in public_functions():
        if name.startswith("dnn."):
            continue  # dnn.rs does not follow the conventions yet
        doc = inspect.getdoc(obj) or ""
        assert doc, f"{name} has no docstring"
        if inspect.isbuiltin(obj):
            assert ">>>" in doc, f"{name} has no example"
            for parameter in inspect.signature(obj).parameters:
                assert parameter in doc, f"{name}: {parameter} is not described"
        elif inspect.isclass(obj):
            for method, value in vars(obj).items():
                if not method.startswith("_") and callable(value):
                    assert inspect.getdoc(value), f"{name}.{method} has no docstring"
