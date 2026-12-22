"""Every script in python_examples runs, except the benchmark, which only has to import."""

import pathlib
import subprocess
import sys

import pytest

FOLDER = pathlib.Path(__file__).parents[3] / "python_examples"
SCRIPTS = sorted(FOLDER.glob("*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_runs(script):
    arguments = ["--help"] if script.stem == "benchmark" else []
    done = subprocess.run(
        [sys.executable, str(script), *arguments],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout


def test_the_table_lists_every_script():
    assert SCRIPTS
    readme = (FOLDER / "README.md").read_text()
    for script in SCRIPTS:
        assert f"| `{script.name}` |" in readme
