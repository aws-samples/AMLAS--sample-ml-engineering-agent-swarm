"""A patched function copied by a first import must not outlive the test that patched it.

`normal_sft_cold_fixture.setup` patches `model_weight_manifest.expected_model_weight_manifest`, and later in the same
loader test the warm-model helpers make `model_campaign`, `model_campaign_binding`, `model_public_fetch` and
`data_eng.model_weight_acquisition` load for the first time. Their `from ... import expected_model_weight_manifest`
copies the patch into their own globals, and
monkeypatch restores only the source attribute. A later test in the same process then saw two manifests, and
`run_model_weight_acquisition_flow` refused with `outcome_unknown`. These tests run that sequence in a child pytest
process, with and without a copy of this directory's `conftest.py`.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404 - runs the test's own pytest child with fixed argv
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FIRST_IMPORTS = (
    "amlas.control_plane.model_campaign",
    "amlas.control_plane.model_campaign_binding",
    "amlas.data_eng.model_public_fetch",
    "amlas.data_eng.model_weight_acquisition",
)

PATCHING_TEST = f"""
import sys

import model_acquisition_fixtures as model_fixture

from amlas.data_eng import model_weight_manifest
from amlas.tools.research import public_fetch

FIRST_IMPORTS = {FIRST_IMPORTS!r}


def test_first_import_while_patched(monkeypatch):
    assert [name for name in FIRST_IMPORTS if name in sys.modules] == [], "the import below must be the first"
    model_fixture.patch_expected(monkeypatch, [model_weight_manifest])
    monkeypatch.setattr(public_fetch, "_checked_addresses", lambda url, timeout: ())
    import amlas.control_plane.model_campaign_binding  # noqa: F401
    import amlas.data_eng.model_weight_acquisition  # noqa: F401

    patched = model_weight_manifest.expected_model_weight_manifest
    for name in FIRST_IMPORTS:
        assert sys.modules[name].expected_model_weight_manifest is patched, "copy did not take the patch: " + name
    assert sys.modules["amlas.data_eng.model_public_fetch"]._checked_addresses is public_fetch._checked_addresses
"""

READING_TEST = f"""
import sys

FIRST_IMPORTS = {FIRST_IMPORTS!r}


def test_later_test_reads_the_source_functions():
    from amlas.data_eng import model_weight_manifest
    from amlas.data_eng.model_acquisition_schema import expected_digest
    from amlas.tools.research import public_fetch

    source = model_weight_manifest.expected_model_weight_manifest
    real = expected_digest(source("qwen3_5_9b", "1"))
    stale = [name for name in FIRST_IMPORTS if sys.modules[name].expected_model_weight_manifest is not source]
    assert stale == [], "patched manifest copy left behind in " + ", ".join(stale)
    campaign = sys.modules["amlas.control_plane.model_campaign"]
    assert expected_digest(campaign.expected_model_weight_manifest("qwen3_5_9b", "1")) == real
    fetch = sys.modules["amlas.data_eng.model_public_fetch"]
    assert fetch._checked_addresses is public_fetch._checked_addresses, "patched address check copy left behind"
"""


def _run_child(directory: Path, *, with_conftest: bool) -> subprocess.CompletedProcess[str]:
    (directory / "test_a_patching.py").write_text(PATCHING_TEST, encoding="utf-8")
    (directory / "test_b_reading.py").write_text(READING_TEST, encoding="utf-8")
    if with_conftest:
        shutil.copyfile(TESTS / "conftest.py", directory / "conftest.py")
    return _pytest_child(directory, "test_a_patching.py", "test_b_reading.py")


def _pytest_child(directory: Path, *files: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(TESTS), env.get("PYTHONPATH", "")) if part)
    # Fixed argv: this interpreter, pytest and the files the test wrote; no shell.
    return subprocess.run(  # nosec B603 - fixed argv, no shell  # nosemgrep: dangerous-subprocess-use-audit
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(directory),
            *(str(directory / name) for name in files),
        ],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )


def test_later_test_sees_source_functions_after_patched_first_import(tmp_path):
    proc = _run_child(tmp_path, with_conftest=True)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "2 passed" in output, output


def test_child_suite_notices_the_copy_without_the_conftest(tmp_path):
    # Control: the reading test must fail when nothing restores the copies, or the test above proves nothing.
    proc = _run_child(tmp_path, with_conftest=False)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1 and "1 failed, 1 passed" in output, output
    assert "patched manifest copy left behind in amlas.control_plane.model_campaign" in output, output


FINISHED_TEST_SNAPSHOT = """
import conftest


def test_first():
    pass


def test_second_sees_the_first_snapshot_released(request):
    first, second = request.session.items
    assert first.name == "test_first" and second is request.node
    assert conftest._MODULES_BEFORE_TEST not in first.stash, "finished test still holds its module snapshot"
    assert conftest._MODULES_BEFORE_TEST in second.stash, "the running test has no module snapshot"
"""


def test_finished_test_releases_its_module_snapshot(tmp_path):
    # pytest keeps every collected item in `session.items` until the session ends, so a snapshot left in a finished
    # item's stash stays alive for the rest of the run.
    shutil.copyfile(TESTS / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_snapshot.py").write_text(FINISHED_TEST_SNAPSHOT, encoding="utf-8")
    proc = _pytest_child(tmp_path, "test_snapshot.py")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "2 passed" in output, output


NON_MODULE_ENTRY = """
import sys
from pathlib import Path

import pytest

MARKER = Path(__file__).with_name("fixture-teardown-ran")


@pytest.fixture
def teardown_marker():
    yield
    MARKER.write_text("ran", encoding="utf-8")


def test_stand_in_object_in_sys_modules(monkeypatch, teardown_marker):
    monkeypatch.setitem(sys.modules, "amlas._stand_in_object", object())


def test_fixture_teardown_ran_after_the_stand_in():
    assert MARKER.read_text(encoding="utf-8") == "ran"
    assert "amlas._stand_in_object" not in sys.modules
"""


def test_non_module_entry_in_sys_modules_does_not_stop_fixture_teardown(tmp_path):
    # A test may put an object that is not a module into `sys.modules`; noting the copies must skip it, so the
    # teardown wrapper does not raise before the fixtures' teardown.
    shutil.copyfile(TESTS / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_stand_in.py").write_text(NON_MODULE_ENTRY, encoding="utf-8")
    proc = _pytest_child(tmp_path, "test_stand_in.py")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "2 passed" in output and "error" not in output, output
