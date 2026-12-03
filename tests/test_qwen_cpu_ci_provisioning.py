"""Source CI must provision real pinned CPU tests rather than omit them."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("job_name", ["test-plan", "test-part"])
@pytest.mark.parametrize("workflow", ["gitlab", "github"])
def test_test_jobs_provision_cpu_and_metadata_before_complete_pytest(workflow, job_name):
    """The job that collects the suite and each job that runs a part of it provision before pytest starts."""
    if workflow == "gitlab":
        steps = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())[job_name]["script"]
    else:
        job = yaml.safe_load((ROOT / ".github/workflows/public-release.yml").read_text())["jobs"][job_name]
        steps = [s.get("run", "") for s in job["steps"]]
    text = "\n".join(steps)
    assert "scripts/provision_qwen_cpu_tests.sh" in text, "real Qwen CPU provisioning missing"
    assert "environment.sh" in text, "pinned metadata/offline environment missing"
    assert text.index("scripts/provision_qwen_cpu_tests.sh") < text.index("python -m pytest -q tests")
    assert "python -m pytest -q tests" in text
    assert "--ignore" not in text and "continue-on-error" not in text
    if workflow == "github":
        assert '>> "$GITHUB_ENV"' in text
        assert "AMLAS_QWEN_TEST_METADATA=%s" in text


def test_cpu_lock_is_separate_hashed_complete_and_without_cuda():
    path = ROOT / "scripts/qwen_cpu_test.requirements.lock"
    assert path.is_file(), "CPU lock missing"
    text = path.read_text()
    for package, version in (
        ("transformers", "5.20.0"),
        ("peft", "0.21.2"),
        ("tokenizers", "0.23.1"),
        ("safetensors", "0.8.0"),
    ):
        assert f"{package}=={version}" in text
    assert (
        "--find-links https://download.pytorch.org/whl/cpu/torch/"
        in text
    )
    assert "--hash=sha256:673dbf5c9bbadfffab7a386b6dd7a0c219f1408a328b7b4e86d0ae551cdafa42" in text
    assert not any(n in text.lower() for n in ("nvidia-", "cuda-toolkit", "cuda-bindings", "triton=="))
    assert "/local/home" not in text


def metadata_module():
    path = ROOT / "scripts/qwen_cpu_test_metadata.py"
    assert path.is_file(), "missing-symbol: qwen_cpu_test_metadata"
    spec = importlib.util.spec_from_file_location("qwen_cpu_test_metadata", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metadata_manifest_exact_five_source_pinned_files_no_weights():
    m = metadata_module()
    refs = m.metadata_manifest()
    assert {r["path"] for r in refs} == {
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    }
    assert all(r["role"] != "weight_shard" and r["byte_count"] > 0 and len(r["sha256"]) == 64 for r in refs)


def test_provisioning_enforces_hash_and_count_before_metadata_success(tmp_path, monkeypatch):
    m = metadata_module()
    import hashlib

    raw = b'{"fixture":true}'
    refs = (
        {
            "path": "config.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "byte_count": len(raw),
            "role": "config",
        },
    )
    monkeypatch.setattr(m, "metadata_manifest", lambda: refs)
    calls = []

    def fetch(url, stream, **kwargs):
        calls.append((url, kwargs))
        stream.write(raw)

    monkeypatch.setattr(m, "stream_public_binary", fetch)
    result = m.provision_metadata(tmp_path / "positive")
    assert result["weight_shards_downloaded"] == 0
    assert result["files"][0]["sha256"] == refs[0]["sha256"]
    assert "c202236235762e1c871ad0ccb60c8ee5ba337b9a" in calls[0][0]  # pragma: allowlist secret - public Qwen model revision
    assert calls[0][1]["max_bytes"] == len(raw)

    def corrupt(url, stream, **kwargs):
        stream.write(b"x" * len(raw))

    monkeypatch.setattr(m, "stream_public_binary", corrupt)
    with pytest.raises(ValueError, match="integrity"):
        m.provision_metadata(tmp_path / "corrupt")
    assert not (tmp_path / "corrupt" / "METADATA.json").exists()


def _one_metadata_file(m, monkeypatch, raw=b'{"fixture":true}'):
    import hashlib

    refs = (
        {
            "path": "config.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "byte_count": len(raw),
            "role": "config",
        },
    )
    monkeypatch.setattr(m, "metadata_manifest", lambda: refs)
    return raw, refs


def test_metadata_fetch_is_tried_again_after_a_failed_first_fetch(tmp_path, monkeypatch):
    m = metadata_module()
    raw, refs = _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []

    def fetch(url, stream, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            stream.write(raw[:3])
            raise m.PublicFetchError("anonymous HTTPS retrieval failed (TimeoutError)")
        stream.write(raw)

    monkeypatch.setattr(m, "stream_public_binary", fetch)
    result = m.provision_metadata(tmp_path / "again", pause=pauses.append)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert pauses == [1.0], "one pause between the two attempts, made through the injected pause"
    assert (tmp_path / "again" / "config.json").read_bytes() == raw, "no byte of the failed attempt is kept"
    assert result["files"][0]["sha256"] == refs[0]["sha256"]
    assert sorted(path.name for path in (tmp_path / "again").iterdir()) == ["config.json"]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param("public-fetch", id="guarded-transport-error"),
        pytest.param("url", id="url-error"),
        pytest.param("http", id="http-exception"),
        pytest.param("os", id="os-error"),
    ],
)
def test_metadata_fetch_stops_after_the_stated_attempts(error, tmp_path, monkeypatch):
    import http.client
    import urllib.error

    m = metadata_module()
    _one_metadata_file(m, monkeypatch)
    errors = {
        "public-fetch": lambda: m.PublicFetchError("anonymous HTTPS retrieval failed (ConnectionResetError)"),
        # URLError is an OSError: this case shows that the class is retried but cannot fail on its own, because
        # the OSError retry also covers it.
        "url": lambda: urllib.error.URLError("fixture refusal"),
        # IncompleteRead is an HTTPException and no OSError, so this case fails if HTTPException is not retried.
        "http": lambda: http.client.IncompleteRead(b""),
        "os": lambda: ConnectionResetError("fixture reset"),
    }
    calls, pauses = [], []

    def fetch(url, stream, **kwargs):
        calls.append(url)
        stream.write(b"partial")
        raise errors[error]()

    monkeypatch.setattr(m, "stream_public_binary", fetch)
    with pytest.raises(m.MetadataFetchError, match="after 3 attempts"):
        m.provision_metadata(tmp_path / "failed", pause=pauses.append)
    assert len(calls) == 3
    assert pauses == [1.0, 3.0]
    assert list((tmp_path / "failed").iterdir()) == [], "no partial file is left behind"


def _fetch_that_fails_with(m, message, calls):
    raised = []

    def fetch(url, stream, **kwargs):
        calls.append(url)
        stream.write(b"partial")
        raised.append(m.PublicFetchError(message))
        raise raised[-1]

    return fetch, raised


@pytest.mark.parametrize(
    "message",
    [
        pytest.param("public data source returned HTTP 404", id="http-404"),
        pytest.param("binary response exceeds its byte budget", id="size-refusal-by-the-transport"),
    ],
)
def test_metadata_fetch_refusal_of_the_transport_is_not_tried_again(message, tmp_path, monkeypatch):
    m = metadata_module()
    _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []
    fetch, raised = _fetch_that_fails_with(m, message, calls)
    monkeypatch.setattr(m, "stream_public_binary", fetch)
    with pytest.raises(m.PublicFetchError) as caught:
        m.provision_metadata(tmp_path / "refused", pause=pauses.append)
    assert len(calls) == 1 and pauses == [], "a refusal is tried once, with no pause"
    assert caught.value is raised[0] and str(caught.value) == message, "the original error, unchanged"
    assert list((tmp_path / "refused").iterdir()) == [], "no partial file is left behind"


@pytest.mark.parametrize(
    "message",
    [
        pytest.param("public data source returned HTTP 503", id="http-503"),
        pytest.param("binary response was truncated", id="truncated-body"),
        pytest.param("binary retrieval total deadline exceeded", id="deadline-exceeded"),
    ],
)
def test_metadata_fetch_transport_fault_is_tried_three_times(message, tmp_path, monkeypatch):
    m = metadata_module()
    _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []
    fetch, _raised = _fetch_that_fails_with(m, message, calls)
    monkeypatch.setattr(m, "stream_public_binary", fetch)
    with pytest.raises(m.MetadataFetchError, match="after 3 attempts"):
        m.provision_metadata(tmp_path / "failed", pause=pauses.append)
    assert len(calls) == 3
    assert pauses == [1.0, 3.0]
    assert list((tmp_path / "failed").iterdir()) == [], "no partial file is left behind"


def test_metadata_retry_statuses_equal_those_of_the_evaluation_file():
    m = metadata_module()
    path = ROOT / "scripts/qwen_cpu_test_case_file.py"
    spec = importlib.util.spec_from_file_location("qwen_cpu_test_case_file", path)
    case_file = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case_file)
    assert getattr(m, "_RETRY_STATUS", None) == case_file._RETRY_STATUS, (
        "the metadata fetch retries the statuses of the evaluation file"
    )


def test_metadata_retry_wording_occurs_in_the_guarded_transport():
    """The retry decision reads the transport's message text; a change to that wording must fail here."""
    import ast

    tree = ast.parse((ROOT / "scripts/qwen_cpu_test_metadata.py").read_text(encoding="utf-8"))
    functions = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_retried_fetch_error"
    ]
    assert len(functions) == 1, "one function decides which PublicFetchError is tried again"
    function = functions[0]
    assert ast.get_docstring(function), "the decision is documented"
    docstring = function.body[0].value
    named = {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node is not docstring
    }
    assert {
        "anonymous HTTPS retrieval failed (",
        "deadline exceeded",
        "binary response was truncated",
        "public data source returned HTTP ",
    } <= named
    transport = (ROOT / "src/amlas/tools/research/public_fetch.py").read_text(encoding="utf-8")
    assert [text for text in sorted(named) if text not in transport] == []


class _CloseFails:
    """A stand-in for the opened metadata file whose close raises OSError after closing the real file."""

    def __init__(self, raw):
        self._raw = raw

    def write(self, data):
        return self._raw.write(data)

    def close(self):
        self._raw.close()
        raise OSError("fixture: close failed")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def test_metadata_fetch_whose_close_fails_leaves_no_partial_file(tmp_path, monkeypatch):
    import pathlib

    m = metadata_module()
    raw, _refs = _one_metadata_file(m, monkeypatch)
    original_open = pathlib.Path.open

    def open_with_failing_close(self, mode="r", *args, **kwargs):
        stream = original_open(self, mode, *args, **kwargs)
        return _CloseFails(stream) if self.name == "config.json" and mode == "xb" else stream

    monkeypatch.setattr(pathlib.Path, "open", open_with_failing_close)
    calls, pauses = [], []

    def fetch(url, stream, **kwargs):
        calls.append(url)
        stream.write(raw)

    monkeypatch.setattr(m, "stream_public_binary", fetch)
    # The failed close is an OSError, a retried class: each attempt removes its file and the next one starts again.
    with pytest.raises(m.MetadataFetchError, match="after 3 attempts"):
        m.provision_metadata(tmp_path / "unclosed", pause=pauses.append)
    assert len(calls) == 3 and pauses == [1.0, 3.0]
    assert list((tmp_path / "unclosed").iterdir()) == [], "no partial file is left behind"


def test_metadata_fetch_takes_an_already_removed_partial_file_as_clean(tmp_path, monkeypatch):
    import os

    m = metadata_module()
    raw, _refs = _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []

    def fetch(url, stream, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            os.remove(stream.name)
            raise m.PublicFetchError("anonymous HTTPS retrieval failed (TimeoutError)")
        stream.write(raw)

    monkeypatch.setattr(m, "stream_public_binary", fetch)
    m.provision_metadata(tmp_path / "gone", pause=pauses.append)
    assert len(calls) == 2 and pauses == [1.0], "a partial file that is already gone does not end the fetch"
    assert (tmp_path / "gone" / "config.json").read_bytes() == raw


def test_metadata_fetch_keeps_the_original_error_when_the_partial_file_cannot_be_removed(tmp_path, monkeypatch):
    import pathlib

    m = metadata_module()
    _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []
    fetch, raised = _fetch_that_fails_with(m, "anonymous HTTPS retrieval failed (TimeoutError)", calls)
    original_unlink = pathlib.Path.unlink

    def unlink_refused(self, *args, **kwargs):
        if self.name == "config.json":
            raise PermissionError("fixture: removal refused")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink_refused)
    monkeypatch.setattr(m, "stream_public_binary", fetch)
    with pytest.raises(m.PublicFetchError) as caught:
        m.provision_metadata(tmp_path / "kept", pause=pauses.append)
    assert caught.value is raised[0], "the original error, not the error of the removal"
    assert len(calls) == 1 and pauses == [], "no further attempt after a failed removal"


def test_metadata_fetch_that_is_not_tried_again_leaves_no_partial_file(tmp_path, monkeypatch):
    m = metadata_module()
    _one_metadata_file(m, monkeypatch)
    calls = []

    def interrupted(url, stream, **kwargs):
        calls.append(url)
        stream.write(b"partial")
        raise KeyboardInterrupt()

    monkeypatch.setattr(m, "stream_public_binary", interrupted)
    with pytest.raises(KeyboardInterrupt):
        m.provision_metadata(tmp_path / "interrupted", pause=lambda seconds: None)
    assert len(calls) == 1, "an error outside the stated classes is not tried again"
    assert list((tmp_path / "interrupted").iterdir()) == [], "no partial file is left behind"


def test_metadata_integrity_mismatch_is_not_tried_again(tmp_path, monkeypatch):
    m = metadata_module()
    raw, _refs = _one_metadata_file(m, monkeypatch)
    calls, pauses = [], []

    def corrupt(url, stream, **kwargs):
        calls.append(url)
        stream.write(b"x" * len(raw))

    monkeypatch.setattr(m, "stream_public_binary", corrupt)
    with pytest.raises(ValueError, match="integrity"):
        m.provision_metadata(tmp_path / "corrupt", pause=pauses.append)
    assert len(calls) == 1 and pauses == []


def test_metadata_refuses_existing_destination_without_overwriting(tmp_path):
    m = metadata_module()
    destination = tmp_path / "foreign"
    destination.mkdir()
    file = destination / "foreign.txt"
    file.write_text("preserve")
    with pytest.raises(FileExistsError):
        m.provision_metadata(destination)
    assert file.read_text() == "preserve"


def test_added_cpu_closure_has_strict_audit_in_both_paths():
    for path in (ROOT / ".gitlab-ci.yml", ROOT / ".github/workflows/public-release.yml"):
        text = path.read_text()
        assert "pip-audit -r scripts/qwen_cpu_test.requirements.lock --strict --disable-pip" in text


def test_cpu_audit_has_explicit_local_version_and_official_hashed_wheel_route():
    text = (ROOT / "scripts/qwen_cpu_test.requirements.lock").read_text()
    assert "torch==2.14.0+cpu" in text, "URL-only CPU requirement cannot be strictly audited"
    assert "torch @ " not in text
    assert (
        "--find-links https://download.pytorch.org/whl/cpu/torch/"
        in text
    )
    for path in (ROOT / ".gitlab-ci.yml", ROOT / ".github/workflows/public-release.yml"):
        assert "--strict --disable-pip --vulnerability-service osv" in path.read_text()
