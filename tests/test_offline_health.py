"""Offline health check: no S3 client, S3 shown as disabled; online output pinned (issue 53).

Every test replaces ``boto3.Session`` with a recording stub, so no test reaches AWS. The stub records each
client name it creates and each call it receives. Its STS answer carries a short synthetic account value.

Offline is read the way the backend registry reads it (``amlas.backends.registry._running_offline``): each
offline test runs once with ``AMLAS_OFFLINE=1`` alone and once with ``AMLAS_BACKENDS_OFFLINE=1`` alone. The
online pins run with both flags unset and with both set to ``0``; they hold today's lines and calls.

Surfaces: ``check_aws_health``, the real ``SystemHealthWidget._run_health_check`` worker inside a running
Textual app (mount and ``refresh_health``), ``ChatEngine._cmd_health`` (``/health``) and ``amlas config health``
as text and with ``--json`` through ``click.testing.CliRunner``.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from amlas.config.settings import Settings

REGION = "us-east-1"
BUCKET = "bucket-synthetic"
ACCOUNT = "acct-synthetic"
ARN = f"arn:aws:sts::{ACCOUNT}:assumed-role/role-synthetic/s"
S3_DENIED = "An error occurred (AccessDenied) when calling the ListBuckets operation: denied"
FLAG_NAMES = ("AMLAS_OFFLINE", "AMLAS_BACKENDS_OFFLINE", "AGENTICML_OFFLINE", "AGENTICML_BACKENDS_OFFLINE")
S3_CALLS = ("list_buckets", "head_bucket")

OFFLINE_MODES = [
    pytest.param({"AMLAS_OFFLINE": "1"}, id="AMLAS_OFFLINE=1"),
    pytest.param({"AMLAS_BACKENDS_OFFLINE": "1"}, id="AMLAS_BACKENDS_OFFLINE=1"),
]
ONLINE_MODES = [
    pytest.param({}, id="flags-unset"),
    pytest.param({"AMLAS_OFFLINE": "0", "AMLAS_BACKENDS_OFFLINE": "0"}, id="flags-0"),
]
BUCKETS = [pytest.param(BUCKET, id="bucket"), pytest.param("", id="no-bucket")]

# Offline renderings of this repair.
BAR_S3_DISABLED = "  ⚪ S3: Disabled (offline mode)"
CLI_S3_DISABLED = "  - S3: Disabled (offline mode)"
HEALTH_S3_DISABLED = "S3: disabled (offline mode)"


# ------------------------------------------------------------------------------------------------ stub session


@dataclass
class Recorder:
    """Stub behaviour and what the stub saw."""

    no_credentials: bool = False
    list_fail: bool = False
    head_fail: bool = False
    clients: list[str] = field(default_factory=list)
    calls: list[tuple] = field(default_factory=list)


class _STS:
    def __init__(self, rec: Recorder) -> None:
        self._rec = rec

    def get_caller_identity(self):
        self._rec.calls.append(("get_caller_identity",))
        if self._rec.no_credentials:
            raise NoCredentialsError()
        return {"Account": ACCOUNT, "Arn": ARN, "UserId": "user-synthetic"}


class _S3:
    def __init__(self, rec: Recorder) -> None:
        self._rec = rec

    def list_buckets(self):
        self._rec.calls.append(("list_buckets",))
        if self._rec.list_fail:
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "ListBuckets")
        return {"Buckets": []}

    def head_bucket(self, **kwargs):
        assert set(kwargs) == {"Bucket"}, kwargs
        self._rec.calls.append(("head_bucket", kwargs["Bucket"]))
        if self._rec.head_fail:
            raise ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadBucket")
        return {}


class _Bedrock:
    def __init__(self, rec: Recorder) -> None:
        self._rec = rec


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Clean flag and AWS selector environment; no shared AWS files; cwd in a temporary folder."""
    for name in (
        *FLAG_NAMES,
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AMLAS_AWS_PROFILE",
        "AGENTICML_AWS_PROFILE",
        "FORCE_COLOR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent-credentials"))
    monkeypatch.chdir(tmp_path)
    return monkeypatch


def _stub(monkeypatch, *, bucket: str, **behaviour) -> tuple[Recorder, Settings]:
    rec = Recorder(**behaviour)

    class Session:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def client(self, name, **kwargs):
            rec.clients.append(name)
            return {"sts": _STS, "s3": _S3, "bedrock-runtime": _Bedrock}[name](rec)

    monkeypatch.setattr("boto3.Session", Session)
    monkeypatch.setattr(
        "boto3.client", lambda *a, **k: pytest.fail("health code built a default-session client")
    )
    settings = Settings()
    settings.aws.region = REGION
    settings.aws.s3_bucket = bucket
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    return rec, settings


def _set_mode(monkeypatch, mode: dict) -> None:
    for name, value in mode.items():
        monkeypatch.setenv(name, value)


def _assert_no_s3(rec: Recorder) -> None:
    assert "s3" not in rec.clients, f"offline health check created an S3 client: clients={rec.clients}"
    sent = [call for call in rec.calls if call[0] in S3_CALLS]
    assert not sent, f"offline health check sent S3 calls: {sent}"


# ------------------------------------------------------------------------------------------------ surfaces


def _health(settings):
    from amlas.config.health import check_aws_health

    return check_aws_health(settings)


def _bar_lines() -> tuple[list[str], list[str], str]:
    """Run the real widget worker on mount and on ``refresh_health``; return both line sets and the display."""
    from textual.app import App
    from textual.widgets import Static

    from amlas.tui.widgets.status_bar import SystemHealthWidget

    class HealthApp(App):
        def compose(self):
            yield SystemHealthWidget()

    async def scenario():
        app = HealthApp()
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            widget = app.query_one(SystemHealthWidget)
            mounted = list(widget._health_lines)
            widget.refresh_health()
            await app.workers.wait_for_complete()
            await pilot.pause()
            refreshed = list(widget._health_lines)
            shown = str(widget.query_one("#health-content", Static).content)
        return mounted, refreshed, shown

    return asyncio.run(scenario())


def _bar() -> list[str]:
    """The three AWS/Bedrock/S3 lines of the real status bar refresh (mount and refresh_health agree)."""
    mounted, refreshed, shown = _bar_lines()
    # The fourth line reports free disk space, which may change between the two refreshes.
    assert len(mounted) == 4 and mounted[3].startswith("  \U0001f7e2 Disk: "), mounted
    assert len(refreshed) == 4 and refreshed[3].startswith("  \U0001f7e2 Disk: "), refreshed
    assert mounted[:3] == refreshed[:3], (mounted, refreshed)
    assert shown == "\n".join(refreshed)
    return refreshed[:3]


def _slash_health(settings):
    from amlas.tui.chat.engine import ChatEngine

    engine = object.__new__(ChatEngine)
    engine.settings = settings
    return asyncio.run(engine._cmd_health([]))


def _cli(monkeypatch, *args: str) -> str:
    from click.testing import CliRunner

    import amlas.cli.main as cli_main

    # The group callback points the process error log at a file and replaces sys.excepthook; not under test here.
    monkeypatch.setattr(cli_main, "_install_error_surface", lambda: None)
    result = CliRunner().invoke(cli_main.cli, ["config", "health", *args])
    assert result.exit_code == 0, (result.exit_code, result.output, result.exception)
    return re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)


def _cli_json(monkeypatch) -> dict:
    return json.loads(_cli(monkeypatch, "--json"))


def _cli_text(monkeypatch) -> list[str]:
    return _cli(monkeypatch).splitlines()


# ------------------------------------------------------------------------------------------------ A1 offline


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_check_creates_no_s3_client(env, mode, bucket):
    rec, settings = _stub(env, bucket=bucket)
    _set_mode(env, mode)
    status = _health(settings)
    _assert_no_s3(rec)
    assert rec.clients == ["sts", "bedrock-runtime"]
    assert rec.calls == [("get_caller_identity",)]
    assert status.s3_disabled is True
    assert (status.aws_connected, status.account_id, status.bedrock_available) == (True, ACCOUNT, True)
    assert (status.s3_available, status.s3_bucket_accessible) == (False, False)
    assert status.errors == {} and status.error == ""


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_status_bar_refresh_shows_s3_disabled(env, mode, bucket):
    rec, _ = _stub(env, bucket=bucket)
    _set_mode(env, mode)
    lines = _bar()
    _assert_no_s3(rec)
    assert rec.clients == ["sts", "bedrock-runtime"] * 2  # mount + refresh_health
    assert lines == [
        f"  \U0001f7e2 AWS: Connected — {ACCOUNT}",
        f"  \U0001f7e2 Bedrock: Available ({REGION})",
        BAR_S3_DISABLED,
    ]
    assert "disabled" in lines[2].lower()
    assert (
        "Access denied" not in lines[2] and "No credentials" not in lines[2] and "\U0001f534" not in lines[2]
    )


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_slash_health_shows_s3_disabled(env, mode, bucket):
    rec, settings = _stub(env, bucket=bucket)
    _set_mode(env, mode)
    response = _slash_health(settings)
    _assert_no_s3(rec)
    assert response.action == "health_shown"
    assert response.data == {"connected": True}
    assert response.message == (
        f"\U0001f49a **AWS Health**\n\n  Connected: True\n  Account: {ACCOUNT}\n  Bedrock: True | {HEALTH_S3_DISABLED}"
    )


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_config_health_text_shows_s3_disabled(env, mode, bucket):
    rec, _ = _stub(env, bucket=bucket)
    _set_mode(env, mode)
    lines = _cli_text(env)
    _assert_no_s3(rec)
    assert lines == _connected_cli(CLI_S3_DISABLED)
    assert not any("S3: Access error" in line for line in lines)


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_config_health_json_shows_s3_disabled(env, mode, bucket):
    rec, _ = _stub(env, bucket=bucket)
    _set_mode(env, mode)
    data = _cli_json(env)
    _assert_no_s3(rec)
    want = _json(s3_bucket=bucket, s3_available=False, s3_bucket_accessible=False)
    want["s3_disabled"] = True
    assert list(data) == list(want)
    assert data == want
    assert "S3: Access error" not in json.dumps(data)


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", OFFLINE_MODES)
def test_offline_without_credentials_shows_s3_disabled(env, mode, bucket):
    rec, settings = _stub(env, bucket=bucket, no_credentials=True)
    _set_mode(env, mode)

    status = _health(settings)
    assert (status.aws_connected, status.error) == (False, "No AWS credentials found")
    assert getattr(status, "s3_disabled", False) is True, (
        "offline result without credentials does not report S3 disabled"
    )

    assert _bar() == [
        "  \U0001f534 AWS: No AWS credentials found",
        "  \U0001f7e1 Bedrock: No credentials",
        BAR_S3_DISABLED,
    ]
    assert _slash_health(settings).message == (
        "\U0001f534 **AWS Health**\n\n  Connected: False\n  Not connected: No AWS credentials found\n"
        f"  Bedrock: False | {HEALTH_S3_DISABLED}"
    )
    assert _cli_text(env) == [
        "",
        "AWS Health Check",
        "",
        "  ✗ AWS Not Connected: No AWS credentials found",
        CLI_S3_DISABLED,
        "",
        "  Tip: Set AWS_PROFILE env var or configure ~/.aws/credentials",
    ]
    want = _json(
        aws_connected=False,
        account_id="",
        bedrock_available=False,
        s3_available=False,
        s3_bucket=bucket,
        s3_bucket_accessible=False,
        error="No AWS credentials found",
    )
    want["s3_disabled"] = True
    assert _cli_json(env) == want
    _assert_no_s3(rec)


def _bedrock_views(env, settings) -> tuple:
    status = _health(settings)
    bar = _bar()[1]
    slash = _slash_health(settings).message.splitlines()[-1].split(" | ")[0]
    text = [line for line in _cli_text(env) if "Bedrock" in line]
    data = _cli_json(env)
    return (
        status.bedrock_available,
        status.errors.get("bedrock"),
        bar,
        slash,
        text,
        data["bedrock_available"],
        data["bedrock_region"],
        data["errors"].get("bedrock"),
    )


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("mode", [*OFFLINE_MODES, *ONLINE_MODES])
def test_bedrock_result_does_not_depend_on_s3(env, mode, bucket):
    views = []
    for s3_fails in (True, False):
        rec, settings = _stub(env, bucket=bucket, list_fail=s3_fails, head_fail=s3_fails)
        _set_mode(env, mode)
        views.append(_bedrock_views(env, settings))
        if "1" in mode.values():
            _assert_no_s3(rec)
        else:
            assert "s3" in rec.clients
    assert views[0] == views[1]
    assert views[0] == (
        True,
        None,
        f"  \U0001f7e2 Bedrock: Available ({REGION})",
        "  Bedrock: True",
        [f"  ✓ Bedrock: Available ({REGION})"],
        True,
        REGION,
        None,
    )


# ------------------------------------------------------------------------------------------------ A2 online pins


def _connected_cli(s3_line: str) -> list[str]:
    return [
        "",
        "AWS Health Check",
        "",
        "  ✓ AWS Connected",
        f"    Account: {ACCOUNT}",
        "    Profile: default chain",
        f"    Region:  {REGION}",
        f"    ARN:     {ARN}",
        "",
        f"  ✓ Bedrock: Available ({REGION})",
        s3_line,
        "",
    ]


def _json(**overrides) -> dict:
    """Today's ``config health --json`` keys, in order, for a connected stub with a bucket."""
    base = {
        "aws_connected": True,
        "account_id": ACCOUNT,
        "profile": "default chain",
        "region": REGION,
        "bedrock_available": True,
        "bedrock_region": REGION,
        "s3_available": True,
        "s3_bucket": BUCKET,
        "s3_bucket_accessible": True,
        "error": "",
        "errors": {},
    }
    base.update(overrides)
    return base


_CONNECTED = [f"  \U0001f7e2 AWS: Connected — {ACCOUNT}", f"  \U0001f7e2 Bedrock: Available ({REGION})"]
_ALL_S3 = ["sts", "bedrock-runtime", "s3"]
_LIST = [("get_caller_identity",), ("list_buckets",)]
_LIST_HEAD = [*_LIST, ("head_bucket", BUCKET)]


def _connected_msg(s3: bool) -> str:
    return f"\U0001f49a **AWS Health**\n\n  Connected: True\n  Account: {ACCOUNT}\n  Bedrock: True | S3: {s3}"


ONLINE_CASES = {
    "bucket-accessible": dict(
        stub=dict(bucket=BUCKET),
        clients=_ALL_S3,
        calls=_LIST_HEAD,
        bar=[*_CONNECTED, f"  \U0001f7e2 S3: {BUCKET}"],
        slash=_connected_msg(True),
        text=_connected_cli(f"  ✓ S3 Bucket: {BUCKET}"),
        json=_json(),
    ),
    "bucket-not-accessible": dict(
        stub=dict(bucket=BUCKET, head_fail=True),
        clients=_ALL_S3,
        calls=_LIST_HEAD,
        bar=[*_CONNECTED, f"  \U0001f7e1 S3: Bucket not accessible ({BUCKET})"],
        slash=_connected_msg(True),
        text=_connected_cli(f"  ! S3 Bucket: {BUCKET} (not accessible)"),
        json=_json(s3_bucket_accessible=False, errors={"s3_bucket": f"Cannot access bucket: {BUCKET}"}),
    ),
    "no-bucket-configured": dict(
        stub=dict(bucket=""),
        clients=_ALL_S3,
        calls=_LIST,
        bar=[*_CONNECTED, "  \U0001f7e1 S3: No bucket configured"],
        slash=_connected_msg(True),
        text=_connected_cli("  ! S3: No bucket configured"),
        json=_json(s3_bucket=""),
    ),
    "access-denied-bucket": dict(
        stub=dict(bucket=BUCKET, list_fail=True),
        clients=_ALL_S3,
        calls=_LIST,
        bar=[*_CONNECTED, "  \U0001f534 S3: Access denied"],
        slash=_connected_msg(False),
        text=_connected_cli("  ✗ S3: Access error"),
        json=_json(s3_available=False, s3_bucket_accessible=False, errors={"s3": S3_DENIED}),
    ),
    "access-denied-no-bucket": dict(
        stub=dict(bucket="", list_fail=True),
        clients=_ALL_S3,
        calls=_LIST,
        bar=[*_CONNECTED, "  \U0001f534 S3: Access denied"],
        slash=_connected_msg(False),
        text=_connected_cli("  ✗ S3: Access error"),
        json=_json(s3_bucket="", s3_available=False, s3_bucket_accessible=False, errors={"s3": S3_DENIED}),
    ),
    "no-credentials": dict(
        stub=dict(bucket=BUCKET, no_credentials=True),
        clients=["sts"],
        calls=[("get_caller_identity",)],
        bar=[
            "  \U0001f534 AWS: No AWS credentials found",
            "  \U0001f7e1 Bedrock: No credentials",
            "  \U0001f7e1 S3: No credentials",
        ],
        slash=(
            "\U0001f534 **AWS Health**\n\n  Connected: False\n  Not connected: No AWS credentials found\n"
            "  Bedrock: False | S3: False"
        ),
        text=[
            "",
            "AWS Health Check",
            "",
            "  ✗ AWS Not Connected: No AWS credentials found",
            "",
            "  Tip: Set AWS_PROFILE env var or configure ~/.aws/credentials",
        ],
        json=_json(
            aws_connected=False,
            account_id="",
            bedrock_available=False,
            s3_available=False,
            s3_bucket_accessible=False,
            error="No AWS credentials found",
        ),
    ),
}


@pytest.mark.parametrize("case", list(ONLINE_CASES))
@pytest.mark.parametrize("mode", ONLINE_MODES)
def test_online_check_calls_and_status_bar_lines_unchanged(env, mode, case):
    want = ONLINE_CASES[case]
    rec, settings = _stub(env, **want["stub"])
    _set_mode(env, mode)
    status = _health(settings)
    assert rec.clients == want["clients"]
    assert rec.calls == want["calls"]
    assert getattr(status, "s3_disabled", False) is False

    rec.clients.clear()
    rec.calls.clear()
    assert _bar() == want["bar"]
    assert rec.clients == want["clients"] * 2  # mount + refresh_health
    assert rec.calls == want["calls"] * 2


@pytest.mark.parametrize("case", list(ONLINE_CASES))
@pytest.mark.parametrize("mode", ONLINE_MODES)
def test_online_slash_health_message_unchanged(env, mode, case):
    want = ONLINE_CASES[case]
    rec, settings = _stub(env, **want["stub"])
    _set_mode(env, mode)
    response = _slash_health(settings)
    assert response.message == want["slash"]
    assert response.action == "health_shown"
    assert response.data == {"connected": case != "no-credentials"}
    assert rec.calls == want["calls"]


@pytest.mark.parametrize("case", list(ONLINE_CASES))
@pytest.mark.parametrize("mode", ONLINE_MODES)
def test_online_config_health_text_and_json_unchanged(env, mode, case):
    want = ONLINE_CASES[case]
    rec, _ = _stub(env, **want["stub"])
    _set_mode(env, mode)
    assert _cli_text(env) == want["text"]
    data = _cli_json(env)
    assert list(data) == list(want["json"])
    assert data == want["json"]
    assert rec.calls == want["calls"] * 2


# ------------------------------------------------------------------------------------------------ A3 flag parity


@pytest.mark.parametrize(
    "value",
    ["1", "true", "yes", "TRUE", " 1 ", "0", "false", "", None],
    ids=["1", "true", "yes", "TRUE", "space-1-space", "0", "false", "empty", "unset"],
)
@pytest.mark.parametrize("name", ["AMLAS_OFFLINE", "AMLAS_BACKENDS_OFFLINE"])
def test_health_offline_answer_equals_registry_predicate(env, name, value):
    from amlas.backends import registry

    rec, settings = _stub(env, bucket=BUCKET)
    if value is not None:
        env.setenv(name, value)
    offline = registry._running_offline()
    assert offline == (value is not None and value.strip().lower() in ("1", "true", "yes"))
    status = _health(settings)
    assert ("s3" not in rec.clients) == offline, (name, value, offline, rec.clients)
    assert getattr(status, "s3_disabled", False) == offline


@pytest.mark.parametrize("answer", [True, False])
def test_health_reads_the_registry_predicate_at_call_time(env, answer):
    rec, settings = _stub(env, bucket=BUCKET)
    env.setattr("amlas.backends.registry._running_offline", lambda: answer)
    status = _health(settings)
    assert ("s3" not in rec.clients) == answer, rec.clients
    assert getattr(status, "s3_disabled", False) == answer
