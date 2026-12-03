"""The adapter's view of a fine-tune job description drops the service default `UseReservedCapacity` false.

A newer AWS client library than the locked botocore 1.43.127 returns `ResourceConfig.UseReservedCapacity` with
the value false in the description of a job whose request never held that name. `_native_request_view` drops it
only when the stored request did not hold it, only for the exact boolean false, and keeps a recorded value for the
exact comparison. A described true or any non-boolean value stays in the view: it is a setting the run did not send,
`status()` refuses it through the comparison, and in `_other_request` the comparison with the recorded request
decides, as for every other value the view keeps.

The descriptions here are synthetic and take the real shape of a preference-list fine-tune description: the
request fields, the four service defaults (`EnableSageMakerMetricsTimeSeries` false, `KmsKeyId` empty,
`RecordWrapperType` "None", `UseReservedCapacity` false), the selected instance and the service's own top-level
names. Strict installed-SDK fakes, no AWS call.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta

import pytest
from test_qwen_sft_backend import ACCOUNT, SESSION, backend, catalog, described_resource_config
from test_qwen_sft_durable_submission import durable, submit

from amlas.backends.adapters.qwen_sft import SageMakerQwenSftBackend, _native_request_view
from amlas.backends.types import JobState
from amlas.control_plane.normal_run_checkpoint import _other_request

ABSENT = object()
FIXED_TYPE = {"InstanceCount": 1, "InstanceType": "ml.g6e.4xlarge", "VolumeSizeInGB": 100}
START = datetime(2026, 1, 5, 9, 0, 0, tzinfo=UTC)
STATUSES = ("Starting", "Pending", "Downloading", "Training", "Uploading", "Completed")


def _transitions(*statuses):
    return [
        {
            "Status": status,
            "StartTime": START + timedelta(minutes=index),
            "EndTime": START + timedelta(minutes=index + 1),
            "StatusMessage": "neutral status message",
        }
        for index, status in enumerate(statuses)
    ]


def description(request, arn, *, reserved=False, state="Completed", secondary="Completed"):
    """A synthetic DescribeTrainingJob answer of the real shape for the stored request `request`.

    `reserved` is the described `ResourceConfig.UseReservedCapacity`; ABSENT leaves the name out.
    """
    desc = {key: copy.deepcopy(value) for key, value in request.items() if key != "Tags"}
    desc["AlgorithmSpecification"]["EnableSageMakerMetricsTimeSeries"] = False
    desc["OutputDataConfig"]["KmsKeyId"] = ""
    for channel in desc["InputDataConfig"]:
        channel["RecordWrapperType"] = "None"
    resource = described_resource_config(request["ResourceConfig"])
    resource.pop("UseReservedCapacity", None)
    if reserved is not ABSENT:
        resource["UseReservedCapacity"] = reserved
    desc["ResourceConfig"] = resource
    desc.update(
        BillableTimeInSeconds=1800,
        CreationTime=START,
        EnableManagedSpotTraining=False,
        LastModifiedTime=START + timedelta(minutes=40),
        ModelArtifacts={
            "S3ModelArtifacts": request["OutputDataConfig"]["S3OutputPath"]
            + "/"
            + request["TrainingJobName"]
            + "/output/model"
        },
        ProfilingStatus="Disabled",
        SecondaryStatus=secondary,
        SecondaryStatusTransitions=_transitions(*STATUSES[: STATUSES.index(secondary) + 1]),
        TrainingEndTime=START + timedelta(minutes=35),
        TrainingJobArn=arn,
        TrainingJobStatus=state,
        TrainingStartTime=START + timedelta(minutes=5),
        TrainingTimeInSeconds=1800,
    )
    return desc


def observe(*, reserved=False, stored_resource=None, state="Completed", secondary="Completed", change=None):
    """Drive SFT `status()` over one synthetic description; the request and the answer stay unchanged."""
    adapter, native, _s3, inputs = backend()
    handle = adapter.submit(inputs=inputs, catalog=catalog(), recipe_id="fit_v1", runtime_session_id=SESSION)
    if stored_resource is not None:
        handle.extra["request"]["ResourceConfig"] = copy.deepcopy(stored_resource)
    request = handle.extra["request"]
    response = description(request, handle.arn, reserved=reserved, state=state, secondary=secondary)
    if change is not None:
        change(response)
    native.describe_training_job = lambda **_kw: response
    request_before, response_before = copy.deepcopy(request), copy.deepcopy(response)
    status = adapter.status(handle)
    assert handle.extra["request"] == request_before
    assert response == response_before
    return status, request, response


def stored_with_reserved(value):
    """The run's own preference-list ResourceConfig, as if the request had recorded UseReservedCapacity."""
    adapter, native, _s3, inputs = backend()
    adapter.submit(inputs=inputs, catalog=catalog(), recipe_id="fit_v1", runtime_session_id=SESSION)
    stored = copy.deepcopy(native.calls[0]["ResourceConfig"])
    assert "InstancePreferences" in stored and "UseReservedCapacity" not in stored
    stored["UseReservedCapacity"] = value
    return stored


def restore(reserved):
    """Submit through the durable path, then restore in a new adapter over one synthetic description."""
    _adapter, native, s3, inputs, campaign, binding, _table = parts = durable()
    handle = submit(parts)
    assert handle.extra["submission_state"] == "accepted"
    request = native.calls[0]
    assert "InstancePreferences" in request["ResourceConfig"]
    assert "UseReservedCapacity" not in request["ResourceConfig"]
    assert handle.arn == "arn:aws:sagemaker:us-west-2:" + ACCOUNT + ":training-job/" + handle.id
    response = description(request, handle.arn, reserved=reserved, state="InProgress", secondary="Training")
    native.describe_training_job = lambda **_kw: response
    reservation = campaign.load_original(binding, handle.id)
    fresh = SageMakerQwenSftBackend(sagemaker_client=native, s3_client=s3)
    restored = fresh.restore_original(reservation, fresh_inputs=inputs)
    assert restored.id == handle.id and restored.arn == handle.arn
    assert len(native.calls) == 1
    return fresh, restored


def test_the_synthetic_description_has_the_real_shape():
    _status, request, response = observe()
    assert "InstancePreferences" in request["ResourceConfig"]
    assert "UseReservedCapacity" not in request["ResourceConfig"]
    assert {
        "BillableTimeInSeconds",
        "CreationTime",
        "EnableManagedSpotTraining",
        "LastModifiedTime",
        "ModelArtifacts",
        "ProfilingStatus",
        "SecondaryStatus",
        "SecondaryStatusTransitions",
        "TrainingEndTime",
        "TrainingJobArn",
        "TrainingJobStatus",
        "TrainingStartTime",
        "TrainingTimeInSeconds",
    } <= set(response)
    assert response["AlgorithmSpecification"]["EnableSageMakerMetricsTimeSeries"] is False
    assert response["OutputDataConfig"]["KmsKeyId"] == ""
    assert all(channel["RecordWrapperType"] == "None" for channel in response["InputDataConfig"])
    assert {"SelectedInstanceCount", "SelectedInstanceType"} <= set(response["ResourceConfig"])
    assert response["ResourceConfig"]["UseReservedCapacity"] is False
    assert response["TrainingJobArn"].split(":")[4] == ACCOUNT


@pytest.mark.parametrize(
    "state,secondary,expected",
    [
        ("Completed", "Completed", JobState.SUCCEEDED),
        ("InProgress", "Training", JobState.RUNNING),
        ("Failed", "Training", JobState.FAILED),
        ("Stopped", "Training", JobState.STOPPED),
    ],
)
def test_reserved_capacity_false_reads_as_the_runs_own_job_in_status(state, secondary, expected):
    status, _request, response = observe(state=state, secondary=secondary)
    assert status.state is expected
    assert status.raw["ResourceConfig"] == response["ResourceConfig"]
    assert status.raw["ResourceConfig"]["UseReservedCapacity"] is False
    assert status.detail == "SelectedInstanceType=ml.g6e.16xlarge SelectedInstanceCount=1"


def test_reserved_capacity_false_reads_as_the_runs_own_job_in_restore():
    fresh, restored = restore(False)
    assert restored.extra["restoration_status"] == "verified"
    assert restored.extra["submission_state"] == "accepted"
    status = fresh.status(restored)
    assert status.state is JobState.RUNNING
    assert status.raw["ResourceConfig"]["UseReservedCapacity"] is False


def kept_reserved_capacity(response, request):
    """The described UseReservedCapacity as `_native_request_view` leaves it in its ResourceConfig."""
    return _native_request_view(response, request)["ResourceConfig"]["UseReservedCapacity"]


def test_reserved_capacity_true_is_a_setting_the_run_did_not_send():
    status, request, response = observe(reserved=True)
    assert status.state is JobState.UNKNOWN
    kept = kept_reserved_capacity(response, request)
    assert type(kept) is bool and kept is True


def test_reserved_capacity_true_does_not_verify_the_restore():
    fresh, restored = restore(True)
    assert restored.extra["restoration_status"] == "unresolved"
    assert fresh.status(restored).state is JobState.UNKNOWN


@pytest.mark.parametrize("value", [None, "false", "False", 0, 0.0, "", [], {}, [False]])
def test_non_boolean_reserved_capacity_is_refused(value):
    """The view keeps the value (0 and 0.0 are not false by identity); `status()` refuses it in the comparison."""
    status, request, response = observe(reserved=value)
    assert status.state is JobState.UNKNOWN
    kept = kept_reserved_capacity(response, request)
    assert type(kept) is type(value) and kept == value


def test_the_view_drops_only_reserved_capacity_false():
    _status, request, response = observe()
    view = _native_request_view(response, request)
    assert view["ResourceConfig"] == request["ResourceConfig"]
    assert response["ResourceConfig"]["UseReservedCapacity"] is False
    assert response["ResourceConfig"]["SelectedInstanceType"] == "ml.g6e.16xlarge"


def test_another_name_beside_reserved_capacity_false_still_refuses():
    def future(desc):
        desc["ResourceConfig"]["UnknownFutureField"] = "x"

    status, _request, _response = observe(change=future)
    assert status.state is JobState.UNKNOWN


@pytest.mark.parametrize(
    "described,expected",
    [(False, JobState.SUCCEEDED), (True, JobState.UNKNOWN), (ABSENT, JobState.UNKNOWN)],
)
def test_a_recorded_reserved_capacity_false_is_compared_as_before(described, expected):
    status, request, _response = observe(reserved=described, stored_resource=stored_with_reserved(False))
    assert request["ResourceConfig"]["UseReservedCapacity"] is False
    assert status.state is expected


@pytest.mark.parametrize(
    "described,expected",
    [(True, JobState.SUCCEEDED), (False, JobState.UNKNOWN), (ABSENT, JobState.UNKNOWN)],
)
def test_a_recorded_reserved_capacity_true_is_compared_as_before(described, expected):
    status, _request, _response = observe(reserved=described, stored_resource=stored_with_reserved(True))
    assert status.state is expected


@pytest.mark.parametrize(
    "described,expected",
    [
        (False, JobState.SUCCEEDED),
        (ABSENT, JobState.SUCCEEDED),
        (True, JobState.UNKNOWN),
        (None, JobState.UNKNOWN),
        ("false", JobState.UNKNOWN),
        (0, JobState.UNKNOWN),
    ],
)
def test_a_fixed_type_request_drops_only_reserved_capacity_false(described, expected):
    status, request, _response = observe(reserved=described, stored_resource=FIXED_TYPE)
    assert "InstancePreferences" not in request["ResourceConfig"]
    assert status.state is expected
    if expected is not JobState.UNKNOWN:
        assert status.detail == ""


@pytest.mark.parametrize(
    "extra",
    [
        {"SelectedInstanceType": "ml.g6e.4xlarge", "SelectedInstanceCount": 1},
        {"SelectedInstanceType": "ml.g6e.4xlarge"},
        {"SelectedInstanceCount": 1},
        {"InstancePreferences": [{"InstanceType": "ml.g6e.4xlarge"}]},
    ],
)
def test_a_fixed_type_request_with_reserved_capacity_false_keeps_its_refusals(extra):
    def add(desc):
        desc["ResourceConfig"].update(copy.deepcopy(extra))

    status, _request, _response = observe(stored_resource=FIXED_TYPE, change=add)
    assert status.state is JobState.UNKNOWN


def test_a_name_only_in_the_description_is_still_no_proof_of_another_request():
    """`_other_request` reads the same view: the dropped false is no difference and hides none."""
    _status, request, response = observe()
    arn = response["TrainingJobArn"]
    assert _other_request(response, request, arn) is False
    changed = copy.deepcopy(response)
    changed["ResourceConfig"]["VolumeSizeInGB"] = 200
    assert _other_request(changed, request, arn) is True


@pytest.mark.parametrize("value,expected", [(True, True), ("false", True), (0, True), (None, False)])
def test_a_kept_reserved_capacity_beside_a_recorded_difference_marks_another_request(value, expected):
    """The view keeps any value other than false, so in `_other_request` the comparison with the request decides.

    The kept name is one the request did not record and is not read, so the differing recorded VolumeSizeInGB marks
    another request; a null under that name makes the description incomplete in `_recorded_differs`: False.
    """
    _status, request, response = observe(reserved=value)
    changed = copy.deepcopy(response)
    changed["ResourceConfig"]["VolumeSizeInGB"] = 200
    assert _other_request(changed, request, response["TrainingJobArn"]) is expected


@pytest.mark.parametrize("value", [None, [], "UseReservedCapacity"])
def test_a_resource_config_that_is_no_mapping_is_returned_unchanged_and_still_refuses(value):
    """The drop applies to mappings only: the view returns another value unchanged, and `status()` still refuses it."""
    _status, request, response = observe()
    changed = copy.deepcopy(response)
    changed["ResourceConfig"] = copy.deepcopy(value)
    assert _native_request_view(changed, request)["ResourceConfig"] == value

    def replace(desc):
        desc["ResourceConfig"] = copy.deepcopy(value)

    status, _request, _response = observe(change=replace)
    assert status.state is JobState.UNKNOWN


@pytest.mark.parametrize("value", [None, [], "text"])
def test_a_stored_resource_config_that_is_no_mapping_keeps_the_description_and_marks_no_other_request(value):
    """The drop needs a stored mapping too: the view keeps the described ResourceConfig, and `_other_request` answers
    False without a raise, because the described ResourceConfig has another type than the recorded one."""
    _status, request, response = observe()
    stored = copy.deepcopy(request)
    stored["ResourceConfig"] = copy.deepcopy(value)
    assert _native_request_view(response, stored)["ResourceConfig"] == response["ResourceConfig"]
    assert _other_request(response, stored, response["TrainingJobArn"]) is False
