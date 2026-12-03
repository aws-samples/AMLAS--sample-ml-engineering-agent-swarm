"""What goes to the guardrail for a final answer, and what the report stores for it.

With the guardrail on, the input check sends each input text on its own to the guardrail's input side
(``ApplyGuardrail`` with ``source`` ``INPUT``): the prompt, earlier messages, tool results. The model's answer is
not one of them, and neither are the system prompt, the tool definitions or the arguments of a tool call that the
model writes within the turn. The answer goes to the guardrail only inside its own model call: the product binds
the guardrail to the ``BedrockModel`` it builds for the run's agent, so every model call of the run's agent carries
``guardrailConfig`` with the trace ``enabled`` by default and no ``guardContent`` block. The guardrail's report on
that call comes back as a trace. The turn's ``guardrail_assessment`` keeps the content-filter and personal-data
records of every trace of the turn:

- a trace that names no such record, in the recorded shape of a call that was not stopped
  (``RECORDED_UNSTOPPED``), is stored as ``assessment_status`` ``unavailable``, ``action`` ``UNKNOWN`` and no records;
- a trace whose ``guardrail`` object holds an assessment that cannot be read is stored as ``invalid`` and
  ``UNKNOWN``, keeping the records of the turn's other traces; a trace without a ``guardrail`` object counts as one
  that names no record;
- a personal-data entity that the guardrail masked in the answer, in the recorded shape, is stored as one record
  with direction ``OUTPUT``; the input assessment of that shape holds only details and metrics, so the status is
  ``partial`` and the summary ``action`` ``UNKNOWN``;
- with the trace ``disabled`` no trace comes back, and the report has no ``guardrail_assessment``.

The module has its own ``BedrockRuntime`` client: the strict neutral ``ApplyGuardrail`` fixture of
``test_input_admission_owned_transport.py`` plus one replayed model response stream per call to the SDK's real
``BedrockModel``, as in ``test_bedrock_guardrail_stop_without_trace.py``. The recorded trace shapes come from
``test_held_report_guardrail_assessment.py``. Every text is neutral; there is no provider, guard or network call.
Fixtures establish source behaviour, not native guardrail classification, native storage or a deployed run.
The last case keeps the README paragraph "Does the guardrail check the model's answer." in step with these cases.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_held_report_guardrail_assessment as held
from bedrock_agentcore.runtime.context import BedrockAgentCoreContext
from strands import tool
from strands.models.bedrock import BedrockModel
from test_input_admission_connection_lifecycle import GUARD
from test_input_admission_owned_transport import ReusablePoolTransport
from test_normal_run_checkpoint import SESSION, decoded
from test_runtime_prompt_entry import inert_runtime_setup  # noqa: F401

from amlas import api
from amlas import app as runtime
from amlas.config.guardrails import guardrail_model_kwargs
from amlas.config.settings import Settings
from amlas.tui.chat import tool_binding_backend as binding

pytest_plugins = ("test_normal_run_checkpoint",)

PROMPT = "Ordinary neutral question about a public dataset."
ANSWER = "Ordinary neutral final answer."
MASKED_ANSWER = "Ordinary neutral final answer for {EMAIL}."
FACTS = "ordinary neutral lookup facts"
TOPIC = "ordinary neutral topic"
TOOL_DESCRIPTION = "Return ordinary neutral facts about a topic."
EMAIL_MASKED = {"type": "EMAIL", "match": "neutral", "action": "ANONYMIZED", "detected": True}
# The recorded shape of a stopped call with the entity masked instead of blocked: the input assessment holds only
# details and metrics, the output assessment holds them and the entity, and the policy has no ``regexes`` key.
RECORDED_MASKED_IN_THE_ANSWER = {
    "guardrail": {
        "actionReason": "No action.\nGuardrail masked.",
        "inputAssessment": {"fixtureguardrail": held.ONLY_DETAILS_AND_METRICS},
        "outputAssessments": {
            "fixtureguardrail": [
                {
                    **held.ONLY_DETAILS_AND_METRICS,
                    "sensitiveInformationPolicy": {"piiEntities": [EMAIL_MASKED]},
                }
            ]
        },
    }
}
# Guardrail findings in a form the runtime cannot read: an output assessment entry that is not a list.
UNREADABLE = {
    "guardrail": {"actionReason": "No action.", "outputAssessments": {"fixtureguardrail": "neutral"}}
}
NO_RECORD = {"schema_version": 1, "assessment_status": "unavailable", "action": "UNKNOWN", "records": []}
UNREADABLE_RECORD = {"schema_version": 1, "assessment_status": "invalid", "action": "UNKNOWN", "records": []}
ONE_CALL = [(ANSWER, "end_turn")]
TOOL_CYCLE = ["tool", (ANSWER, "end_turn")]


@tool
def ordinary_lookup(topic: str) -> str:
    """Return ordinary neutral facts about a topic.

    Args:
        topic: The ordinary topic to look up.
    """
    return FACTS


class BedrockRuntime(ReusablePoolTransport):
    """The one ``bedrock-runtime`` client: the strict input-check fixture plus a replayed model stream.

    Each ``converse_stream`` call takes the next scripted step: a tool use, or the answer with its stop reason.
    Every call returns ``trace`` in its metadata unless ``trace`` is ``None``; a tuple gives one trace per call.
    """

    meta = SimpleNamespace(region_name="us-west-2")

    def __init__(self, steps, trace):
        super().__init__()
        self.steps, self.trace, self.requests = list(steps), trace, []

    def converse_stream(self, **request):
        self.requests.append(copy.deepcopy(request))
        step = self.steps[len(self.requests) - 1]
        if step == "tool":
            use = {"toolUseId": "ordinary-use", "name": "ordinary_lookup"}
            body = [
                {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": use}}},
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"toolUse": {"input": json.dumps({"topic": TOPIC})}},
                    }
                },
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {"messageStop": {"stopReason": "tool_use"}},
            ]
        else:
            text, stop = step
            body = [
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": text}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {"messageStop": {"stopReason": stop}},
            ]
        metadata = {
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 1},
        }
        trace = self.trace[len(self.requests) - 1] if type(self.trace) is tuple else self.trace
        if trace is not None:
            metadata["trace"] = copy.deepcopy(trace)
        return {"stream": iter([{"messageStart": {"role": "assistant"}}, *body, {"metadata": metadata}])}


def guardrail_on(monkeypatch, trace_mode=None):
    """Synthetic settings that turn the guardrail on; the trace mode stays the product default unless named."""
    monkeypatch.setenv("AMLAS_GUARDRAIL_ID", GUARD)
    monkeypatch.setenv("AMLAS_GUARDRAIL_VERSION", "DRAFT")
    monkeypatch.delenv("AMLAS_GUARDRAIL_ENABLED", raising=False)
    if trace_mode is None:
        monkeypatch.delenv("AMLAS_GUARDRAIL_TRACE", raising=False)
    else:
        monkeypatch.setenv("AMLAS_GUARDRAIL_TRACE", trace_mode)


def product_built_run(monkeypatch, steps, trace, trace_mode=None):
    """One prompt through ``api.run_prompt``; the product builds its own ``BedrockModel`` over the stub client."""
    import boto3

    guardrail_on(monkeypatch, trace_mode)
    service = BedrockRuntime(steps, trace)

    class Session:
        region_name = "us-west-2"

        def __init__(self, *args, **kwargs):
            pass

        def client(self, *args, **kwargs):
            assert "bedrock-runtime" in (*args, kwargs.get("service_name")), "unexpected live SDK boundary"
            return service

    monkeypatch.setattr(boto3, "Session", Session)
    monkeypatch.setattr(boto3, "client", lambda *a, **k: pytest.fail("unexpected provider client"))
    monkeypatch.setattr(binding, "get_safe_llm_tools", lambda: [ordinary_lookup])
    response = asyncio.run(api.run_prompt(PROMPT, settings=Settings()))
    assert len(service.requests) == len(steps), "every scripted model call was made, and no other"
    return response, service


def checked_texts(service):
    """Each input check call as (source, text): what the guardrail's input side received."""
    return [(call["source"], call["content"][0]["text"]["text"]) for call in service.calls]


def boundaries(data):
    return [(record["boundary"], record["outcome"]) for record in data["input_admission"]["records"]]


def assert_every_model_call_carries_the_guardrail(service, trace):
    for request in service.requests:
        assert request["guardrailConfig"] == {
            "guardrailIdentifier": GUARD,
            "guardrailVersion": "DRAFT",
            "trace": trace,
        }
        # No guardContent block. Per the AWS page "Include a guardrail with the Converse API", the guardrail then
        # checks the text of the messages and the text the model writes. It does not assess the system prompt,
        # and it does not evaluate tool definitions, tool results or the tool-call arguments the model writes.
        assert "guardContent" not in json.dumps(request)
        # The system prompt goes as the plain ``system`` field and the tool definitions as ``toolConfig``.
        assert system_prompt(request).strip() and tool_definitions(request)


def system_prompt(request):
    return "".join(block["text"] for block in request["system"] if "text" in block)


def tool_definitions(request):
    return [
        (entry["toolSpec"]["name"], entry["toolSpec"]["description"])
        for entry in request["toolConfig"]["tools"]
        if "toolSpec" in entry
    ]


def assert_the_input_check_read_no_system_prompt_tool_definition_or_tool_call(service):
    """The input check's texts hold none of the system prompt, the tool definitions or the model's tool call."""
    texts = [text for _, text in checked_texts(service)]
    for request in service.requests:
        system = system_prompt(request)
        assert all(system not in text for text in texts), "the system prompt is not checked"
        tools = json.dumps(request["toolConfig"], ensure_ascii=False)
        assert all(text not in tools for text in texts), "no tool definition is checked"
    assert all(TOPIC not in text and TOOL_DESCRIPTION not in text for text in texts)


@pytest.mark.parametrize("steps", [ONE_CALL, TOOL_CYCLE], ids=["one-model-call", "after-a-tool-cycle"])
@pytest.mark.usefixtures("inert_runtime_setup")
def test_the_answer_goes_to_the_guardrail_only_in_its_model_call(monkeypatch, steps):
    response, service = product_built_run(monkeypatch, steps, held.RECORDED_UNSTOPPED)
    assert response.action == "tool_agent_turn" and response.message.endswith(ANSWER)
    # The model call that wrote the answer, and any call before it, carry the guardrail with the default trace.
    assert_every_model_call_carries_the_guardrail(service, "enabled")
    assert all(
        tool_definitions(request) == [("ordinary_lookup", TOOL_DESCRIPTION)] for request in service.requests
    )
    # The input check sent the prompt and the tool result to the input side, each on its own. The answer is in
    # no ApplyGuardrail call, and no input check record is the answer's.
    sent, records = [("INPUT", PROMPT)], [("OWNER_PROMPT", "ALLOW")]
    if steps is TOOL_CYCLE:
        sent.append(("INPUT", json.dumps([{"text": FACTS}], separators=(",", ":"))))
        records.append(("TOOL_RESULT", "ALLOW"))
        # The model wrote the tool call with its argument, and the next model call carried it back as toolUse.
        uses = [
            block.get("toolUse")
            for message in service.requests[1]["messages"]
            for block in message["content"]
        ]
        uses = [use for use in uses if use]
        assert [use["input"] for use in uses] == [{"topic": TOPIC}]
    assert checked_texts(service) == sent
    assert ANSWER not in json.dumps(service.calls)
    assert_the_input_check_read_no_system_prompt_tool_definition_or_tool_call(service)
    assert boundaries(response.data) == records
    # What the report stores for the answer: the traces named no record, so the assessment has none.
    assert response.data["guardrail_assessment"] == NO_RECORD
    assert "guardrail_outcome" not in response.data


@pytest.mark.usefixtures("inert_runtime_setup")
def test_a_trace_that_cannot_be_read_is_stored_as_invalid(monkeypatch):
    response, service = product_built_run(monkeypatch, ONE_CALL, UNREADABLE)
    assert response.action == "tool_agent_turn" and response.message.endswith(ANSWER)
    assert_every_model_call_carries_the_guardrail(service, "enabled")
    assert checked_texts(service) == [("INPUT", PROMPT)]
    # The trace names no record, but its findings cannot be read: the status is invalid, not unavailable.
    assert response.data["guardrail_assessment"] == UNREADABLE_RECORD


@pytest.mark.usefixtures("inert_runtime_setup")
def test_an_unreadable_trace_keeps_the_records_of_the_other_traces_of_the_turn(monkeypatch):
    # The first call's trace names a masked entity, the second call's findings cannot be read.
    traces = (RECORDED_MASKED_IN_THE_ANSWER, UNREADABLE)
    response, service = product_built_run(monkeypatch, TOOL_CYCLE, traces)
    assert response.action == "tool_agent_turn" and response.message.endswith(ANSWER)
    assert_every_model_call_carries_the_guardrail(service, "enabled")
    assert response.data["guardrail_assessment"] == {
        **UNREADABLE_RECORD,
        "records": [{**held.EMAIL_RECORD, "action": "ANONYMIZED"}],
    }


@pytest.mark.usefixtures("inert_runtime_setup")
def test_a_trace_without_a_guardrail_object_is_stored_as_unavailable(monkeypatch):
    # A trace without a ``guardrail`` object names nothing the runtime reads: no record, and not invalid.
    response, service = product_built_run(monkeypatch, ONE_CALL, {})
    assert response.action == "tool_agent_turn" and response.message.endswith(ANSWER)
    assert_every_model_call_carries_the_guardrail(service, "enabled")
    assert response.data["guardrail_assessment"] == NO_RECORD


def test_a_later_chat_turn_carries_earlier_text_and_tool_summary_and_a_restore_reads_tool_calls():
    from amlas.tui.chat.engine import ChatEngine
    from amlas.tui.chat.models import ChatMessage
    from amlas.tui.chat.tool_binding_backend import _history_admission_texts

    # A later chat turn: the earlier answer goes back as its text plus the summary of its tool results.
    earlier = [
        ChatMessage(role="user", content=PROMPT),
        ChatMessage(role="assistant", content=ANSWER, tool_summary="ordinary_lookup: " + FACTS),
        ChatMessage(role="user", content="Ordinary neutral follow-up."),
    ]
    engine = SimpleNamespace(history=earlier, MAX_AGENT_HISTORY_MESSAGES=40)
    history = ChatEngine._build_agent_history(engine)
    assert history == [
        {"role": "user", "content": [{"text": PROMPT}]},
        {
            "role": "assistant",
            "content": [{"text": ANSWER}, {"text": "[tool results] ordinary_lookup: " + FACTS}],
        },
    ]
    assert "toolUse" not in json.dumps(history), "the tool calls of an earlier turn are not carried"
    # A restore: a stored message keeps its tool call, and the input check gets its argument as its own text.
    stored = {
        "role": "assistant",
        "content": [
            {"toolUse": {"toolUseId": "ordinary-use", "name": "ordinary_lookup", "input": {"topic": TOPIC}}}
        ],
    }
    assert _history_admission_texts(stored) == [
        "assistant",
        "ordinary-use",
        "ordinary_lookup",
        "topic",
        TOPIC,
    ]


@pytest.mark.usefixtures("inert_runtime_setup")
def test_an_entity_masked_in_the_answer_is_stored_as_an_output_record(monkeypatch):
    steps = [(MASKED_ANSWER, "guardrail_intervened")]
    response, service = product_built_run(monkeypatch, steps, RECORDED_MASKED_IN_THE_ANSWER)
    assert_every_model_call_carries_the_guardrail(service, "enabled")
    assert checked_texts(service) == [("INPUT", PROMPT)]
    assert MASKED_ANSWER not in json.dumps(service.calls)
    # The guardrail's report on the answer reaches the report as one output-side record; nothing is held.
    assert response.action == "guardrail_intervened" and response.message.endswith(MASKED_ANSWER)
    # The recorded shape holds an input assessment with only details and metrics, and a policy without
    # ``regexes``: the status is partial, never complete, and the summary action reads UNKNOWN.
    assert response.data["guardrail_assessment"] == {
        "schema_version": 1,
        "assessment_status": "partial",
        "action": "UNKNOWN",
        "records": [{**held.EMAIL_RECORD, "action": "ANONYMIZED"}],
    }
    assert "neutral" not in json.dumps(response.data["guardrail_assessment"]), "no matched text is kept"


@pytest.mark.usefixtures("inert_runtime_setup")
def test_with_the_trace_disabled_the_report_has_no_assessment(monkeypatch):
    response, service = product_built_run(monkeypatch, ONE_CALL, None, trace_mode="disabled")
    assert_every_model_call_carries_the_guardrail(service, "disabled")
    assert checked_texts(service) == [("INPUT", PROMPT)]
    assert response.action == "tool_agent_turn" and response.message.endswith(ANSWER)
    assert "guardrail_assessment" not in response.data


async def read(payload):
    return [event async for event in runtime.agent_invocation(payload) if event.get("event") != "heartbeat"]


def test_the_stored_report_of_a_final_answer_keeps_the_assessment_without_records(normal_work, monkeypatch):
    """Through the runtime entry and a durable run record, the route by which the stored reports are read."""
    work, ports, model = normal_work
    guardrail_on(monkeypatch)
    service = BedrockRuntime(ONE_CALL, held.RECORDED_UNSTOPPED)
    # The fixture's session hands ``work.guard`` out as the ``bedrock-runtime`` client of the input check.
    work.guard = service
    bedrock = BedrockModel(
        boto_session=SimpleNamespace(region_name="us-west-2", client=lambda **kwargs: service),
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        **guardrail_model_kwargs(),
    )

    async def stream(messages, tool_specs=None, system_prompt=None, **kwargs):
        model.calls += 1
        async for event in bedrock.stream(messages, tool_specs, system_prompt, **kwargs):
            yield event

    monkeypatch.setattr(model, "stream", stream)

    async def scenario():
        shown = await read({"prompt": work.literal})
        assert [event["event"] for event in shown] == ["run_started", "run_completed"]
        run_id, terminal = shown[0]["run_id"], shown[-1]
        assert terminal["status"] == "response_received"
        response = terminal["response"]
        assert response["action"] == "tool_agent_turn" and response["message"].endswith(ANSWER)
        assert_every_model_call_carries_the_guardrail(service, "enabled")
        assert checked_texts(service) == [("INPUT", work.literal)]
        assert boundaries(response["data"]) == [("OWNER_PROMPT", "ALLOW")]
        assert response["data"]["guardrail_assessment"] == NO_RECORD
        assert model.calls == 1 and len(service.requests) == 1
        record = decoded(ports.items["PROMPT_RUN#" + run_id])["record"]
        assert type(record.get("report_checkpoint_ref")) is dict
        # A later request of the same session reads the stored report: it equals what the run returned.
        BedrockAgentCoreContext.set_request_context("ordinary-second-request", SESSION)
        assert await read({"action": "get_prompt_report", "run_id": run_id}) == [
            {
                "event": "prompt_report",
                "status": "available",
                "run_id": run_id,
                "found": True,
                "report": terminal,
            }
        ]

    asyncio.run(scenario())


README = Path(__file__).resolve().parents[1] / "README.md"
PARAGRAPH = "**Does the guardrail check the model's answer.**"


def test_the_readme_states_what_these_cases_pin():
    lines = README.read_text(encoding="utf-8").split("\n")
    found = [i for i, line in enumerate(lines) if line.startswith(PARAGRAPH)]
    assert len(found) == 1, "one README paragraph says whether the guardrail checks the model's answer"
    index = found[0]
    # It sits in "With the guardrail on", after "What the input check reads" and before "Size limits".
    assert lines[index - 2].startswith("**What the input check reads.**")
    assert lines[index + 2].startswith("**Size limits.**")
    text = lines[index]

    def stored_form(record):
        """The README words for a stored assessment without records, built from the pinned value."""
        assert record["schema_version"] == 1 and record["records"] == [], record
        return f"`assessment_status` `{record['assessment_status']}`, `action` `{record['action']}`"

    for claim in (
        "It never sends the model's answer",
        "no `input_admission` record is for the model's answer",
        "binds the guardrail to every model call of the run's agent",
        "The model call's guardrail checks the text of the messages and the text the model writes",
        "Neither check reads the system prompt, the tool definitions or the arguments of a tool call that the model"
        " writes within the turn",
        "The input check reads tool results; the model call's guardrail does not",
        "`AMLAS_GUARDRAIL_TRACE` is `enabled` unless you set it",
        "direction `INPUT` for what the model read and `OUTPUT` for what it wrote",
        "one record with direction `OUTPUT`",
        "In a later chat turn, an earlier message holds its text and a summary of its tool results, not its tool calls",
        "the input check reads each tool call of a stored message, its arguments included",
        "and none of its traces is invalid as described next",
        stored_form(NO_RECORD) + " and an empty `records` list",
        "When the `guardrail` object of a trace holds an assessment in a form the runtime cannot read, the report"
        f" shows {stored_form(UNREADABLE_RECORD)}; its `records` keep what the other traces of the turn name",
        "If `AMLAS_GUARDRAIL_TRACE` is `disabled`, no trace comes back and the report has no `guardrail_assessment`",
    ):
        assert claim in text, claim
    # The paragraph no longer says the model service checks the whole call.
    assert "applies the guardrail to the call, including" not in text
