"""The status answers of a normal run after its fine-tuning job has ended, written out as plain DATA.

The tests that read `get_prompt_run_status` after the job share these expectations. Every key, word and sentence
is spelled out here by hand and never taken from the product, so a changed answer fails the tests that use it.
"""

from __future__ import annotations

ENDED_NEXT = (
    " The final report is kept: read it with the runtime action get_prompt_report and this run_id."
    " The run cannot be resumed. To try again, send a prompt; a new run starts from the beginning."
)
ENDED_TEXT = {
    "input_admission_held": "This run has ended. Model input was held at the admission boundary.",
    "guardrail_intervened": "This run has ended. A guardrail intervened.",
    "original_sft_ended": "This run has ended.",
    "response_received": "This run has ended with a final response.",
}
# The response actions that the status repeats as they are. The last one is the action of the two reports that
# the runtime writes itself: neither is a final response of the agent.
REPEATED_ACTIONS = ("input_admission_held", "guardrail_intervened", "original_sft_ended")


def unavailable(run_id):
    """The closed answer for a status that is not verified now."""
    return {"event": "prompt_run_status", "status": "unavailable", "run_id": run_id, "found": False}


def ended_keys(action):
    """The three keys that an ended run adds, for the response action of its stored final report.

    Three actions are repeated as they are. Every other action reads as a final response.
    """
    reason = action if action in REPEATED_ACTIONS else "response_received"
    return {"run_state": "ended", "ended_action": reason, "message": ENDED_TEXT[reason] + ENDED_NEXT}


def job_ended(run_id, job_arn, status, state, report, *, end_time=None, ended_action=None):
    """The answer of a read that verified the ended job: its final status and what the run's record shows.

    `ended_action` adds the three ended keys, for the one report on the first report pointer that shows an end.
    """
    answer = {
        "event": "prompt_run_status",
        "status": "available",
        "run_id": run_id,
        "found": True,
        "progress": {
            "schema_version": 2,
            "logical_run_id": run_id,
            "stage": "sft",
            "native_job_arn": job_arn,
            "status": status,
            "pending": False,
            "training_end_time": end_time,
            "state": state,
            "report": report,
            "lifecycle_verified": False,
            "quality_success": False,
        },
    }
    return answer if ended_action is None else {**answer, **ended_keys(ended_action)}


def run_ended(run_id, job_arn, action):
    """The answer once the worker that took over stored its final report: stored facts only, no job status."""
    return {
        "event": "prompt_run_status",
        "status": "available",
        "run_id": run_id,
        "found": True,
        "progress": {
            "schema_version": 2,
            "logical_run_id": run_id,
            "stage": "sft",
            "native_job_arn": job_arn,
            "state": "final_report_stored",
            "report": "resumed",
            "lifecycle_verified": False,
            "quality_success": False,
        },
        **ended_keys(action),
    }
