from __future__ import annotations
import contextvars
import copy
import hashlib
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

_request_guard = contextvars.ContextVar("dspy_request_guard", default=None)


_decision_records = contextvars.ContextVar("dspy_decision_records", default=None)


_decision_episode = contextvars.ContextVar("dspy_decision_episode", default="")


logger = logging.getLogger(__name__)


class ModelRefusal(RuntimeError):
    """the provider still declined a decision call (executor or bootstrap teacher).

    The message keeps the ``provider_refusal: `` prefix that the episode adapters
    classify; the identity of the refused call is in the attributes.
    """
    def __init__(self, message, *, role=None, model_id=None, episode_id=None, request_sha256=None,
                 stop_reason=None, event_id=None, attempts=None, memo_hit=False):
        super().__init__(message)
        self.role, self.model_id, self.episode_id = role, model_id, episode_id
        self.request_sha256, self.stop_reason, self.event_id = request_sha256, stop_reason, event_id
        self.attempts, self.memo_hit = attempts, memo_hit

    @classmethod
    def from_record(cls, record, message=None):
        fields = {"role": record.get("role"), "model_id": record.get("model_id"),
                  "episode_id": record.get("episode_id"), "request_sha256": record.get("request_sha256"),
                  "stop_reason": record.get("stop_reason"), "event_id": record.get("event_id"),
                  "attempts": record.get("refusal_attempt"), "memo_hit": bool(record.get("refusal_memo_hit"))}
        if message is None:
            message = (f"provider_refusal: executor decision declined after {fields['attempts']} attempt(s) "
                       f"(stop_reason={fields['stop_reason']}, role={fields['role']})")
        return cls(message, **fields)


def _adapter_parse_error(dspy):
    """Pinned DSPy's adapter parse failure type (``dspy.utils.exceptions``)."""
    error = getattr(getattr(getattr(dspy, "utils", None), "exceptions", None), "AdapterParseError", None)
    if isinstance(error, type) and issubclass(error, BaseException):
        return error
    from dspy.utils.exceptions import AdapterParseError
    return AdapterParseError


JSON_REPAIR_RECURSION_MESSAGE = "Input nesting exceeds the supported parser recursion depth."


_JSON_REPAIR_RAISE_SITE = ("json_repair.json_repair", "repair_json")


_JSON_ADAPTER_PARSE = ("dspy.adapters.json_adapter", "parse")


def json_repair_recursion_failure(error):
    """True only for json_repair's over-deep-completion ValueError escaping DSPy's JSONAdapter.parse.

    Pinned DSPy 3.4.1 JSONAdapter.parse (dspy/adapters/json_adapter.py:142, 149) passes the model
    completion to json_repair.loads and does not wrap this error as AdapterParseError, so such a
    decision is exactly as unparseable as one DSPy does type. All conditions must hold: exactly
    ValueError with exactly the pinned message, a RecursionError as its cause, raised in
    json_repair's repair_json, with a JSONAdapter.parse frame on the way. Budget, transport,
    gateway, refusal and benchmark errors, and every other ValueError, fail at least one of them.
    """
    if type(error) is not ValueError or str(error) != JSON_REPAIR_RECURSION_MESSAGE:
        return False
    if not isinstance(error.__cause__, RecursionError):
        return False
    frames = []
    tb = error.__traceback__
    while tb is not None:
        frames.append((tb.tb_frame.f_globals.get("__name__"), tb.tb_frame.f_code.co_name))
        tb = tb.tb_next
    return bool(frames) and frames[-1] == _JSON_REPAIR_RAISE_SITE and _JSON_ADAPTER_PARSE in frames


def make_signature(dspy, instructions):
    class AgentDecision(dspy.Signature):
        """Choose the next legal action from the actual agent's observable context.

        Return a JSON object with content (the ordinary assistant response) and
        tool_calls (OpenAI function-call schema, empty if unused). Respect the
        caller's public action format. Do not include private internal reasoning.
        """
        messages_json: str = dspy.InputField(desc="JSON of public system/user/tool/assistant messages for this real decision")
        tools_json: str = dspy.InputField(desc="JSON of the tools exposed to the task agent, or []")
        completion_json: str = dspy.OutputField(desc="JSON object: content string and optional OpenAI tool_calls list")
    return AgentDecision.with_instructions(AgentDecision.instructions + "\n\n" + instructions)


def predictor_artifact(predictor):
    state = predictor.dump_state()
    # Execution models are a fixed study setting, not an evolvable program
    # surface. Never deserialize a model class supplied through an artifact.
    state["lm"] = None
    return {"kind": "dspy_program", "text": predictor.signature.instructions,
            "demonstrations": state.get("demos", []),
            "predictor_state": state, "decision_schema": "messages_tools_to_completion_json_v1",
            "bootstrap_trace_semantics": "actual_decision_calls_in_successful_search_episodes"}


class _ProgramEpisodes:
    """The PromptContext as InteractiveProgram.forward sees it.

    a bootstrap-teacher episode that ended on a provider refusal reaches DSPy
    with success=False, so that trace yields no demonstration. The recorded
    evaluation row keeps its benchmark score; everything else is the context itself.
    """
    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, name):
        if name == "_ctx":
            raise AttributeError(name)
        return getattr(self._ctx, name)

    def evaluate(self, artifact, task_id, decision_handler=None):
        row = self._ctx.evaluate(artifact, task_id, decision_handler=decision_handler)
        if row.get("status") == "provider_refusal" and "bootstrap_teacher" in getattr(
                decision_handler, "campaign_role", "executor"):
            self._ctx.event("mipro_bootstrap_trace_refused", episode_id=row.get("episode_id"))
            return dict(row, success=False)
        return row
