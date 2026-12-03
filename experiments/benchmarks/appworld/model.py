"""AppWorld model calls, stop sequences, refusal handling and resource limits."""
import json
import time

REQUEST_CHAR_LIMIT = 300_000


TOTAL_REQUEST_CHAR_LIMIT = 30_000_000


def request_content_chars(messages, system=None):
    """Count Unicode code points in executor message/system text, not JSON syntax.

    AppWorld is text-only. Roles, stop strings, tags, field names and transport
    encoding overhead are excluded. Native DSPy must call this on its final
    rendered request, including instructions, signatures and demonstrations.
    """
    def count(content):
        if content is None:
            return 0
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            return sum(len(block["text"]) for block in content if "text" in block)
        raise ValueError("AppWorld executor content must be text")
    return sum(count(m.get("content")) for m in messages) + count(system)


def _refusal_role(value):
    """Reporting role of a refused AppWorld decision: the executor or the MIPRO bootstrap teacher."""
    return "mipro_bootstrap_teacher" if isinstance(value, str) and "bootstrap_teacher" in value else "executor"


def _refusal_evidence(stop_reason, attempts, memo_hit, request_sha256):
    """Content-free gateway retry evidence of a refused call, when the adapter has it."""
    if stop_reason is None and request_sha256 is None:
        return None
    return {"stop_reason": stop_reason, "attempts": attempts, "memo_hit": bool(memo_hit),
            "request_sha256": request_sha256}


class RuntimeLM:
    """Translate shared-gateway conditions to the accepted runtime exception ABI."""

    def __init__(self, delegate, runtime_model, default_stops=None):
        self.delegate = delegate
        self.runtime_model = runtime_model
        self.settings = dict(delegate.settings)
        self.refusal = getattr(delegate, "refusal", None) or None
        self.budget_exhausted = False
        self.decision_format_failure = False
        self.refusal_role = None
        self.refusal_detail = None
        self.calls = 0
        self.default_stops = default_stops
        self.usage = {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_write_input_tokens": 0}
        self.deadline = None
        self.resource_limit = None
        self.request_chars_total = 0
        self.request_chars_max = 0
        self.physical_request_count = 0
        self.final_request_guard = hasattr(delegate, "set_request_guard")
        self.delegate_record_start = len(getattr(delegate, "records", []))
        if self.final_request_guard:
            delegate.set_request_guard(self.check_request)

    def check_request(self, messages, system=None):
        if self.resource_limit:
            raise self.runtime_model.LMInfrastructureError(self.resource_limit)
        chars = request_content_chars(messages, system)
        self.request_chars_max = max(self.request_chars_max, chars)
        if chars > REQUEST_CHAR_LIMIT:
            self.resource_limit = "executor_request_character_limit"
        elif self.request_chars_total + chars > TOTAL_REQUEST_CHAR_LIMIT:
            self.resource_limit = "executor_total_request_character_limit"
        elif self.physical_request_count >= 100:
            self.resource_limit = "executor_physical_call_limit"
        if self.resource_limit:
            raise self.runtime_model.LMInfrastructureError(self.resource_limit)
        self.request_chars_total += chars
        self.physical_request_count += 1

    def call(self, messages, tag, system=None, stop_sequences=None, max_tokens=None):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.resource_limit = "episode_wall_clock"
            raise self.runtime_model.LMInfrastructureError("episode_wall_clock")
        if max_tokens is not None and (type(max_tokens) is not int or
                                       not 1 <= max_tokens <= self.settings["max_tokens"]):
            raise self.runtime_model.LMInfrastructureError("requested output exceeds fixed executor ceiling")
        if not self.final_request_guard:
            self.check_request(messages, system)
        try:
            response = self.delegate.call(messages, tag=tag, system=system,
                                          stop_sequences=self.default_stops if stop_sequences is None else stop_sequences,
                                          max_tokens=max_tokens)
        except Exception as error:
            name = type(error).__name__
            if name in {"ProviderRefusal", "RefusalLatched", "ModelRefusal"}:
                self.refusal = {"tag": tag, "type": name}
                self._note_refusal_exception(error)
                raise self.runtime_model.ProviderRefusal(str(error)) from error
            if name == "BudgetExhausted":
                self.budget_exhausted = True
                raise self.runtime_model.LMInfrastructureError("campaign_budget_exhausted") from error
            if isinstance(error, (self.runtime_model.ProviderRefusal, self.runtime_model.RefusalLatched)):
                self.refusal = {"tag": tag, "type": name}
                self._note_refusal_exception(error)
                raise
            if name == "DecisionFormatError":
                # The native callback has already exhausted its parsing contract.
                # Stop this policy without retrying; after the runtime closes its
                # world, the official scorer can evaluate the state actually left.
                self.decision_format_failure = True
                raise self.runtime_model.LMInfrastructureError("decision_format_failure") from error
            raise self.runtime_model.LMInfrastructureError(name + ": " + str(error)) from error
        if not isinstance(response, tuple) or len(response) != 2:
            raise self.runtime_model.LMInfrastructureError("model callback must return (text, record)")
        text, record = response
        if not isinstance(text, str) or not isinstance(record, dict):
            raise self.runtime_model.LMInfrastructureError("model callback returned invalid types")
        self.calls += 1
        for key in self.usage:
            self.usage[key] += (record.get("usage") or {}).get(key, 0) or 0
        self.refusal = getattr(self.delegate, "refusal", None) or None
        if self.refusal or record.get("stop_reason") in {"refusal", "guardrail_intervened", "content_filtered"}:
            self.refusal = self.refusal or {"tag": tag, "stop_reason": record.get("stop_reason")}
            self._note_refusal(record.get("role"), _refusal_evidence(
                record.get("stop_reason"), record.get("refusal_attempt"), record.get("refusal_memo_hit"),
                record.get("request_sha256")))
            raise self.runtime_model.ProviderRefusal("provider declined executor call")
        return text, record

    def _note_refusal(self, role, evidence):
        if self.refusal_role is None:  # the refused call that ended this episode
            self.refusal_role = _refusal_role(role or getattr(self.delegate, "campaign_role", None)
                                              or self.settings.get("role"))
            self.refusal_detail = evidence

    def _note_refusal_exception(self, error):
        self._note_refusal(getattr(error, "role", None), _refusal_evidence(
            getattr(error, "stop_reason", None), getattr(error, "attempts", None),
            getattr(error, "memo_hit", False), getattr(error, "request_sha256", None)))

    def summary(self):
        summary = self.delegate.summary() if hasattr(self.delegate, "summary") else {"settings": self.settings}
        return {**summary, "appworld_callback_calls": self.calls, "budget_exhausted": self.budget_exhausted}

    def actual_usage(self):
        # Native DSPy can make formatting retries inside one environment action.
        # Its finally-recorded physical calls also preserve paid usage if the
        # last decision exits through a parser, budget or deployment-limit error.
        if self.final_request_guard and isinstance(getattr(self.delegate, "records", None), list):
            records = self.delegate.records[self.delegate_record_start:]
            return {key:sum((record.get("usage") or {}).get(key, 0) or 0 for record in records)
                    for key in self.usage}
        return dict(self.usage)
