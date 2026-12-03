from __future__ import annotations
import ast
import contextvars
import copy
import hashlib
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from .shared import (
    JSON_REPAIR_RECURSION_MESSAGE,
    ModelRefusal,
    _JSON_ADAPTER_PARSE,
    _JSON_REPAIR_RAISE_SITE,
    _ProgramEpisodes,
    _adapter_parse_error,
    _decision_episode,
    _decision_records,
    _request_guard,
    json_repair_recursion_failure,
    logger,
    make_signature,
    predictor_artifact,
)


_decision_raw_outputs = contextvars.ContextVar("decision_raw_outputs", default=None)


class DecisionFormatError(ValueError):
    """The executor's real DSPy decision violated the declared decision contract.

    A model-output outcome of that episode, classified by the benchmark's own
    invalid-decision rule. Raised only for an empty output; nothing is retried.
    """


def _format_failure(message, cause=None):
    """Build the typed contract failure; the original error stays ``__cause__``."""
    if cause is not None:
        message = f"{message}: {type(cause).__name__}: {cause}"
    logger.warning("MIPRO decision-format failure (%s); left to the benchmark's invalid-decision rule",
                   type(cause).__name__ if cause is not None else "decision contract")
    return DecisionFormatError(message)


def parse_completion(value):
    text = str(value).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = _lenient_object(text)   # only after strict rejection; strictly valid decisions never reach it
    if not isinstance(result, dict):
        raise ValueError("Decision must be a JSON object")
    calls = result.get("tool_calls", [])
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be a list")
    for index, call in enumerate(calls):
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("Malformed tool call")
        function = call["function"]
        if not isinstance(function.get("name"), str):
            raise ValueError("Missing tool name")
        if isinstance(function.get("arguments"), dict):
            function["arguments"] = json.dumps(function["arguments"])
        if not isinstance(function.get("arguments"), str):
            raise ValueError("Tool arguments must be a JSON string or object")
        try:
            json.loads(function["arguments"])
        except json.JSONDecodeError:   # raw control characters only; the same value, re-serialized strictly
            function["arguments"] = json.dumps(json.loads(function["arguments"], strict=False))
        call.setdefault("type", "function")
        call.setdefault("id", "call_" + hashlib.sha256((str(index) + json.dumps(function, sort_keys=True)).encode()).hexdigest()[:24])
    result.setdefault("content", "")
    result.setdefault("tool_calls", [])
    return result


def _parse_transport_decision(completion):
    """Normalize only an existing flat function-call container after strict rejection."""
    try:
        return parse_completion(completion)
    except ValueError as original_error:
        if str(original_error) != "Malformed tool call":
            raise
        try:
            text = completion.strip()
            if text.startswith("```"):
                lines = text.splitlines()
                text = "\n".join(lines[1:-1])
            decision = json.loads(text)
            if not isinstance(decision, dict) or not isinstance(decision.get("tool_calls"), list):
                raise ValueError("Not a decision with function calls")
            changed = False
            for call in decision["tool_calls"]:
                if isinstance(call, dict) and "function" in call:
                    continue
                if not (isinstance(call, dict)
                        and set(call) <= {"id", "type", "name", "arguments"}
                        and isinstance(call.get("name"), str)
                        and isinstance(call.get("arguments"), (str, dict))
                        and call.get("type", "function") == "function"):
                    raise ValueError("Not an exact flat function call")
                arguments = call.pop("arguments")
                if isinstance(arguments, str):
                    json.loads(arguments)
                call["function"] = {"name": call.pop("name"), "arguments": arguments}
                changed = True
            if not changed:
                raise ValueError("No flat function call")
            return parse_completion(json.dumps(decision, ensure_ascii=False))
        except (ValueError, TypeError, KeyError, AttributeError):
            raise original_error from None


def _unique_unwrapped_decision(completion):
    """Validate the native adapter's existing decision block without inferring contents."""
    if not isinstance(completion, str):
        raise ValueError("Completion must be text")
    text = completion.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])
    decision = json.loads(text)
    if not isinstance(decision, dict) or set(decision) != {"content", "tool_calls"}:
        raise ValueError("Not an exact unwrapped decision")
    parsed = _parse_transport_decision(completion)
    if not parsed["tool_calls"] and not (isinstance(parsed["content"], str) and parsed["content"].strip()):
        raise ValueError("No existing decision")
    return completion


def _lenient_object(text):
    """The object strict json.loads rejected, by exact readings first, then pinned DSPy's own repair."""
    try:
        return json.loads(text, strict=False)   # raw control characters inside strings: exact
    except json.JSONDecodeError:
        pass
    try:   # pinned DSPy parse_value(v, str) is str(v): a nested completion_json dict arrives as its exact repr
        value = ast.literal_eval(text)
        if isinstance(value, dict):
            return value
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    value = _first_object(text)   # the first complete object; trailing text is not a second action
    if value is not None:
        return value
    import json_repair   # pinned 0.64.0, the repair DSPy 3.4.1 JSONAdapter.parse already applies to the outer object
    return json_repair.loads(text)


def _first_object(text):
    """The JSON object starting at the first '{' of text, or None; never a later one."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder(strict=False).raw_decode(text, start)[0]
    except json.JSONDecodeError:
        return None


def _existing_decision(value):
    """One existing decision object, unwrapped at most once; only empty unknown fields are dropped."""
    if isinstance(value, dict) and set(value) == {"completion_json"}:
        value = value["completion_json"]
        value = _first_object(value) if isinstance(value, str) else value
    if not isinstance(value, dict) or any(value[k] not in ("", None) for k in set(value) - {"content", "tool_calls"}):
        raise ValueError("Not an existing decision object")
    decision = {k: value[k] for k in ("content", "tool_calls") if k in value}
    inner = decision.get("content")
    if not decision.get("tool_calls") and isinstance(inner, str) and inner.lstrip().startswith("{"):
        nested = _first_object(inner)   # the whole decision JSON-encoded once more inside content
        if isinstance(nested, dict) and nested and set(nested) <= {"content", "tool_calls"}:
            decision = nested
    if not decision.get("tool_calls") and not (isinstance(decision.get("content"), str) and decision["content"].strip()):
        raise ValueError("No existing decision")
    return decision


def _recovered_decision(completion):
    """The decision a JSONAdapter-rejected completion already contains: whole text, the native
    ``<parameter name="completion_json">`` block, or its first JSON object; validated by the unchanged checks."""
    try:
        return _unique_unwrapped_decision(completion)   # the existing exact recovery, byte-identical
    except (ValueError, TypeError, KeyError):
        pass
    if not isinstance(completion, str):
        raise ValueError("Completion must be text")
    text = completion.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    marker = text.find('<parameter name="completion_json">')
    segment = text[marker:] if marker >= 0 else text
    value = _first_object(segment)
    if value is None:
        import json_repair   # pinned 0.64.0, as for the inner object
        value = json_repair.loads(segment[segment.find("{"):]) if "{" in segment else None
    recovered = json.dumps(_existing_decision(value), ensure_ascii=False)
    _parse_transport_decision(recovered)
    return recovered


def _native_text_decision(raw, failure):
    """An unrecoverable decision's own text as the ordinary assistant reply with no tool call.

    The native chat channel for a reply without a structured action: no action is inferred, and the
    benchmark scores what follows by its own rules. Only an empty output stays a DecisionFormatError."""
    if not (isinstance(raw, str) and raw.strip()):
        raise _format_failure("DSPy decision is empty", failure)
    logger.warning("MIPRO decision-format recovery: unparseable decision delivered as text (%s)", type(failure).__name__)
    return {"content": raw, "tool_calls": [],
            "format_recovery": {"kind": "native_text_reply", "error": f"{type(failure).__name__}: {failure}"[:600],
                                "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "raw_head": raw[:2000]}}


def _enable_unique_wrapper_recovery(dspy):
    """Keep native fallback, predictor traces, and physical-call accounting."""
    original = dspy.JSONAdapter.parse
    if getattr(original, "_corrective_missing_wrapper", False):
        return
    adapter_error = _adapter_parse_error(dspy)

    def parse(self, signature, completion):
        try:
            return original(self, signature, completion)
        except adapter_error as error:
            if set(signature.output_fields) != {"completion_json"}:
                raise
            try:
                recovered = _recovered_decision(error.lm_response)
            except (ValueError, TypeError, KeyError, AttributeError):
                raise error from None
            return {"completion_json": recovered}

    parse._corrective_missing_wrapper = True
    dspy.JSONAdapter.parse = parse


def make_lm(gateway_lm, dspy, escape_call_failures=False, on_refusal=None):
    """Wrap a metered GatewayLM as a DSPy LM.

    ``escape_call_failures`` is only for optimizer-role LMs outside benchmark
    episodes (the MIPRO proposer): a failed metered call (budget, transport,
    gateway) then escapes DSPy's broad proposer handlers as NativeHandlerEscape.
    Decision-path LMs keep such failures ordinary so the benchmark settles its
    episode first; DSPy's own output parsing is never affected.

    a call returned refused raises ModelRefusal on a decision LM. On the
    proposer LM it is reported to ``on_refusal(record)`` and raised as
    runtime.OptimizerCallRefused, an ordinary exception: no proposal from it.
    """
    class GatewayDSPyLM(dspy.BaseLM):
        def __init__(self):
            model = getattr(gateway_lm, "model_id", None) or gateway_lm.settings.get("model_id", "declared-gateway-model")
            super().__init__(model=str(model), model_type="chat", cache=False,
                             temperature=None, max_tokens=gateway_lm.settings.get("max_tokens", 8192))
            self.last_record = {}
            self.campaign_role = gateway_lm.settings.get("role", getattr(gateway_lm, "role", "executor"))

        def __deepcopy__(self, memo):
            return self

        def forward(self, prompt=None, messages=None, **kwargs):
            messages = messages or [{"role": "user", "content": prompt}]
            guard = _request_guard.get()
            if guard is not None:
                guard(messages, system=None)
            caller = gateway_lm
            if _decision_episode.get() and hasattr(gateway_lm, "episode_id"):
                caller = copy.copy(gateway_lm)
                caller.episode_id = _decision_episode.get()
                caller.records = []
            try:
                text, record = caller.call(messages, tag="dspy_native_decision_or_proposal")
            except Exception as error:
                if not escape_call_failures:
                    raise
                from ..runtime import NativeHandlerEscape
                raise NativeHandlerEscape(f"{type(error).__name__}: {error}") from error
            raw_outputs = _decision_raw_outputs.get()
            if raw_outputs is not None:
                raw_outputs.append(text)
            self.last_record = record
            records = _decision_records.get()
            if records is not None:
                records.append(record)
            if record.get("refusal") or record.get("stop_reason") in {"refusal", "content_filtered", "guardrail_intervened"}:
                # Returned refused only after the gateway's retries; nothing here re-sends it
                # (DSPy's JSONAdapter fallback follows an AdapterParseError only).
                if escape_call_failures:
                    from ..runtime import OptimizerCallRefused
                    if on_refusal is not None:
                        on_refusal(record)
                    raise OptimizerCallRefused.from_record(record)
                raise ModelRefusal.from_record(record)
            usage = record.get("usage", {})
            inp = usage.get("input_tokens", usage.get("inputTokens", 0))
            out = usage.get("output_tokens", usage.get("outputTokens", 0))
            return {"id": record.get("response_id"), "model": record.get("actual_model", self.model),
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}}
    return GatewayDSPyLM()


class PredictorDecision:
    """In-process hook with an optional localhost RPC transport for another venv."""
    def __init__(self, predictor, dspy, fallback_lm):
        self.predictor, self.dspy, self.fallback_lm = predictor, dspy, fallback_lm
        self.settings = dict(fallback_lm.settings)
        self.refusal = False
        self.records = []
        self.campaign_role = getattr(predictor.lm or dspy.settings.lm, "campaign_role", "executor")
        self.request_guard = None
        self.episode_id = ""
        self._adapter_parse_error = _adapter_parse_error(dspy)
        _enable_unique_wrapper_recovery(dspy)

    def set_request_guard(self, guard):
        self.request_guard = guard

    def set_episode_id(self, episode_id):
        self.episode_id = str(episode_id)

    def decide(self, messages=None, tools=None, context=None, model=None, **extra):
        if messages is None:
            messages = [{"role": "user", "content": json.dumps(extra, ensure_ascii=False)}]
        elif extra.get("system"):
            messages = [{"role": "system", "content": extra["system"]}] + list(messages)
        records = []
        raw_outputs = []
        raw_token = _decision_raw_outputs.set(raw_outputs)
        guard_token = _request_guard.set(self.request_guard)
        records_token = _decision_records.set(records)
        episode_token = _decision_episode.set((context or {}).get("episode_id") or extra.get("episode_id") or self.episode_id)
        failure = raw = None
        try:
            pred = self.predictor(messages_json=json.dumps(messages, ensure_ascii=False),
                                  tools_json=json.dumps(tools or [], ensure_ascii=False))
            raw = pred.completion_json
        except self._adapter_parse_error as error:
            # DSPy already made its native JSONAdapter fallback attempt; the paid
            # physical calls remain in self.records (finally) and the ledger.
            failure, raw = error, getattr(error, "lm_response", None)
        except ValueError as error:
            # The same unparseable decision when json_repair's over-deep-completion error
            # escapes JSONAdapter.parse untyped; any other ValueError propagates unchanged.
            if not json_repair_recursion_failure(error):
                raise
            failure = error
        finally:
            _decision_raw_outputs.reset(raw_token)
            _request_guard.reset(guard_token)
            _decision_records.reset(records_token)
            _decision_episode.reset(episode_token)
            self.records.extend(records)
        if failure is None:
            try:
                result = _parse_transport_decision(raw)
                if not result["tool_calls"] and not (isinstance(result["content"], str) and result["content"].strip()):
                    raise ValueError("Decision has neither content nor tool_calls")
            except ValueError as error:
                failure = error
        if failure is not None:
            if not (isinstance(raw, str) and raw.strip()) and raw_outputs:
                raw = raw_outputs[-1]
                try:
                    result = _parse_transport_decision(_recovered_decision(raw))
                    result["format_recovery"] = {   # the exact returned completion already held this decision
                        "kind": "existing_decision_from_returned_completion",
                        "error": f"{type(failure).__name__}: {failure}"[:600],
                        "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "raw_head": raw[:2000]}
                except (ValueError, TypeError, KeyError, AttributeError):
                    result = _native_text_decision(raw, failure)
            else:
                result = _native_text_decision(raw, failure)
        lm = self.predictor.lm or self.dspy.settings.lm
        record = dict(records[-1] if records else getattr(lm, "last_record", {}))
        if records:
            usage_keys = set().union(*(r.get("usage", {}) for r in records))
            record["usage"] = {k: sum(r.get("usage", {}).get(k, 0) or 0 for r in records) for k in usage_keys}
            record["physical_model_calls"] = len(records)
            record["model_call_records"] = records
            record["cost_usd"] = sum(r["cost_usd"] for r in records) if all(r.get("cost_usd") is not None for r in records) else None
        if "format_recovery" in result:
            record["format_recovery"] = result["format_recovery"]   # rejected text and error for later audit
        result["usage"] = record.get("usage", {})
        result["record"] = record
        result["model_calls"] = records
        result["model_id"] = self.settings.get("model_id")
        result["stop_reason"] = record.get("stop_reason", "end_turn")
        return result

    def __call__(self, payload=None, **kwargs):
        if payload is None:
            return self.decide(**kwargs)
        if not isinstance(payload, dict):
            raise TypeError("Decision hook payload must be a dict")
        if "messages" in payload:
            return self.decide(**payload)
        # Payloads without chat messages use a JSON action in the same completion field.
        result = self.decide(context={"episode_id": payload.get("episode_id", self.episode_id)}, messages=[{"role": "system", "content":
            "Choose a terminal action. Put JSON {\"command\":\"...\",\"timeout_sec\":30} "
            "or {\"done\":true} in the content field. No function tool_calls."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        try:
            action = json.loads(result["content"])
        except (TypeError, ValueError) as error:  # non-string or non-JSON content
            raise _format_failure("DSPy terminal decision content is not a JSON action", error) from error
        if not isinstance(action, dict) or not ("command" in action or action.get("done") is True):
            raise _format_failure("DSPy terminal decision lacks command/done")
        return action

    def call(self, messages, tag, system=None, stop_sequences=None, max_tokens=None):
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)
        result = self.decide(messages, [], {"tag": tag})
        if result.get("tool_calls"):
            raise _format_failure("This text-only benchmark callback cannot accept function tool calls")
        return str(result.get("content") or ""), result["record"]

    def summary(self):
        return {"calls": len(self.records), "records": self.records}

    def rpc(self):
        return DecisionServer(self)


class DecisionServer:
    def __init__(self, decision):
        self.decision = decision
        # DSPy's trace list is context-local. Copy the Program.forward context
        # for each real decision so callback threads append to the actual native
        # bootstrap trace rather than losing it in the HTTP worker's context.
        self.parent_context = contextvars.copy_context()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 4_000_000:
                        raise ValueError("Invalid decision request size")
                    request = json.loads(self.rfile.read(length))
                    result = owner.parent_context.copy().run(owner.decision.decide, **request)
                    payload = json.dumps({"ok": True, "result": result}).encode()
                    self.send_response(200)
                except DecisionFormatError as exc:
                    # Shared contract: the episode adapter classifies this as its
                    # invalid-decision outcome. Not owner.error, never re-raised.
                    payload = json.dumps({"ok": False, "error_type": "DecisionFormatError",
                                          "error": str(exc)}).encode()
                    self.send_response(200)
                except ModelRefusal as exc:
                    # the episode adapter ends this episode as provider_refusal and
                    # scores it. Not owner.error, never re-raised.
                    payload = json.dumps({"ok": False, "error_type": "ModelRefusal", "error": str(exc),
                                          "refusal": {"role": exc.role, "stop_reason": exc.stop_reason,
                                                      "attempts": exc.attempts, "memo_hit": exc.memo_hit,
                                                      "request_sha256": exc.request_sha256}}).encode()
                    self.send_response(200)
                except BaseException as exc:
                    owner.error = exc
                    payload = json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}).encode()
                    self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.error = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/decision"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        if self.error is not None:
            raise self.error


def make_program(ctx, dspy, executor_gateway_lm):
    signature = make_signature(dspy, ctx.seed_artifact["text"])
    # Rebinding keeps the class source below byte-identical (the proposer renders it).
    ctx = _ProgramEpisodes(ctx)

    class InteractiveProgram(dspy.Module):
        def __init__(self):
            super().__init__()
            self.act = dspy.Predict(signature)

        def forward(self, task_id, task):
            task_id = ctx.task_aliases[task_id]
            artifact = predictor_artifact(self.act)
            handler = PredictorDecision(self.act, dspy, executor_gateway_lm)
            if "bootstrap_teacher" in handler.campaign_role and task_id not in ctx.search:
                raise ValueError("MIPRO bootstrap teacher is forbidden outside S")
            record = ctx.evaluate(artifact, task_id, decision_handler=handler)
            return dspy.Prediction(score=float(record["score"]), success=bool(record["success"]),
                                   episode_id=record.get("episode_id"),
                                   decision_calls=len(handler.records))
    # Applied after the class body on purpose: the program-aware proposer renders
    # inspect.getsource(InteractiveProgram) into its prompt, which must not change.
    # A decision-format failure or a provider refusal is already a scored episode
    # outcome here; whatever still raises (budget, infrastructure, adapter faults) must
    # not be skipped or zero-scored by DSPy's broad handlers.
    from ..runtime import escape_native_handlers
    InteractiveProgram.forward = escape_native_handlers(InteractiveProgram.forward)
    return InteractiveProgram()


def frozen_handler(artifact, gateway_lm):
    import dspy
    lm = make_lm(gateway_lm, dspy)
    predictor = dspy.Predict(make_signature(dspy, ""))
    if artifact.get("decision_schema") != "messages_tools_to_completion_json_v1":
        raise ValueError("Unsupported frozen DSPy decision schema")
    state = dict(artifact["predictor_state"])
    if state.get("lm") is not None:
        raise ValueError("Frozen program must not contain an executable model binding")
    predictor.load_state(state)
    restored = predictor_artifact(predictor)
    from ..runtime import digest
    if digest(restored) != digest(artifact):
        raise ValueError("Frozen DSPy state does not round-trip to its full artifact hash")
    predictor.set_lm(lm)
    return PredictorDecision(predictor, dspy, gateway_lm)
