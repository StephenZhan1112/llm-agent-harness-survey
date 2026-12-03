from pathlib import Path
import json
import hashlib
DEFAULT_LIMITS = {"max_llm_calls": 100, "max_env_calls": 500,
                  "episode_wall_seconds": 2400, "max_tokens": 4096}

def _training_trace(result):
    if result.get("trajectory"):
        return result["trajectory"]
    # Code-method broker records only public calls/observations, never scorer assertions.
    path = Path(result["episode_dir"]) / "broker_log.jsonl"
    pieces = []
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("op") == "llm" and row.get("status") == "ok":
                pieces.append("Assistant:\n" + str(row.get("text", ""))[:4000])
            elif row.get("op") == "execute" and row.get("status") == "ok":
                pieces.append("Code:\n" + str(row.get("code", ""))[:4000] +
                              "\nObservation:\n" + str(row.get("observation", ""))[:3000])
    text = "\n\n".join(pieces)
    return text if len(text) <= 20000 else text[:10000] + "\n[bounded middle omitted]\n" + text[-10000:]

def _limits(spec):
    limits = {**DEFAULT_LIMITS, **spec.get("limits", {})}
    if set(limits) != set(DEFAULT_LIMITS):
        raise ValueError("unrecognized AppWorld resource limit")
    if any(type(v) is not int or v <= 0 for v in limits.values()):
        raise ValueError("resource limits must be positive integers")
    if limits["max_llm_calls"] > 100 or limits["max_env_calls"] > 500:
        raise ValueError("calls exceed fixed official reference envelope")
    if limits["max_tokens"] > 16000:
        raise ValueError("accepted code ABI supports per-call token caps up to 16000")
    return limits


OFFICIAL_PROMPT_HASH = "d1cd7b7edcc12c2678b341bf00c8a8654d67f2169b523ac9b3f4cabb95b4df10"


def digest(data):
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def canonical_hash(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def artifact_identity(artifact, package_loader=None):
    """Snapshot source as data. No candidate source is imported or executed here."""
    artifact = dict(artifact or {"kind": "reference"})
    kind = artifact.get("kind")
    if kind == "reference":
        descriptor = {"kind": kind, "official_prompt_sha256": OFFICIAL_PROMPT_HASH}
    elif kind in ("react_instruction", "dspy_program"):
        text = artifact.get("text", "")
        if "text_path" in artifact:
            text = Path(artifact["text_path"]).read_text()
        if not isinstance(text, str):
            raise ValueError("instruction must be text")
        descriptor = {"kind": kind, "text": text}
        for key in ("playbook", "demonstrations", "program", "signature", "predictor_state",
                    "decision_schema", "bootstrap_trace_semantics"):
            if key in artifact:
                descriptor[key] = artifact[key]
    elif kind == "code":
        source = artifact.get("source")
        if "source_path" in artifact:
            source = Path(artifact["source_path"]).read_text()
        if not isinstance(source, str) or "\x00" in source:
            raise ValueError("code artifact must contain a source string")
        descriptor = {"kind": "code", "source": source}
    elif kind == "package":
        if package_loader is None:
            raise ValueError("package snapshot loader is required")
        source, package = package_loader(artifact["path"], artifact.get("entry", "harness"))
        descriptor = {"kind": "package", "source": source, "package": package}
    else:
        raise ValueError("unsupported artifact kind: " + str(kind))
    if len(json.dumps(descriptor).encode()) > 2_000_000:
        raise ValueError("artifact exceeds serialized 2 MB envelope")
    return descriptor, canonical_hash(descriptor)
