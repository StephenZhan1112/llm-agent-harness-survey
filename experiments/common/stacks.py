"""Identify the stack in study settings and native run identifiers."""


def run_stack(request):
    identifier = str(request.get("stack") or request.get("run_id", "")).lower()
    if identifier.startswith(("qwen", "qwn__")):
        return "qwen"
    if identifier.startswith(("gpt", "oai__")):
        return "gpt"
    return "claude"
