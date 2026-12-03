"""Package admission and workspace checks for the Qwen coding agent."""


import json
import os
import shutil
import sys
import stat
from pathlib import Path
from .context import MethodFailure

POLICY = "mh_qwen_workspace_hygiene_v1"
TOOL_CONFIG_NAMES = frozenset({".qwen", ".env", ".agents", ".git", ".mcp.json", "qwen.md", "qwen.local.md",
                               "agents.md", ".qwenignore", ".agentignore", ".aiignore", ".gitignore"})
MAX_ENTRIES = 500000
MAX_REPORTED = 50
STRAY = "new entry outside the candidate directories and the pending manifest: "


class TooManyEntries(Exception):
    pass


def _kind(mode):
    if stat.S_ISLNK(mode):
        return "l"
    if stat.S_ISDIR(mode):
        return "d"
    if stat.S_ISREG(mode):
        return "f"
    return "o"


def _walk(ws, max_entries):
    """Yield (rel, lstat_result) for every entry below ws, never following a symlink."""
    count = 0
    stack = [("", str(ws))]
    while stack:
        rel_dir, path = stack.pop()
        with os.scandir(path) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            count += 1
            if count > max_entries:
                raise TooManyEntries(count)
            rel = entry.name if not rel_dir else rel_dir + "/" + entry.name
            info = entry.stat(follow_symlinks=False)
            yield rel, info
            if stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_IRUSR and info.st_mode & stat.S_IXUSR:
                stack.append((rel, entry.path))


def snapshot(ws, max_entries=MAX_ENTRIES):
    """{rel: kind} of the workspace before a session (kind: f, d, l or o)."""
    root = os.lstat(str(ws))
    if not stat.S_ISDIR(root.st_mode):
        raise ValueError("MH workspace root must be a real directory: " + str(ws))
    return {rel: _kind(info.st_mode) for rel, info in _walk(ws, max_entries)}


def _rel(path, ws):
    return Path(os.path.relpath(str(path), str(ws))).as_posix()


def check(ws, before, *, pending, agents_dir, max_entries=MAX_ENTRIES, measured=None):
    """Violations (short strings, workspace-relative paths) of one workspace after a session."""
    ws = Path(ws)
    violations = []
    try:
        root = os.lstat(str(ws))
    except FileNotFoundError:
        return ["workspace root missing"]
    if not stat.S_ISDIR(root.st_mode):
        return ["workspace root is not a directory (or is a symlink)"]
    if (root.st_mode & (stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)) != (stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR):
        return ["inaccessible workspace root"]
    pending_rel = _rel(pending, ws)
    agents_rel = _rel(agents_dir, ws)
    if pending_rel.startswith("../") or agents_rel.startswith("../"):
        raise ValueError("pending manifest and agents/ must lie inside the workspace")
    old_agents = {rel.split("/", 1)[0] for rel in (r[len(agents_rel) + 1:] for r in before
                                                    if r.startswith(agents_rel + "/")) if rel}
    if measured is not None:   # Unmeasured packages can still be edited.
        old_agents &= set(measured)

    def allowed_new(rel, kind):
        if rel == pending_rel:
            return kind == "f"
        if rel.startswith(agents_rel + "/"):
            inner = rel[len(agents_rel) + 1:]
            name = inner.split("/", 1)[0]
            if name in old_agents:
                return False
            return kind == "d" if inner == name else True
        return False

    try:
        for rel, info in _walk(ws, max_entries):
            mode = info.st_mode
            kind = _kind(mode)
            name = rel.rsplit("/", 1)[-1]
            if name.lower() in TOOL_CONFIG_NAMES:
                violations.append("tool-config entry: " + rel)
            if kind == "l":
                violations.append("symlink: " + rel)
            elif kind == "o":
                violations.append("special file: " + rel)
            elif kind == "f":
                if info.st_nlink > 1:
                    violations.append("hard link (nlink=%d): %s" % (info.st_nlink, rel))
                if not mode & stat.S_IRUSR:
                    violations.append("unreadable file: " + rel)
            elif (mode & (stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)) != (stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR):
                violations.append("inaccessible directory: " + rel)
            old = before.get(rel)
            if old is None:
                if not allowed_new(rel, kind):
                    violations.append(STRAY + rel)
            elif old != kind:
                violations.append("entry type changed (%s -> %s): %s" % (old, kind, rel))
            if len(violations) >= MAX_REPORTED:
                violations.append("... (report truncated)")
                break
    except TooManyEntries as exc:
        violations.append("more than %d workspace entries (%s)" % (max_entries, exc))
    except OSError as exc:
        violations.append("workspace walk failed: %s: %s" % (type(exc).__name__, str(exc)[:200]))
    return violations


def stray_roots(violations):
    """Return the outermost paths when every violation is a stray entry."""
    rels = [v[len(STRAY):] for v in violations if v.startswith(STRAY)]
    if not rels or len(rels) != len(violations):
        return []
    return [rel for rel in rels if not any(rel.startswith(other + "/") for other in rels)]



class StrayEntriesRejected(MethodFailure):
    """A proposer iteration left only stray entries, which have been quarantined."""


def quarantine_stray(ctx, ws, iteration, roots):
    """Move each stray entry to <output>/mh_workspace_quarantine/iterNNNN/<its workspace path>; nothing is deleted."""
    target = Path(ctx.output) / "mh_workspace_quarantine" / ("iter%04d" % int(iteration))
    ctx.event("mh_workspace_stray_quarantined", iteration=iteration, entries=list(roots), quarantine=str(target))
    target.mkdir(parents=True)   # new directory: no move can replace an earlier file
    for rel in roots:
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        os.rename(str(Path(ws) / rel), str(target / rel))


def assert_workspace_clean(ws, *, pending, agents_dir):
    """Static hygiene rules on the current tree (propose() calls it before hashing history)."""
    before = snapshot(ws)
    violations = check(ws, before, pending=pending, agents_dir=agents_dir)
    if violations:
        raise MethodFailure("MH workspace hygiene violation before the session: " + "; ".join(violations[:5]))
    return before

class MeasuredPackageMutation(RuntimeError):
    """Reject one proposer iteration after restoring immutable measured code."""


def read_candidates(pending):
    """Reject an invalid manifest; retain only structurally valid declarations."""
    path = Path(pending)
    if path.stat().st_size > 16 * 1024 * 1024:
        return None
    try:
        manifest = json.loads(path.read_text())
    except (ValueError, UnicodeError):
        return None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("candidates"), list):
        return None
    candidates = [
        candidate for candidate in manifest["candidates"]
        if isinstance(candidate, dict)
        and isinstance(candidate.get("name"), str)
        and isinstance(candidate.get("import_path"), str)
        and isinstance(candidate.get("hypothesis", ""), str)
        and isinstance(candidate.get("changes", ""), str)
    ]
    if not candidates:
        return None
    if len(candidates) != len(manifest["candidates"]):
        manifest["candidates"] = candidates
        path.write_text(json.dumps(manifest) + "\n")
    return candidates


def _package_state(directory):
    """Capture regular files and directories only; security violations stay fatal."""
    directory = Path(directory)
    if not directory.exists():
        return None
    entries = {}
    for path in [directory, *sorted(directory.rglob("*"))]:
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError("Measured package contains a non-regular entry")
        if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
            raise ValueError("Measured package contains a hard link")
        rel = str(path.relative_to(directory))
        entries[rel] = ("d" if path.is_dir() else "f", stat.S_IMODE(mode),
                        None if path.is_dir() else path.read_bytes())
    return entries


def snapshot_measured(agents_dir, measured):
    return {str(name): _package_state(Path(agents_dir) / str(name)) for name in measured or ()}


def restore_measured(agents_dir, before):
    """Restore only changed measured packages; do not waive any other check."""
    changed = []
    for name, state in before.items():
        directory = Path(agents_dir) / name
        if _package_state(directory) == state:
            continue
        changed.append(name)
        if directory.exists():
            shutil.rmtree(directory)
        if state is None:
            continue
        for rel, (kind, mode, data) in state.items():
            path = directory / rel
            if kind == "d":
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.write_bytes(data)
            path.chmod(mode)
    return changed


def propose_in_workspace(callback, ctx, ws, prompt, iteration, timeout, *, pending, agents_dir, measured):
    """Run the restricted coding agent and check its workspace, including on exceptions."""
    before = assert_workspace_clean(ws, pending=pending, agents_dir=agents_dir)
    protected = snapshot_measured(agents_dir, measured)
    try:
        result = callback(ctx, ws, prompt, iteration, timeout)
    finally:
        restored = restore_measured(agents_dir, protected)
        violations = check(ws, before, pending=pending, agents_dir=agents_dir, measured=measured)
        stray = [] if restored or sys.exc_info()[0] is not None else stray_roots(violations)
        if stray:
            quarantine_stray(ctx, ws, iteration, stray)
            violations = check(ws, before, pending=pending, agents_dir=agents_dir, measured=measured)
        if violations:
            raise MethodFailure("Qwen Code session left a workspace hygiene violation: " + "; ".join(violations[:5]))
        if restored and sys.exc_info()[0] is None:
            raise MeasuredPackageMutation("Proposer modified measured packages; original code restored")
    if stray:
        raise StrayEntriesRejected("Qwen Code session left stray entries")
    return result
