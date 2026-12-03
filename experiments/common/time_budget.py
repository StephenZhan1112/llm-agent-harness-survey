"""Wall-clock search budget and nomination reserve.

A run's search deadline is started + wall - reserve. The reserve is the projected time to finish the run's
nomination, min(14400, max(1800, ceil(1.5 * N * d / p + 900))) seconds, recomputed as the run proceeds:
N is the number of V episodes its nomination would still run, d the mean of its observed episode walls
(V-phase preferred, from MIN_OBSERVATIONS on; the benchmark prior before), and p its measured episode
concurrency over the same observations, never above the configured nomination parallelism (the configured
value before MIN_OBSERVATIONS). At the deadline every search-phase gate gets the ordinary budget stop with
reason "time": exactly BudgetExhausted, never a subclass, because readers match the type
name. Nomination is never time-stopped. The dispatcher's 86,400 s wall stays the hard backstop.

Inert unless SEARCH_TIME_BUDGET is set. Only activate() sets it, in the controller process, and every
process the controller starts inherits it. The controller (the owner, ENV owner_pid) holds the
authoritative state in memory. Any other process (panel workers, episode subprocesses) reads
TIME_BUDGET.json and fails open on an unreadable file. SEARCH_TIME_EXHAUSTED.json, created once by the
first process that sees exhaustion, is the cross-process latch of the stop, because adapters drop
exception attributes. Stdlib only; Python 3.9 compatible; importing this module does nothing.
"""
import inspect
import json
import math
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

class BudgetExhausted(RuntimeError):
    pass


CONTROLLER_MAX_SECONDS = 86_400

POLICY = "search_deadline_v1"
REFUSAL_POLICY = "refusal_retry3_scored_v1"
MH_TOOL_DENIAL_POLICY = "tool_denial_passthrough_v1"
ENV = "SEARCH_TIME_BUDGET"
ENV_SCHEMA = "search_time_budget_env/1"
STATE_SCHEMA = "search_time_budget/1"
MARKER_SCHEMA = "search_time_exhausted/1"
OBSERVATION_SCHEMA = "episode_wall/1"
STATE_FILE = "TIME_BUDGET.json"
OBSERVATIONS_FILE = "TIME_BUDGET_OBSERVATIONS.jsonl"
MARKER_FILE = "SEARCH_TIME_EXHAUSTED.json"
RESERVE_FACTOR = 1.5
RESERVE_ADD_S = 900
RESERVE_MIN_S = 1800
RESERVE_MAX_S = 14400
RECOMPUTE_INTERVAL_S = 60
MIN_OBSERVATIONS = 5
EPISODE_PRIOR_S = {"APPW": 300.0, "TAU2T": 240.0, "SCIW": 900.0, "TB21": 1800.0}
BENCHMARK_ALIASES = {"APPWORLD": "APPW", "TAU2": "TAU2T", "TAU2_TELECOM": "TAU2T", "SCIENCEWORLD": "SCIW",
                     "TERMINAL": "TB21", "TERMINALBENCH": "TB21"}
STOP_TIME, STOP_BUDGET = "time", "budget"

SEARCH, NOMINATION = "search", "nomination"
_UNKNOWN = object()
_FAILED = object()
_OWNER = None                 # this process's TimeBudget, set by activate()
_ENV_CACHE = (None, None)     # (raw ENV string, parsed dict or None)
_STATE_CACHE = {}             # state path -> ((st_ino, st_mtime_ns, st_size), state)
_LOGGED = set()


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _utc(epoch):
    try:
        return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return None


def _log_once(key, message):
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    try:
        sys.stderr.write("time_budget: %s\n" % message)
        sys.stderr.flush()
    except Exception:
        pass


def _json_bytes(value):
    return (json.dumps(value, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n").encode("utf-8")


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _read_json(path):
    try:
        with open(str(path), "rb") as stream:
            return json.loads(stream.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


def reserve_seconds(*, nomination_episodes, episode_seconds, parallelism):
    """Pure and exact: min(14400, max(1800, ceil(1.5 * N * d / p + 900))) seconds.

    N an int >= 0, d a finite number > 0, p a finite number >= 1 (an int when configured, a real number
    when measured)."""
    if not isinstance(nomination_episodes, int) or isinstance(nomination_episodes, bool) or nomination_episodes < 0:
        raise ValueError("nomination_episodes must be an int >= 0")
    if not _number(episode_seconds) or episode_seconds <= 0:
        raise ValueError("episode_seconds must be a finite number > 0")
    if not _number(parallelism) or parallelism < 1:
        raise ValueError("parallelism must be a finite number >= 1")
    value = math.ceil(Fraction(RESERVE_FACTOR) * nomination_episodes * Fraction(episode_seconds)
                      / Fraction(parallelism) + RESERVE_ADD_S)
    return min(RESERVE_MAX_S, max(RESERVE_MIN_S, int(value)))


def process_start_epoch():
    """This process's creation time as an epoch (/proc/self/stat field 22 / SC_CLK_TCK + /proc/stat btime),
    or None when unreadable. Both terms round down, so it is never later than the true start."""
    try:
        with open("/proc/self/stat", "rb") as stream:
            stat = stream.read().decode("ascii", "replace")
        ticks = int(stat[stat.rindex(")") + 1:].split()[19])   # fields after "(comm)" start at field 3
        hertz = os.sysconf("SC_CLK_TCK")
        boot = None
        with open("/proc/stat", "rb") as stream:
            for line in stream:
                if line.startswith(b"btime "):
                    boot = int(line.split()[1])
                    break
    except (OSError, ValueError, IndexError):
        return None
    if boot is None or hertz <= 0 or ticks < 0:
        return None
    value = boot + ticks / hertz
    return float(value) if math.isfinite(value) else None


def _canonical_benchmark(benchmark):
    if not isinstance(benchmark, str) or not benchmark:
        raise ValueError("benchmark must be a nonempty string")
    key = benchmark.upper()
    key = BENCHMARK_ALIASES.get(key, key)
    if key not in EPISODE_PRIOR_S:
        raise ValueError("Unknown benchmark for the time budget: " + benchmark)
    return key


def _nomination_provider(value):
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError("nomination_episodes must be an int >= 0")
        return value
    if callable(value):
        try:
            inspect.signature(value).bind()
        except TypeError:
            raise ValueError("nomination_episodes must be a zero-argument callable") from None
        except ValueError:
            raise ValueError("nomination_episodes callable has no inspectable signature") from None
        return value
    raise ValueError("nomination_episodes must be an int >= 0 or a zero-argument callable")


def _nomination_value(provider):
    value = provider() if callable(provider) else provider
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("nomination episode provider must return an int >= 0")
    return value


def _union_length(observations):
    total, start, end = 0.0, None, None
    for _, begin, finish in sorted(observations, key=lambda item: (item[1], item[2])):
        if end is None or begin > end:
            if end is not None:
                total += end - start
            start, end = begin, finish
        elif finish > end:
            end = finish
    if end is not None:
        total += end - start
    return total


def _observation(line, run_id):
    try:
        value = json.loads(line.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("schema") != OBSERVATION_SCHEMA or value.get("run_id") != run_id:
        return None
    phase, started, ended = value.get("phase"), value.get("started_epoch"), value.get("ended_epoch")
    if phase not in ("S", "V") or not _number(started) or not _number(ended) or ended <= started:
        return None
    return phase, float(started), float(ended)


def _marker_record(run_id, state, now, where):
    return {"schema": MARKER_SCHEMA, "policy": POLICY, "run_id": run_id,
            "deadline_epoch": state.get("deadline_epoch"), "deadline_utc": state.get("deadline_utc"),
            "reserve_seconds": state.get("reserve_seconds"), "observed_epoch": now, "observed_utc": _utc(now),
            "where": where, "pid": os.getpid(), "state_version": state.get("version")}


def _latch_marker(path, record):
    """Create the marker once with complete bytes (first writer wins) and return the winner's content."""
    existing = _read_json(path) if path.exists() else None
    if isinstance(existing, dict) and existing.get("schema") == MARKER_SCHEMA:
        return existing
    temporary = path.with_name("%s.%s.tmp" % (MARKER_FILE, uuid.uuid4().hex))
    try:
        fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            _write_all(fd, _json_bytes(record))
        finally:
            os.close(fd)
        try:
            os.link(str(temporary), str(path))   # atomic; fails when the marker exists
        except FileExistsError:
            pass
    except OSError as error:
        _log_once("marker", "cannot latch %s (%s)" % (MARKER_FILE, type(error).__name__))
        try:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                _write_all(fd, _json_bytes(record))
            finally:
                os.close(fd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(str(temporary))
        except OSError:
            pass
    winner = _read_json(path)
    return winner if isinstance(winner, dict) and winner.get("schema") == MARKER_SCHEMA else dict(record)


def _stop_record(marker, state):
    marker, state = marker or {}, state or {}

    def frozen(key):
        return marker[key] if key in marker else state.get(key)
    return json.loads(json.dumps({
        "deadline_epoch": frozen("deadline_epoch"), "deadline_utc": frozen("deadline_utc"),
        "started_epoch": state.get("started_epoch"), "wall_seconds": state.get("wall_seconds"),
        "reserve_seconds": frozen("reserve_seconds"), "reserve_inputs": state.get("reserve_inputs"),
        "observed_epoch": marker.get("observed_epoch"), "observed_utc": marker.get("observed_utc"),
        "where": marker.get("where"), "policy": POLICY}, default=str))


class TimeBudget:
    """The authoritative time budget of one run, held by its controller process (the owner)."""

    def __init__(self, *, run_id, run_dir, benchmark, method, nomination_episodes, parallelism, started_epoch,
                 start_source, wall_seconds, now, clock):
        self.run_id, self.run_dir, self.clock = run_id, run_dir, clock
        self.state_path = run_dir / STATE_FILE
        self.observations_path = run_dir / OBSERVATIONS_FILE
        self.marker_path = run_dir / MARKER_FILE
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.nomination = nomination_episodes
        self.parallelism = parallelism
        self.prior = EPISODE_PRIOR_S[benchmark]
        self.observations, self.offset = [], 0
        self.recomputed = now
        self.logged = set()
        inputs, reserve = self.projection(_nomination_value(nomination_episodes))
        deadline = started_epoch + wall_seconds - reserve
        policies = {"refusal": REFUSAL_POLICY, "time_budget": POLICY}
        if method.upper() == "MH":
            policies["mh_tool_denial"] = MH_TOOL_DENIAL_POLICY
        self.state = {
            "schema": STATE_SCHEMA, "policy": POLICY, "run_policies": policies, "run_id": run_id,
            "benchmark": benchmark, "method": method, "owner_pid": self.pid, "started_epoch": started_epoch,
            "started_utc": _utc(started_epoch), "start_source": start_source, "wall_seconds": wall_seconds,
            "phase": SEARCH, "deadline_epoch": deadline, "deadline_utc": _utc(deadline), "reserve_seconds": reserve,
            "reserve_inputs": inputs, "recomputed_epoch": now, "version": 1, "nomination_entered_epoch": None,
            "nomination_entered_where": None, "search_time_exhausted": None}

    def now(self, now=None):
        if now is not None:
            if not _number(now):
                raise ValueError("now must be a finite number")
            return float(now)
        return float(self.clock() if self.clock is not None else time.time())

    def log_once(self, key, message):
        _log_once("%s:%s:%s" % (self.pid, self.run_id, key), message)

    def write_state(self, exclusive=False):
        if exclusive:
            fd = os.open(str(self.state_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                _write_all(fd, _json_bytes(self.state))
            finally:
                os.close(fd)
            return
        self.state["version"] += 1
        temporary = self.state_path.with_name("%s.%s.tmp" % (STATE_FILE, uuid.uuid4().hex))
        try:
            with open(str(temporary), "wb") as stream:
                stream.write(_json_bytes(self.state))
            os.replace(str(temporary), str(self.state_path))
        finally:
            try:
                os.unlink(str(temporary))
            except OSError:
                pass

    def read_observations(self):
        try:
            with open(str(self.observations_path), "rb") as stream:
                if os.fstat(stream.fileno()).st_size < self.offset:   # replaced file: start over
                    self.observations, self.offset = [], 0
                stream.seek(self.offset)
                data = stream.read()
        except FileNotFoundError:
            return
        end = data.rfind(b"\n")   # an incomplete last line is read at the next recompute
        if end < 0:
            return
        self.offset += end + 1
        for line in data[:end + 1].splitlines():
            item = _observation(line, self.run_id)
            if item is not None:
                self.observations.append(item)

    def projection(self, nomination):
        everything = self.observations
        validation = [item for item in everything if item[0] == "V"]
        if len(validation) >= MIN_OBSERVATIONS:
            chosen, source = validation, "observed_v"
        elif len(everything) >= MIN_OBSERVATIONS:
            chosen, source = everything, "observed_all"
        else:
            chosen, source = None, "prior"
        measured = None
        if chosen is None:
            seconds, parallelism = self.prior, self.parallelism
        else:
            walls = [finish - begin for _, begin, finish in chosen]
            seconds = sum(walls) / len(walls)
            # Time-weighted concurrency while any episode was active: the panel throughput the run really
            # achieved under its resource and call-gate admission, which can be far below the configured
            # worker count.
            measured = sum(walls) / _union_length(chosen)
            parallelism = min(self.parallelism, max(1.0, measured))
        reserve = reserve_seconds(nomination_episodes=nomination, episode_seconds=seconds, parallelism=parallelism)
        inputs = {"nomination_episodes": nomination, "episode_seconds": seconds, "episode_seconds_source": source,
                  "observations_v": len(validation), "observations_all": len(everything),
                  "parallelism": parallelism, "parallelism_configured": self.parallelism,
                  "parallelism_measured": measured, "factor": RESERVE_FACTOR, "add_seconds": RESERVE_ADD_S,
                  "min_seconds": RESERVE_MIN_S, "max_seconds": RESERVE_MAX_S}
        return inputs, reserve

    def frozen(self):
        return (self.state["phase"] != SEARCH or self.state["search_time_exhausted"] is not None
                or self.marker_path.exists())

    def recompute_due(self, now):
        return (self.recomputed is None or abs(now - self.recomputed) >= RECOMPUTE_INTERVAL_S) and not self.frozen()

    def recompute(self, now, nomination):
        self.recomputed = now
        if self.frozen():
            return
        try:
            self.read_observations()
            inputs, reserve = self.projection(nomination)
        except Exception as error:   # keep the last deadline
            self.log_once("recompute", "recompute failed (%s: %s); the deadline is kept"
                          % (type(error).__name__, error))
            return
        deadline = self.state["started_epoch"] + self.state["wall_seconds"] - reserve
        self.state.update(reserve_inputs=inputs, recomputed_epoch=now)
        if deadline != self.state["deadline_epoch"]:
            self.state.update(deadline_epoch=deadline, deadline_utc=_utc(deadline), reserve_seconds=reserve)
            self.persist()

    def persist(self):
        try:
            self.write_state()
        except OSError as error:
            self.log_once("write", "cannot write %s (%s)" % (STATE_FILE, type(error).__name__))

    def check(self, where, now, latch=True):
        now = self.now(now)
        nomination = None
        if self.recompute_due(now):
            try:
                nomination = _nomination_value(self.nomination)   # outside the lock: it may take caller locks
            except Exception as error:
                nomination = _FAILED
                self.log_once("provider", "nomination episode provider failed (%s: %s); the deadline is kept"
                              % (type(error).__name__, error))
        with self.lock:
            if nomination is _FAILED:
                self.recomputed = now
            elif nomination is not None:
                self.recompute(now, nomination)
            if self.state["phase"] != SEARCH:
                return None
            if self.state["search_time_exhausted"] is not None:
                return _stop_record(self.state["search_time_exhausted"], self.state) if latch else True
            if now < self.state["deadline_epoch"] and not self.marker_path.exists():
                return None
            if not latch:
                return True
            marker = _latch_marker(self.marker_path, _marker_record(self.run_id, self.state, now, where))
            if self.state["search_time_exhausted"] is None:
                self.state["search_time_exhausted"] = marker
                self.persist()
            return _stop_record(marker, self.state)

    def enter_nomination(self, now, where):
        with self.lock:
            if self.state["phase"] == NOMINATION:
                return
            self.state.update(phase=NOMINATION, nomination_entered_epoch=now, nomination_entered_where=where)
            if self.state["search_time_exhausted"] is None and self.marker_path.exists():
                marker = _read_json(self.marker_path)
                if isinstance(marker, dict):
                    self.state["search_time_exhausted"] = marker
            self.persist()

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state, default=str))


def _env():
    global _ENV_CACHE
    raw = os.environ.get(ENV)
    if raw is None:
        return None
    cached_raw, cached = _ENV_CACHE
    if cached_raw == raw:
        return cached
    try:
        value = json.loads(raw)
    except ValueError:
        value = None
    parsed = None
    if (isinstance(value, dict) and value.get("schema") == ENV_SCHEMA
            and all(isinstance(value.get(key), str) and value.get(key)
                    for key in ("run_id", "state_path", "observations_path", "marker_path"))
            and isinstance(value.get("owner_pid"), int) and not isinstance(value.get("owner_pid"), bool)):
        parsed = value
    else:
        _log_once("env", "ignoring an invalid %s; this process does not time-stop" % ENV)
    _ENV_CACHE = (raw, parsed)
    return parsed


def _owner():
    owner, env = _OWNER, _env()
    if owner is None or env is None:
        return None
    pid = os.getpid()
    if (owner.pid != pid or env["owner_pid"] != pid or env["run_id"] != owner.run_id
            or env["state_path"] != str(owner.state_path)):
        return None   # a forked child, or another run's environment
    return owner


def _read_state(env):
    """A non-owner's view of the state file, cached by inode, mtime and size; None when unusable."""
    path = env["state_path"]
    try:
        info = os.stat(path)
    except OSError as error:
        _log_once("state:" + path, "cannot read %s (%s); this process does not time-stop"
                  % (STATE_FILE, type(error).__name__))
        return None
    key = (info.st_ino, info.st_mtime_ns, info.st_size)
    cached = _STATE_CACHE.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    state = _read_json(path)
    if not (isinstance(state, dict) and state.get("schema") == STATE_SCHEMA and state.get("run_id") == env["run_id"]
            and state.get("phase") in (SEARCH, NOMINATION) and _number(state.get("deadline_epoch"))):
        _log_once("state:" + path, "unusable %s; this process does not time-stop" % STATE_FILE)
        return None
    _STATE_CACHE[path] = (key, state)
    return state


def _check(where, now, latch=True):
    env = _env()
    if env is None:
        return None
    owner = _owner()
    if owner is not None:
        return owner.check(where, now, latch)
    if now is None:
        now = time.time()
    elif not _number(now):
        raise ValueError("now must be a finite number")
    state = _read_state(env)
    if state is None or state["phase"] != SEARCH:
        return None
    marker_path = Path(env["marker_path"])
    if now < state["deadline_epoch"] and not marker_path.exists():
        return None
    if not latch:
        return True
    marker = _latch_marker(marker_path, _marker_record(env["run_id"], state, now, where))
    return _stop_record(marker, state)


def _ledger_phase(ledger, run_id):
    try:
        with ledger.connect() as connection:
            row = connection.execute("SELECT phase FROM reserve_floors WHERE run_id=?", (run_id,)).fetchone()
    except Exception as error:
        _log_once("ledger_phase", "cannot read the ledger budget phase (%s); the call is not time-stopped"
                  % type(error).__name__)
        return _UNKNOWN
    return None if row is None else row[0]


def active_run_id():
    """The run whose time budget this process tree carries, or None."""
    env = _env()
    return env["run_id"] if env is not None else None


def activate(*, run_id, run_dir, benchmark, method, nomination_episodes, parallelism, started_epoch=None,
             wall_seconds=None, now=None, clock=None):
    """Controller entry, once per process, before any hook or gateway is built: write TIME_BUDGET.json
    (O_EXCL; a run directory is never resumed), set ENV for every process this one starts, and return the
    owner. clock (a zero-argument epoch callable) and now are test doubles; production passes neither."""
    global _OWNER
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a nonempty string")
    if not isinstance(method, str) or not method:
        raise ValueError("method must be a nonempty string")
    bench = _canonical_benchmark(benchmark)
    provider = _nomination_provider(nomination_episodes)
    if not isinstance(parallelism, int) or isinstance(parallelism, bool) or parallelism < 1:
        raise ValueError("parallelism must be an int >= 1")
    if clock is not None and not callable(clock):
        raise ValueError("clock must be callable")
    if now is None:
        now = clock() if clock is not None else time.time()
    if not _number(now):
        raise ValueError("now must be a finite number")
    if started_epoch is None:
        started_epoch, source = process_start_epoch(), "proc_self_stat"
        if started_epoch is None:
            started_epoch, source = now, "time_at_activation"
    elif _number(started_epoch):
        source = "explicit"
    else:
        raise ValueError("started_epoch must be a finite number")
    if wall_seconds is None:
        wall_seconds = CONTROLLER_MAX_SECONDS
    if not _number(wall_seconds) or wall_seconds <= 0:
        raise ValueError("wall_seconds must be a finite number > 0")
    if run_dir is None:
        raise ValueError("run_dir is required")
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    owner = TimeBudget(run_id=run_id, run_dir=directory.resolve(), benchmark=bench, method=method,
                       nomination_episodes=provider, parallelism=parallelism, started_epoch=float(started_epoch),
                       start_source=source, wall_seconds=wall_seconds, now=float(now), clock=clock)
    owner.write_state(exclusive=True)
    os.environ[ENV] = json.dumps({"schema": ENV_SCHEMA, "run_id": run_id, "state_path": str(owner.state_path),
                                  "observations_path": str(owner.observations_path),
                                  "marker_path": str(owner.marker_path), "owner_pid": owner.pid}, sort_keys=True)
    _OWNER = owner
    return owner


def set_nomination_provider(provider):
    """Owner only (a no-op elsewhere or when inactive): replace the nomination episode count or provider."""
    owner = _owner()
    if owner is None:
        return None
    provider = _nomination_provider(provider)
    with owner.lock:
        owner.nomination = provider
        owner.recomputed = None   # recompute at the next check
    return None


def search_time_exhausted(*, where, now=None):
    """The stop record when the active run's search time is exhausted (phase search, and the marker exists or
    now >= deadline), creating the marker on first sight; otherwise None."""
    return _check(where, now)


def raise_if_search_time_exhausted(*, where, phase=None, ledger=None, run_id=None, now=None):
    """Raise the time stop for a search call past the deadline. A call is a search call when phase is
    "search"; with no phase, when the run's ledger reserve_floors phase is "search" or absent (read only
    once the time is exhausted; an unreadable phase never stops). Another run's call is never stopped."""
    env = _env()
    if env is None or (run_id is not None and run_id != env["run_id"]):
        return None
    if phase is not None and phase != SEARCH:
        return None
    if phase is None and ledger is not None:
        if not _check(where, now, latch=False):
            return None
        current = _ledger_phase(ledger, env["run_id"])
        if current is _UNKNOWN or current not in (None, SEARCH):
            return None
    record = _check(where, now)
    if record is not None:
        raise time_exhausted_error(record)
    return None


def observe_episode(run_id, *, phase, started_epoch, ended_epoch, status=None):
    """Any process: append one episode wall to the active run's observations (measurement only: never
    raises; a no-op unless this process tree carries run_id's time budget)."""
    try:
        env = _env()
        if env is None or env["run_id"] != run_id or phase not in ("S", "V"):
            return None
        if not _number(started_epoch) or not _number(ended_epoch):
            return None
        line = json.dumps({"schema": OBSERVATION_SCHEMA, "run_id": run_id, "phase": phase,
                           "started_epoch": float(started_epoch), "ended_epoch": float(ended_epoch),
                           "wall_s": float(ended_epoch) - float(started_epoch), "status": status,
                           "pid": os.getpid()}, sort_keys=True, default=str) + "\n"
        fd = os.open(env["observations_path"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))   # one write per line: concurrent appends never interleave
        finally:
            os.close(fd)
    except Exception:
        pass
    return None


def enter_nomination_phase(*, where, now=None):
    """Owner only (a no-op elsewhere or when inactive); idempotent: freeze the deadline and end time stops."""
    owner = _owner()
    if owner is None:
        return None
    owner.enter_nomination(owner.now(now), where)
    return None


def stop_reason(exc=None):
    """"time" when an exception in exc's cause/context chain has reason "time", or the active run's marker
    exists; otherwise "budget"."""
    stack, seen = [exc], set()
    while stack:
        error = stack.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        try:
            if getattr(error, "reason", None) == STOP_TIME:
                return STOP_TIME
            stack.extend((getattr(error, "__cause__", None), getattr(error, "__context__", None)))
        except Exception:
            continue
    env = _env()
    if env is not None and os.path.exists(env["marker_path"]):
        return STOP_TIME
    return STOP_BUDGET


def stop_record():
    """None unless the active run's marker exists; else the stop record from the marker and the state."""
    env = _env()
    if env is None or not os.path.exists(env["marker_path"]):
        return None
    marker = _read_json(env["marker_path"])
    owner = _owner()
    state = owner.snapshot() if owner is not None else _read_state(env)
    return _stop_record(marker if isinstance(marker, dict) else {}, state)


def time_exhausted_error(record):
    """The time stop: exactly BudgetExhausted, reason "time", details the stop record."""
    record = dict(record or {})
    run_id = record.get("run_id") or active_run_id() or "run"
    error = BudgetExhausted("%s: search time budget exhausted at deadline %s (nomination reserve %s s)"
                            % (run_id, record.get("deadline_utc"), record.get("reserve_seconds")))
    error.reason = STOP_TIME
    error.details = record
    return error
