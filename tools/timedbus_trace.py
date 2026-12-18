"""Record nybulah ``simx.TimedBus`` operations made by nybulah's tests as replayable tick traces.

As a pytest plugin (``-p timedbus_trace``) it writes one gzipped JSON lines trace per test and
bus; as a CLI it runs nybulah's timing tests with it, reports, and with ``--verify`` replays the
traces on a reference model. Trace format: tests/fixtures/timedbus/README.md.
"""

import argparse
import fnmatch
import gzip
import hashlib
import importlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
from tqdm import tqdm

TICKS_PER_US = 16
LINES = (0x01, 0x02, 0x10)
ATN = 0x04
HISTORY, SCHEDULED = 16, 64
TOLERANCE = 1e-9
MAX_OPS = 2500
MAX_NAME = 120
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "out" / "timedbus-trace"
TESTS = (
    "tests/test_proto_x.py",
    "tests/test_proto_xb.py",
    "tests/test_proto_srq.py",
    "tests/test_stream.py",
    "tests/test_sdrgap.py",
    "tests/test_hwcheck.py",
)
STATS = (
    "ops",
    "mismatch",
    "level_before_last_edge",
    "record_clamped",
    "record_noop",
    "record_time_back",
    "level_time_back",
    "schedule_pops",
    "schedule_minus_inf",
    "settles_never",
    "level_peers",
    "truncated",
)


def cap_rule(rule):
    """(glob, n) of a ``GLOB=N`` rule."""
    glob, _, n = rule.rpartition("=")
    return glob, int(n)


def cap_for(nodeid, default, rules):
    """Ops kept by a test: the first matching rule's, else default."""
    return next((n for glob, n in rules if fnmatch.fnmatchcase(nodeid, glob)), default)


def dedupe(out_dir):
    """Remove traces whose ops repeat an earlier trace's (by name); removed name -> kept name."""
    seen, removed = {}, {}
    for path in sorted(pathlib.Path(out_dir).glob("*.jsonl.gz")):
        with gzip.open(path, "rb") as f:
            f.readline()
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest in seen:
            removed[path.name] = seen[digest]
            path.unlink()
        else:
            seen[digest] = path.name
    return removed


class OffGrid(ValueError):
    """A time that is not a whole number of ticks."""


def ticks(t):
    """Integer ticks of t microseconds; None for -inf or inf; OffGrid off the tick grid."""
    t = float(t)
    if math.isinf(t):
        return None
    v = t * TICKS_PER_US
    r = round(v)
    if abs(v - r) > TOLERANCE:
        raise OffGrid(t)
    return int(r)


def file_stem(nodeid):
    """File name stem for a test node id."""
    stem = re.sub(
        r"[^A-Za-z0-9_.=-]+", "_", nodeid.removeprefix("tests/").replace(".py::", "__")
    ).strip("_")
    if len(stem) > MAX_NAME:
        stem = stem[:MAX_NAME] + "-" + hashlib.sha1(nodeid.encode()).hexdigest()[:8]
    return stem


def source_name(src):
    """``host``, the drive's class name, or ``<class>.<tag>`` for a ``(drive, tag)`` source."""
    if isinstance(src, str):
        return src
    if isinstance(src, tuple):
        return ".".join([type(src[0]).__name__] + [str(s) for s in src[1:]])
    return type(src).__name__


class GridRng:
    """Generator whose ``uniform`` draws are snapped to multiples of ``quantum()`` (unsnapped
    when it returns None); every other attribute is the wrapped generator's."""

    def __init__(self, rng, quantum):
        self._rng = rng
        self._quantum = quantum

    def uniform(self, low=0.0, high=1.0, size=None):
        """Draw from the wrapped generator, then snap inside [low, high]."""
        x = self._rng.uniform(low, high, size)
        q = self._quantum()
        if not q:
            return x
        snapped = np.clip(np.round(x / q), np.ceil(low / q), np.floor(high / q)) * q
        return float(snapped) if size is None else snapped

    def __getattr__(self, name):
        return getattr(self._rng, name)


class BusTrace:
    """Ops of one bus within one test."""

    def __init__(self, bus, born):
        self.bus, self.born, self.rise = bus, born, bus.rise
        self.ops, self.sources = [], {}
        self.inner = 0
        self.last, self.skipped = {}, {}

    def src(self, src):
        """Id of src, announcing a new one."""
        key = src if isinstance(src, (str, tuple)) else id(src)
        if key not in self.sources:
            self.sources[key] = len(self.sources)
            self.ops.append({"op": "source", "src": self.sources[key], "name": source_name(src)})
        return self.sources[key]

    def thin(self, kind, result, every):
        """Whether to skip a query: its result repeats the bus's previous one of that kind and
        fewer than every - 1 have been skipped since one was kept."""
        repeat = kind in self.last and self.last[kind] == result
        self.last[kind] = result
        if repeat and self.skipped.get(kind, 0) < every - 1:
            self.skipped[kind] = self.skipped.get(kind, 0) + 1
            return True
        self.skipped[kind] = 0
        return False


class Recorder:
    """Ops of every bus a test touches: all record and schedule ops, level and settles ops
    thinned by query_every, max_ops in all."""

    def __init__(self, nodeid, max_ops, query_every=1):
        self.nodeid, self.max_ops, self.query_every = nodeid, max_ops, query_every
        self.buses = {}
        self.born = set()
        self.count = self.calls = 0
        self.truncated = False
        self.problems = {}
        self.outcome = None

    def trace(self, bus):
        """The bus's trace; None for a bus first seen once capped."""
        if bus not in self.buses:
            if self.truncated:
                return None
            self.buses[bus] = BusTrace(bus, id(bus) in self.born)
        return self.buses[bus]

    def add(self, bt, kind, build, result=None):
        """Append the op build() makes, unless thinned or capped; note off-grid times."""
        self.calls += 1
        if self.truncated:
            return
        if kind in ("level", "settles") and bt.thin(kind, result, self.query_every):
            return
        if self.count >= self.max_ops:
            self.truncated = True
            return
        try:
            op = build()
        except OffGrid as e:
            reason = f"{kind} time off the tick grid"
            self.problems.setdefault(reason, []).append(e.args[0])
            return
        bt.ops.append(op)
        self.count += 1

    def check(self):
        """Reasons this test's traces are unusable."""
        out = [f"{k} ({len(v)}x, first {v[0]!r} us)" for k, v in self.problems.items()]
        for i, bt in enumerate(self.buses.values()):
            if not bt.born:
                out.append(f"bus {i} created outside the test")
            if bt.bus.rise != bt.rise:
                out.append(f"bus {i} rise changed")
            try:
                ticks(bt.rise)
            except OffGrid:
                out.append(f"bus {i} rise {bt.rise} off the tick grid")
        return out

    def write(self, out_dir):
        """Write the traces; the manifest entry."""
        problems = self.check()
        entry = {"test": self.nodeid, "outcome": self.outcome, "files": [], "dropped": problems}
        entry.update(truncated=self.truncated, calls=self.calls, kept=self.count)
        if problems:
            return entry
        stem = file_stem(self.nodeid)
        for i, bt in enumerate(self.buses.values()):
            name = f"{stem}.bus{i}.jsonl.gz" if i else f"{stem}.jsonl.gz"
            header = {"test": self.nodeid, "rise": ticks(bt.rise), "lines": list(LINES)}
            rows = [header] + bt.ops + ([{"op": "truncated"}] if self.truncated else [])
            data = "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in rows)
            path = pathlib.Path(out_dir) / name
            with open(path, "wb") as f:
                with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
                    gz.write(data.encode())
            ops = sum(op["op"] != "source" for op in bt.ops)
            entry["files"].append({"name": name, "ops": ops, "bytes": path.stat().st_size})
        return entry


class Instrument:
    """Class-level wrappers on nybulah.simx feeding the current Recorder."""

    def __init__(self, simx):
        self.simx = simx
        self.saved = []
        self.recorder = None

    def _patch(self, cls, name, make):
        orig = cls.__dict__[name]
        self.saved.append((cls, name, orig))
        setattr(cls, name, make(orig))

    def trace(self, bus):
        """The current test's trace of bus, if recording."""
        return self.recorder.trace(bus) if self.recorder else None

    def _bus_init(self, orig):
        def init(bus, *a, **kw):
            if self.recorder:
                self.recorder.born.add(id(bus))
            orig(bus, *a, **kw)

        return init

    def _record(self, orig):
        def record(bus, src, value, t):
            bt = self.trace(bus)
            if bt and not bt.inner:
                self.recorder.add(
                    bt,
                    "record",
                    lambda: {
                        "op": "record",
                        "src": bt.src(src),
                        "value": int(value),
                        "t": ticks(t),
                    },
                )
            return orig(bus, src, value, t)

        return record

    def _schedule(self, orig):
        def schedule(bus, src, changes, t):
            bt = self.trace(bus)
            if bt is None:
                return orig(bus, src, changes, t)
            if not bt.inner:
                self.recorder.add(
                    bt,
                    "schedule",
                    lambda: {
                        "op": "schedule",
                        "src": bt.src(src),
                        "changes": [[ticks(at), int(v)] for at, v in changes],
                        "t": None if t == -math.inf else ticks(t),
                    },
                )
            bt.inner += 1
            try:
                return orig(bus, src, changes, t)
            finally:
                bt.inner -= 1

        return schedule

    def _level(self, orig):
        timed = self.simx.TimedDrive1541

        def level(bus, t):
            host = bus.host_lines
            peers = 0
            for d in bus.devices:
                if not isinstance(d, timed):
                    peers |= d.drive_lines()
            result = orig(bus, t)
            bt = self.trace(bus)
            if bt:
                self.recorder.add(
                    bt,
                    "level",
                    lambda: {
                        "op": "level",
                        "t": ticks(t),
                        "result": int(result),
                        "host": int(host),
                        "peers": int(peers),
                    },
                    int(result),
                )
            return result

        return level

    def _settles(self, orig):
        def settles(bus, t):
            result = orig(bus, t)
            bt = self.trace(bus)
            if bt:
                self.recorder.add(
                    bt,
                    "settles",
                    lambda: {"op": "settles", "t": ticks(t), "result": ticks(result)},
                    float(result),
                )
            return result

        return settles

    @staticmethod
    def _adapter_init(orig):
        def init(adapter, *a, **kw):
            orig(adapter, *a, **kw)
            adapter.rng = GridRng(adapter.rng, lambda: 1 / TICKS_PER_US)

        return init

    @staticmethod
    def _drive_init(orig):
        def init(drive, *a, **kw):
            orig(drive, *a, **kw)
            drive.rng = GridRng(
                drive.rng,
                lambda: 1 / (TICKS_PER_US * drive.read_jitter) if drive.read_jitter else None,
            )

        return init

    def install(self):
        """Wrap TimedBus and the adapter's and drive's generators."""
        simx = self.simx
        for name, make in (
            ("__init__", self._bus_init),
            ("record", self._record),
            ("schedule", self._schedule),
            ("level", self._level),
            ("settles", self._settles),
        ):
            self._patch(simx.TimedBus, name, make)
        self._patch(simx.SimX, "__init__", self._adapter_init)
        self._patch(simx.TimedDrive1541, "__init__", self._drive_init)

    def uninstall(self):
        """Restore the wrapped methods."""
        for cls, name, orig in reversed(self.saved):
            setattr(cls, name, orig)
        self.saved.clear()


class Plugin:
    """pytest plugin: one Recorder per test, written at teardown."""

    def __init__(self, config):
        self.out = pathlib.Path(config.getoption("timedbus_out"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_ops = config.getoption("timedbus_max_ops")
        self.caps = [cap_rule(r) for r in config.getoption("timedbus_max_ops_for")]
        self.query_every = config.getoption("timedbus_query_every")
        worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
        manifest = pathlib.Path(config.getoption("timedbus_manifest") or self.out)
        manifest.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest / f"manifest-{worker}.jsonl"
        self.instrument = Instrument(importlib.import_module("nybulah.simx"))
        self.instrument.install()
        self.progress = None

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_setup(self, item):
        """Start recording before the test's fixtures."""
        self.instrument.recorder = Recorder(
            item.nodeid, cap_for(item.nodeid, self.max_ops, self.caps), self.query_every
        )
        yield

    def pytest_runtest_logreport(self, report):
        """Note the call outcome; advance the progress bar on the controller."""
        rec = self.instrument.recorder
        if rec and rec.nodeid == report.nodeid and report.when == "call":
            rec.outcome = report.outcome
        if self.progress is not None and report.when == "teardown":
            self.progress.update()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_teardown(self, item):
        """Write the test's traces once its fixtures are gone."""
        yield
        rec, self.instrument.recorder = self.instrument.recorder, None
        if rec is None or rec.nodeid != item.nodeid:
            return
        entry = rec.write(self.out)
        with open(self.manifest, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def pytest_collection_finish(self, session):
        """Progress over the collected tests without xdist."""
        if not os.environ.get("PYTEST_XDIST_WORKER") and session.items:
            self.progress = tqdm(
                total=len(session.items), desc="tests", unit="test", file=sys.stderr
            )

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        """Progress over the collected tests on the xdist controller."""
        del node
        if self.progress is None:
            self.progress = tqdm(total=len(ids), desc="tests", unit="test", file=sys.stderr)

    def close(self):
        """Restore nybulah and close the bar."""
        self.instrument.uninstall()
        if self.progress is not None:
            self.progress.close()


def pytest_addoption(parser):
    """Plugin options."""
    group = parser.getgroup("timedbus", "TimedBus trace capture")
    group.addoption("--timedbus-out", default=None, help="trace output directory (enables)")
    group.addoption("--timedbus-max-ops", type=int, default=MAX_OPS, help="ops kept per test")
    group.addoption(
        "--timedbus-max-ops-for",
        action="append",
        default=[],
        help="GLOB=N: ops kept by tests whose node id matches GLOB (first match)",
    )
    group.addoption(
        "--timedbus-query-every",
        type=int,
        default=1,
        help="keep a level or settles op repeating the previous result once per this many",
    )
    group.addoption("--timedbus-manifest", default=None, help="manifest directory")


def pytest_configure(config):
    """Install the instrumentation when --timedbus-out is given."""
    if config.getoption("timedbus_out"):
        config.pluginmanager.register(Plugin(config), "timedbus-trace")


def pytest_unconfigure(config):
    """Remove the instrumentation."""
    plugin = config.pluginmanager.get_plugin("timedbus-trace")
    if plugin is not None:
        plugin.close()
        config.pluginmanager.unregister(plugin)


class Model:
    """Reference TimedBus in ticks, driven by a trace; ``<class>.<tag>`` sources keep the
    scheduled history length."""

    def __init__(self, rise):
        self.rise = rise
        self.edges = {}
        self.names = {}

    def record(self, src, value, t):
        """TimedBus.record."""
        keep = SCHEDULED if "." in self.names[src] else HISTORY
        for line in LINES:
            hist = self.edges.setdefault((src, line), [(-math.inf, False)])
            state = bool(value & line)
            if hist[-1][1] != state:
                hist.append((max(t, hist[-1][0]), state))
                del hist[:-keep]

    def schedule(self, src, changes, t):
        """TimedBus.schedule; None is -inf."""
        t = -math.inf if t is None else t
        for line in LINES:
            hist = self.edges.get((src, line))
            while hist and len(hist) > 1 and hist[-1][0] > t:
                hist.pop()
        for at, value in changes:
            self.record(src, value, at)

    def level(self, t, host, peers):
        """TimedBus.level."""
        v = host & ATN
        for (_, line), hist in self.edges.items():
            if v & line:
                continue
            for ti, si in reversed(hist):
                if ti <= t:
                    if si or t < ti + self.rise:
                        v |= line
                    break
        return v | peers

    def settles(self, t):
        """TimedBus.settles; None for never."""
        times = [
            ti + (0 if si else self.rise)
            for hist in self.edges.values()
            for ti, si in hist[1:]
            if t < ti + (0 if si else self.rise)
        ]
        return min(times) if times else None

    def last(self, src):
        """Latest (time, state) of each line of src."""
        return [self.edges.get((src, line), [(-math.inf, False)])[-1] for line in LINES]

    def pending(self, src, t):
        """Edges of src after t."""
        t = -math.inf if t is None else t
        return sum(sum(ti > t for ti, _ in self.edges.get((src, line), [])[1:]) for line in LINES)

    def latest(self):
        """Latest edge time on the bus."""
        return max((h[-1][0] for h in self.edges.values()), default=-math.inf)


def read_trace(path):
    """(header, ops) of a trace file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[0], rows[1:]


def replay(path):
    """Replay a trace on Model: counts of ops, result mismatches and usage features."""
    header, ops = read_trace(path)
    model = Model(header["rise"])
    stats = dict.fromkeys(STATS, 0)
    prev = {}
    for op in ops:
        kind = op["op"]
        if kind == "source":
            model.names[op["src"]] = op["name"]
        elif kind == "truncated":
            stats["truncated"] = 1
        elif kind == "record":
            changing = [
                ti
                for (ti, si), ln in zip(model.last(op["src"]), LINES)
                if si != bool(op["value"] & ln)
            ]
            stats["record_clamped"] += any(op["t"] < ti for ti in changing)
            stats["record_noop"] += not changing
            stats["record_time_back"] += op["t"] < prev.get(("record", op["src"]), -math.inf)
            prev["record", op["src"]] = op["t"]
            model.record(op["src"], op["value"], op["t"])
        elif kind == "schedule":
            stats["schedule_minus_inf"] += op["t"] is None
            stats["schedule_pops"] += model.pending(op["src"], op["t"])
            model.schedule(op["src"], op["changes"], op["t"])
        elif kind == "level":
            stats["level_before_last_edge"] += op["t"] < model.latest()
            stats["level_peers"] += op["peers"] != 0
            stats["level_time_back"] += op["t"] < prev.get("level", -math.inf)
            prev["level"] = op["t"]
            stats["mismatch"] += model.level(op["t"], op["host"], op["peers"]) != op["result"]
        else:
            stats["settles_never"] += op["result"] is None
            stats["mismatch"] += model.settles(op["t"]) != op["result"]
        stats["ops"] += kind not in ("source", "truncated")
    return stats


def nybulah_env(nybulah, work, drivecode=None):
    """Environment for pytest in the nybulah tree that leaves the tree unwritten."""
    env = dict(os.environ)
    path = [str(pathlib.Path(__file__).resolve().parent), str(nybulah), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in path if p)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NUMBA_CACHE_DIR"] = str(work / "numba")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "2"
    if drivecode:
        env["NYBULAH_DRIVECODE"] = str(pathlib.Path(drivecode).resolve())
    return env


def capture_argv(args, manifest):
    """pytest command line for the capture run."""
    argv = [args.python, "-m", "pytest", "-p", "timedbus_trace", "-p", "no:cacheprovider", "-q"]
    argv += ["--rootdir", str(args.nybulah.resolve())]
    argv += ["--timedbus-out", str(pathlib.Path(args.out).resolve())]
    argv += ["--timedbus-max-ops", str(args.max_ops), "--timedbus-manifest", str(manifest)]
    argv += ["--timedbus-query-every", str(args.query_every)]
    for rule in args.max_ops_for:
        argv += ["--timedbus-max-ops-for", rule]
    if args.jobs != "0":
        argv += ["-n", args.jobs]
    if args.k:
        argv += ["-k", args.k]
    if args.m:
        argv += ["-m", args.m]
    return argv + list(args.tests or TESTS)


def load_manifest(manifest):
    """Manifest entries of a run."""
    entries = []
    for path in sorted(pathlib.Path(manifest).glob("manifest-*.jsonl")):
        entries += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return entries


def print_report(entries, out=None):
    """Print the traces written and the tests dropped."""
    files = sorted((f for e in entries for f in e["files"]), key=lambda f: f["name"])
    for f in files:
        print(f"{f['ops']:8d} {f['bytes']:9d}  {f['name']}", file=out)
    dropped = [e for e in entries if e["dropped"]]
    for e in dropped:
        print(f"dropped {e['test']}: {'; '.join(sorted(set(e['dropped'])))}", file=out)
    print(
        f"{len(files)} traces, {sum(f['ops'] for f in files)} ops, "
        f"{sum(f['bytes'] for f in files)} bytes; {len(dropped)} of {len(entries)} tests dropped",
        file=out,
    )


def verify(paths, out=None):
    """Replay traces and print usage totals; the number of mismatching results."""
    totals = dict.fromkeys(STATS, 0)
    for path in tqdm(paths, desc="verify", unit="trace", file=sys.stderr):
        for k, v in replay(path).items():
            totals[k] += v
    for k, v in totals.items():
        print(f"{k}: {v}", file=out)
    return totals["mismatch"]


def parse_args(argv=None):
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nybulah", type=pathlib.Path, help="nybulah source tree to test")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "tests" / "fixtures" / "timedbus")
    ap.add_argument("--work", type=pathlib.Path, default=WORK, help="manifest, log and caches")
    ap.add_argument("--python", default=sys.executable, help="interpreter with nybulah's deps")
    ap.add_argument("--drivecode", help="built drive code directory (NYBULAH_DRIVECODE)")
    ap.add_argument("--max-ops", type=int, default=MAX_OPS, help="ops kept per test")
    ap.add_argument(
        "--max-ops-for",
        action="append",
        default=[],
        metavar="GLOB=N",
        help="ops kept by tests whose node id matches GLOB (first match)",
    )
    ap.add_argument(
        "--query-every",
        type=int,
        default=1,
        help="keep a level or settles op repeating the previous result once per this many",
    )
    ap.add_argument("-n", "--jobs", default="auto", help="pytest-xdist workers, 0 for none")
    ap.add_argument("-k", help="pytest -k expression")
    ap.add_argument("-m", help="pytest -m expression")
    ap.add_argument("--clean", action="store_true", help="remove existing traces first")
    ap.add_argument("--verify", action="store_true", help="replay the traces afterwards")
    ap.add_argument("--verify-only", action="store_true", help="only replay the traces in --out")
    ap.add_argument("tests", nargs="*", help="nybulah test paths (default: the timing tests)")
    args = ap.parse_args(argv)
    if not args.verify_only and args.nybulah is None:
        ap.error("--nybulah is required")
    if args.nybulah is not None and not args.nybulah.is_dir():
        ap.error(f"--nybulah: no such directory: {args.nybulah}")
    return args


def capture(args):
    """Run the tests with the plugin, report and remove duplicate traces; pytest's status."""
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for path in out.glob("*.jsonl.gz"):
            path.unlink()
    work = args.work.resolve()
    manifest = work / "manifest"
    manifest.mkdir(parents=True, exist_ok=True)
    for path in manifest.glob("manifest-*.jsonl"):
        path.unlink()
    log = work / "pytest.log"
    with open(log, "w", encoding="utf-8") as f:
        done = subprocess.run(
            capture_argv(args, manifest),
            cwd=args.nybulah.resolve(),
            env=nybulah_env(args.nybulah.resolve(), work, args.drivecode),
            stdout=f,
            check=False,
        )
    print(f"pytest log: {log}")
    print_report(load_manifest(manifest))
    for name, kept in dedupe(out).items():
        print(f"duplicate of {kept}: removed {name}")
    return done.returncode


def main(argv=None):
    """Capture, report and optionally verify; non-zero on test failures or mismatches."""
    args = parse_args(argv)
    status = 0 if args.verify_only else capture(args)
    if args.verify or args.verify_only:
        status += verify(sorted(pathlib.Path(args.out).glob("*.jsonl.gz")))
    return int(status > 0)


if __name__ == "__main__":
    sys.exit(main())
