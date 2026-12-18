"""tools/timedbus_trace.py: tick conversion, snapping, the pytest plugin over a stand-in
``nybulah.simx``, duplicate removal, the reference model, and the command line."""

import gzip
import importlib.util
import json
import math
import shutil
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import timedbus_trace as tt  # pylint: disable=wrong-import-position,wrong-import-order

pytest_plugins = ["pytester"]

FIXTURES = Path(__file__).parent / "fixtures" / "timedbus"

#: Stand-in for nybulah.simx: the TimedBus surface the plugin wraps, with toy level and settles.
FAKE_SIMX = textwrap.dedent('''
    """Stand-in for nybulah.simx."""

    import math

    import numpy as np

    ATN = 0x04


    class TimedBus:
        """Records calls; level is the host's lines and every device's; settles a step on."""

        def __init__(self, rise=0.5):
            self.rise, self.devices, self._host, self.edges = rise, [], 0, []
            self.host_lines = 0

        @property
        def host_lines(self):
            """Host lines."""
            return self._host

        @host_lines.setter
        def host_lines(self, value):
            self.drive_host(value, 0.0)

        def drive_host(self, value, t):
            """Host lines at t."""
            self._host = value
            self.record("host", value, t)

        def record(self, src, value, t):
            """Note an assertion."""
            self.edges.append((src, value, t))

        def schedule(self, src, changes, t):
            """Record each change."""
            del t
            for at, value in changes:
                self.record(src, value, at)

        def level(self, t):
            """Host and device lines."""
            del t
            v = self._host
            for d in self.devices:
                v |= d.drive_lines()
            return v

        def settles(self, t):
            """Half a microsecond on, never from 2 us."""
            return math.inf if t >= 2.0 else t + 0.5


    class TimedDrive1541:
        """A timed drive asserting CLOCK."""

        def __init__(self, bus, read_jitter=0.0):
            self.bus, self.read_jitter = bus, read_jitter
            self.rng = np.random.default_rng(0)
            bus.devices.append(self)

        def drive_lines(self):
            """CLOCK."""
            return 0x02


    class Peer:
        """An untimed drive acknowledging ATN with DATA."""

        def __init__(self, bus):
            self.bus = bus
            bus.devices.append(self)

        def drive_lines(self):
            """DATA under ATN."""
            return 0x01 if self.bus.host_lines & ATN else 0


    class SimX:
        """Adapter with a poll phase generator."""

        def __init__(self, drive):
            self.drive = drive
            self.rng = np.random.default_rng(0)
    ''')

#: Tests run under the plugin in-process.
PLUGIN_TESTS = textwrap.dedent("""
    import math

    import numpy as np
    from nybulah import simx

    import timedbus_trace

    FOREIGN = simx.TimedBus()


    def test_ops():
        bus = simx.TimedBus(0.5)
        drive = simx.TimedDrive1541(bus)
        simx.Peer(bus)
        bus.drive_host(4, 1.0)
        bus.record(drive, 2, 1.5)
        bus.schedule((drive, "cia"), [(2.0, 16), (2.5, 0)], -math.inf)
        bus.schedule((drive, "cia"), [], 3.0)
        assert bus.level(2.0) == 7
        bus.settles(1.0)
        bus.settles(3.0)


    def test_off_grid():
        simx.TimedBus().record("host", 1, 0.01)


    def test_foreign():
        FOREIGN.level(0.0)


    def test_thin_and_cap():
        bus = simx.TimedBus()
        for _ in range(5):
            bus.level(0.0)
        bus.settles(0.0)
        for i, value in enumerate((1, 0, 1)):
            bus.record("host", value, i + 1.0)
        simx.TimedBus()


    def test_two_buses():
        simx.TimedBus()
        simx.TimedBus(1.0).settles(0.0)


    def test_generators():
        bus = simx.TimedBus()
        drive = simx.TimedDrive1541(bus, read_jitter=0.25)
        adapter = simx.SimX(drive)
        assert isinstance(adapter.rng, timedbus_trace.GridRng)
        phases = adapter.rng.uniform(0, 6 / 16, 100) * 16
        assert np.array_equal(phases, np.round(phases)) and phases.max() <= 6
        jitter = drive.rng.uniform(-1, 1, 100) * drive.read_jitter * 16
        assert np.array_equal(jitter, np.round(jitter)) and abs(jitter).max() <= 4
        plain = simx.TimedDrive1541(bus).rng.uniform(-1, 1)
        assert plain == np.random.default_rng(0).uniform(-1, 1)
    """)

#: Tests run by the command line in a nybulah stand-in tree: records only, so the model agrees.
CLI_TESTS = textwrap.dedent("""
    from nybulah import simx


    def test_a():
        simx.TimedBus().drive_host(1, 1.0)


    def test_b():
        simx.TimedBus().drive_host(1, 1.0)


    def test_c():
        bus = simx.TimedBus()
        bus.schedule(("x", "cia"), [(1.0, 2), (2.0, 0)], 0.5)
    """)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_trace(path, lines):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    return path


@pytest.fixture(name="fake_tree")
def fake_tree_fixture(tmp_path):
    """A nybulah stand-in tree: nybulah/simx.py and tests/test_fake.py."""
    tree = tmp_path / "nybulah-tree"
    (tree / "nybulah").mkdir(parents=True)
    (tree / "nybulah" / "__init__.py").write_text("")
    (tree / "nybulah" / "simx.py").write_text(FAKE_SIMX)
    (tree / "tests").mkdir()
    (tree / "tests" / "test_fake.py").write_text(CLI_TESTS)
    return tree


@pytest.fixture(name="simx")
def simx_fixture(fake_tree, monkeypatch):
    """The stand-in loaded as nybulah.simx."""
    spec = importlib.util.spec_from_file_location("nybulah.simx", fake_tree / "nybulah/simx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package = types.ModuleType("nybulah")
    package.simx = module
    monkeypatch.setitem(sys.modules, "nybulah", package)
    monkeypatch.setitem(sys.modules, "nybulah.simx", module)
    return module


def test_ticks():
    assert tt.ticks(1.5) == 24
    assert tt.ticks(np.float64(0.0625)) == 1
    assert tt.ticks(1.0 + 1e-12) == 16
    assert tt.ticks(-math.inf) is None and tt.ticks(math.inf) is None
    with pytest.raises(tt.OffGrid):
        tt.ticks(0.01)
    with pytest.raises(tt.OffGrid):
        tt.ticks(1 / 32)


def test_cap_rules():
    assert tt.cap_rule("*a=b*=5") == ("*a=b*", 5)
    rules = [tt.cap_rule("*x[[]1]=7"), tt.cap_rule("*x*=9")]
    assert tt.cap_for("t.py::x[1]", 3, rules) == 7
    assert tt.cap_for("t.py::x[2]", 3, rules) == 9
    assert tt.cap_for("t.py::y", 3, rules) == 3


def test_file_stem():
    assert tt.file_stem("tests/test_a.py::test_b[x-1.0/2]") == "test_a__test_b_x-1.0_2"
    long_a, long_b = ("tests/t.py::" + "y" * 200 + c for c in "ab")
    assert len(tt.file_stem(long_a)) == tt.MAX_NAME + 9
    assert tt.file_stem(long_a) != tt.file_stem(long_b)


def test_source_name():
    class Drive:  # pylint: disable=too-few-public-methods
        """A source object."""

    assert tt.source_name("host") == "host"
    assert tt.source_name(Drive()) == "Drive"
    assert tt.source_name((Drive(), "cia")) == "Drive.cia"


def test_grid_rng_snaps_inside_the_range():
    raw = np.random.default_rng(1).uniform(-1, 1, 1000)
    got = tt.GridRng(np.random.default_rng(1), lambda: 0.25).uniform(-1, 1, 1000)
    assert np.array_equal(got, np.round(raw / 0.25) * 0.25)
    edge = tt.GridRng(np.random.default_rng(2), lambda: 0.2)
    assert set(edge.uniform(0.05, 0.3, 1000).round(12)) == {0.2}
    one = tt.GridRng(np.random.default_rng(3), lambda: 1 / 16).uniform(0, 1)
    assert isinstance(one, float) and one * 16 == round(one * 16)


def test_grid_rng_passes_through():
    plain = tt.GridRng(np.random.default_rng(4), lambda: None)
    assert plain.uniform(0, 1) == np.random.default_rng(4).uniform(0, 1)
    wrapped = tt.GridRng(np.random.default_rng(5), lambda: 0.5)
    assert wrapped.integers(0, 1000) == np.random.default_rng(5).integers(0, 1000)


def test_plugin_records_ops(pytester, simx, tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    originals = {k: v for k, v in vars(simx.TimedBus).items() if callable(v)}
    pytester.makepyfile(test_inner=PLUGIN_TESTS)
    out = tmp_path / "traces"
    result = pytester.runpytest(
        "-p",
        "timedbus_trace",
        "--timedbus-out",
        str(out),
        "--timedbus-query-every",
        "3",
        "--timedbus-max-ops-for",
        "*test_thin_and_cap=6",
    )
    result.assert_outcomes(passed=6)
    assert {k: v for k, v in vars(simx.TimedBus).items() if callable(v)} == originals

    manifest = {e["test"].split("::")[1]: e for e in tt.load_manifest(out)}
    assert all(e["outcome"] == "passed" for e in manifest.values())
    assert manifest["test_off_grid"]["dropped"] == [
        "record time off the tick grid (1x, first 0.01 us)"
    ]
    assert manifest["test_foreign"]["dropped"] == ["bus 0 created outside the test"]
    names = sorted(p.name for p in out.glob("*.jsonl.gz"))
    assert names == [
        "test_inner__test_generators.jsonl.gz",
        "test_inner__test_ops.jsonl.gz",
        "test_inner__test_thin_and_cap.jsonl.gz",
        "test_inner__test_two_buses.bus1.jsonl.gz",
        "test_inner__test_two_buses.jsonl.gz",
    ]

    assert rows(out / "test_inner__test_ops.jsonl.gz") == [
        {"test": "test_inner.py::test_ops", "rise": 8, "lines": [1, 2, 16]},
        {"op": "source", "src": 0, "name": "host"},
        {"op": "record", "src": 0, "value": 0, "t": 0},
        {"op": "record", "src": 0, "value": 4, "t": 16},
        {"op": "source", "src": 1, "name": "TimedDrive1541"},
        {"op": "record", "src": 1, "value": 2, "t": 24},
        {"op": "source", "src": 2, "name": "TimedDrive1541.cia"},
        {"op": "schedule", "src": 2, "changes": [[32, 16], [40, 0]], "t": None},
        {"op": "schedule", "src": 2, "changes": [], "t": 48},
        {"op": "level", "t": 32, "result": 7, "host": 4, "peers": 1},
        {"op": "settles", "t": 16, "result": 24},
        {"op": "settles", "t": 48, "result": None},
    ]

    assert rows(out / "test_inner__test_thin_and_cap.jsonl.gz")[1:] == [
        {"op": "source", "src": 0, "name": "host"},
        {"op": "record", "src": 0, "value": 0, "t": 0},
        {"op": "level", "t": 0, "result": 0, "host": 0, "peers": 0},
        {"op": "level", "t": 0, "result": 0, "host": 0, "peers": 0},
        {"op": "settles", "t": 0, "result": 8},
        {"op": "record", "src": 0, "value": 1, "t": 16},
        {"op": "record", "src": 0, "value": 0, "t": 32},
        {"op": "truncated"},
    ]
    capped = manifest["test_thin_and_cap"]
    assert (capped["truncated"], capped["calls"], capped["kept"]) == (True, 10, 6)

    second = rows(out / "test_inner__test_two_buses.bus1.jsonl.gz")
    assert second[0]["rise"] == 16 and second[-1]["op"] == "settles"


def test_rise_off_the_grid_or_changed(simx):
    rec = tt.Recorder("t", 10)
    rec.born.add(id(bus := simx.TimedBus(0.01)))
    rec.add(rec.trace(bus), "level", lambda: {"op": "level"}, 0)
    moved = simx.TimedBus(0.5)
    rec.add(rec.trace(moved), "level", lambda: {"op": "level"}, 0)
    moved.rise = 1.0
    assert rec.check() == [
        "bus 0 rise 0.01 off the tick grid",
        "bus 1 created outside the test",
        "bus 1 rise changed",
    ]


def test_dedupe(tmp_path):
    header = {"test": "a", "rise": 8, "lines": [1, 2, 16]}
    ops = [{"op": "record", "src": 0, "value": 1, "t": 0}]
    write_trace(tmp_path / "b.jsonl.gz", [header] + ops)
    write_trace(tmp_path / "a.jsonl.gz", [dict(header, test="other")] + ops)
    write_trace(tmp_path / "c.jsonl.gz", [header] + ops + ops)
    assert tt.dedupe(tmp_path) == {"b.jsonl.gz": "a.jsonl.gz"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl.gz", "c.jsonl.gz"]


#: A hand-made trace: one of each usage feature, one wrong level result.
HAND = [
    {"test": "hand", "rise": 8, "lines": [1, 2, 16]},
    {"op": "source", "src": 0, "name": "host"},
    {"op": "source", "src": 1, "name": "Drive.cia"},
    {"op": "record", "src": 0, "value": 1, "t": 16},
    {"op": "record", "src": 0, "value": 1, "t": 10},
    {"op": "record", "src": 0, "value": 0, "t": 12},
    {"op": "level", "t": 20, "result": 1, "host": 0, "peers": 0},
    {"op": "level", "t": 18, "result": 1, "host": 0, "peers": 0},
    {"op": "schedule", "src": 1, "changes": [[100, 2]], "t": None},
    {"op": "schedule", "src": 1, "changes": [[90, 2]], "t": 50},
    {"op": "level", "t": 60, "result": 2, "host": 0, "peers": 0},
    {"op": "settles", "t": 100, "result": None},
    {"op": "settles", "t": 0, "result": 16},
    {"op": "level", "t": 200, "result": 7, "host": 4, "peers": 1},
    {"op": "truncated"},
]


def test_replay_counts_features_and_mismatches(tmp_path):
    stats = tt.replay(write_trace(tmp_path / "hand.jsonl.gz", HAND))
    assert stats == {
        "ops": 11,
        "mismatch": 1,
        "level_before_last_edge": 1,
        "record_clamped": 1,
        "record_noop": 1,
        "record_time_back": 1,
        "level_time_back": 1,
        "schedule_pops": 1,
        "schedule_minus_inf": 1,
        "settles_never": 1,
        "level_peers": 1,
        "truncated": 1,
    }


def test_model_history_lengths():
    model = tt.Model(8)
    model.names = {0: "host", 1: "Drive.cia"}
    for t in range(100):
        model.record(0, t % 2, t)
        model.record(1, t % 2, t)
    assert len(model.edges[0, 1]) == tt.HISTORY
    assert len(model.edges[1, 1]) == tt.SCHEDULED
    assert model.level(99, 0, 0) == 1 and model.level(99, tt.ATN, 0x10) == tt.ATN | 0x11


def test_committed_fixtures_replay():
    paths = [FIXTURES / "test_proto_x__test_drive_schedule_matches_timing_table_1541-1.0-32768"]
    paths.append(FIXTURES / "test_sdrgap__test_lone_bytes_after_an_idle_arrive_True-6.5-1571")
    for path in paths:
        stats = tt.replay(path.with_name(path.name + ".jsonl.gz"))
        assert stats["mismatch"] == 0 and stats["ops"] > 100


def test_verify_reports_a_wrong_result(tmp_path, capsys):
    good = (
        FIXTURES / "test_proto_xb__test_drive_schedule_matches_timing_table_1541-1.0-32768.jsonl.gz"
    )
    bad = write_trace(tmp_path / "bad.jsonl.gz", HAND)
    assert tt.verify([good]) == 0
    assert tt.verify([good, bad]) == 1
    assert "mismatch: 1\n" in capsys.readouterr().out


def test_parse_args(tmp_path):
    with pytest.raises(SystemExit):
        tt.parse_args([])
    args = tt.parse_args(["--nybulah", str(tmp_path), "-k", "x", "--max-ops-for", "*=3", "t.py"])
    assert (args.nybulah, args.k, args.max_ops_for) == (tmp_path, "x", ["*=3"])
    assert (args.tests, args.max_ops, args.query_every) == (["t.py"], tt.MAX_OPS, 1)
    assert tt.parse_args(["--verify-only"]).nybulah is None


def test_capture_argv(tmp_path):
    args = tt.parse_args(["--nybulah", str(tmp_path), "--out", str(tmp_path), "-m", "not slow"])
    argv = tt.capture_argv(args, tmp_path / "m")
    assert argv[argv.index("-n") + 1] == "auto" and "-k" not in argv
    assert argv[-len(tt.TESTS) - 2 :] == ["-m", "not slow"] + list(tt.TESTS)
    args = tt.parse_args(["--nybulah", str(tmp_path), "-n", "0", "-k", "x", "t.py"])
    argv = tt.capture_argv(args, tmp_path / "m")
    assert "-n" not in argv and argv[-3:] == ["-k", "x", "t.py"]


def test_nybulah_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NYBULAH_DRIVECODE", raising=False)
    env = tt.nybulah_env(tmp_path / "n", tmp_path / "w", tmp_path / "d")
    assert env["PYTHONPATH"].split(":")[:2] == [str(Path(tt.__file__).parent), str(tmp_path / "n")]
    assert env["NUMBA_CACHE_DIR"] == str(tmp_path / "w" / "numba")
    assert env["NYBULAH_DRIVECODE"] == str(tmp_path / "d")
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["OMP_NUM_THREADS"] == "2"
    assert "NYBULAH_DRIVECODE" not in tt.nybulah_env(tmp_path, tmp_path)


def test_main_verify_only(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    for name in ("test_proto_x__test_monitor_byte_commands_1541-1.0-32768.jsonl.gz",):
        shutil.copy(FIXTURES / name, good / name)
    assert tt.main(["--verify-only", "--out", str(good)]) == 0
    write_trace(good / "bad.jsonl.gz", HAND)
    assert tt.main(["--verify-only", "--out", str(good)]) == 1


def test_main_captures_from_a_tree(fake_tree, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    write_trace(out / "stale.jsonl.gz", HAND)
    argv = ["--nybulah", str(fake_tree), "--out", str(out), "--work", str(tmp_path / "work")]
    argv += ["-n", "0", "--clean", "--verify", "tests/test_fake.py"]
    assert tt.main(argv) == 0
    printed = capsys.readouterr().out
    assert "3 traces, 6 ops" in printed and "0 of 3 tests dropped" in printed
    assert "duplicate of test_fake__test_a.jsonl.gz: removed test_fake__test_b.jsonl.gz" in printed
    assert sorted(p.name for p in out.iterdir()) == [
        "test_fake__test_a.jsonl.gz",
        "test_fake__test_c.jsonl.gz",
    ]
    assert rows(out / "test_fake__test_c.jsonl.gz")[-1] == {
        "op": "schedule",
        "src": 1,
        "changes": [[16, 2], [32, 0]],
        "t": 8,
    }


def test_main_fails_without_a_nybulah_tree(tmp_path, capsys):
    with pytest.raises(SystemExit):
        tt.main(["--nybulah", str(tmp_path / "missing"), "--out", str(tmp_path / "o")])
    assert "no such directory" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
