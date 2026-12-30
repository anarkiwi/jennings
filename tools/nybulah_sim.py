"""Run nybulah's drive-simulator tests with jennings' MPU in place of py65's, beside py65.

Each engine runs pytest in the nybulah checkout with NYBULAH_SIM=py65, writing JUnit XML under
out/nybulah-sim; the jennings run loads this module as a plugin (-p nybulah_sim) that replaces
nybulah.sim.MPU with DriveMPU. See docs/nybulah.md.
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter

from deity_informant_6502.isa import MODE_LEN, OPCODES
from py65.devices import mpu6502 as py65_mpu
from tqdm import tqdm

import jennings
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "nybulah-sim"
ENGINES = ("py65", "jennings")
COMPAT_ENV = "NYBULAH_SIM_COMPAT"
#: DriveMPU's py65 bridges: P writes from inside an access applied to the bits they change after
#: the instruction; registers mirrored in ``vars(mpu)`` and taken back from it; DEC abs counted
#: as py65 counts it, 3 cycles.
COMPAT = ("defer-p", "vars", "dec-abs-3")
DEC_ABS = 0xCE
#: py65 register attribute: core register.
REGISTERS = {"a": "a", "x": "x", "y": "y", "sp": "sp", "p": "p", "pc": "pc"}
REGISTERS["processorCycles"] = "cycles"
#: Bytes an instruction fetches, opcode included.
LENGTHS = tuple(MODE_LEN[OPCODES[op][1]] for op in range(256))
#: Test sources naming the drive simulator, its hosts or the rigs built on them.
SIM_SOURCE = re.compile(
    r"nybulah\.sim|from nybulah import [^\n]*\b(sim|simhost|simx|simsrq|simdisk|simfast)\b"
    r"|Drive15\d1|\bxsim\b|make_rig|\brig\(|SimMonitor|SimCBM"
)
FAILED, PASSED, SKIPPED = "failed", "passed", "skipped"


class _Vars(dict):
    """An instance ``__dict__`` noting assignments through ``vars(obj)`` (``update``, items)."""

    __slots__ = ("assigned",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.assigned = False

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self.assigned = True

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.assigned = True


def _register(name, core_name, mask):
    """A register property that keeps ``vars(mpu)`` in step under the ``vars`` option."""

    def get(self):
        self.take_vars()
        return getattr(self._core, core_name)

    def put(self, v):
        self.take_vars()
        setattr(self._core, core_name, v & mask)
        self.show_vars()

    return property(get, put, doc=f"{name}, as on :class:`MPU`")


class DriveMPU(MPU):
    """jennings' MPU over a nybulah drive's ``_Memory`` (any memory with a ``drive``).

    Every address's reads and writes go to ``drive.read``/``drive.write``; :meth:`step` first
    copies the instruction at PC from ``drive.read`` into the core's RAM, which fetches read.
    :data:`COMPAT` options (``compat``) bridge py65 surface jennings lacks; see docs/nybulah.md.
    """

    __slots__ = ("_core", "_memory", "_pending_p", "_shown")
    compat = frozenset()

    def __init__(self, memory=None, pc=0x0000):
        self.__dict__ = _Vars(self.__dict__)
        self.drive = getattr(memory, "drive", None)
        self._pending_p, self._shown = None, {}
        if self.drive is not None:
            memory = NativeMemory()
            memory.subscribe_to_read(range(0x10000), self._read)
            memory.subscribe_to_write(range(0x10000), self._write)
        super().__init__(memory, pc)
        self.show_vars()

    def _read(self, addr):
        return self.drive.read(addr)

    def _write(self, addr, value):
        self.drive.write(addr, value)

    def fetch(self):
        """Copy the instruction at PC from the drive into the core's RAM; its bytes."""
        pc, read = self._core.pc, self.drive.read
        op = read(pc)
        data = bytes([op] + [read((pc + i) & 0xFFFF) for i in range(1, LENGTHS[op])])
        if pc + len(data) <= 0x10000:
            self._memory.write(pc, data)
        else:
            for i, b in enumerate(data):
                self._memory.write((pc + i) & 0xFFFF, bytes((b,)))
        return data

    def step(self):
        self.take_vars()
        op = self.fetch()[0] if self.drive is not None else None
        self._pending_p = None
        try:
            super().step()
        finally:
            if op == DEC_ABS and "dec-abs-3" in self.compat:
                self._core.cycles -= 3
            if self._pending_p is not None:
                mask, value = self._pending_p
                self._pending_p = None
                self._core.p = self._core.p & ~mask | value
            self.show_vars()
        return self

    def take_vars(self):
        """With ``vars``: registers assigned through ``vars(mpu)`` since shown, into the core."""
        mine = self.__dict__
        if mine.assigned and "vars" in self.compat:
            mine.assigned = False
            for name, core_name in REGISTERS.items():
                if name in mine and mine[name] != self._shown.get(name):
                    setattr(self._core, core_name, mine[name])
                    self._shown[name] = mine[name]

    def show_vars(self):
        """With ``vars``: the core's registers into ``vars(mpu)``, as py65 holds them."""
        if "vars" in self.compat:
            self._shown = {n: getattr(self._core, c) for n, c in REGISTERS.items()}
            dict.update(self.__dict__, self._shown)

    a = _register("a", "a", 0xFF)
    x = _register("x", "x", 0xFF)
    y = _register("y", "y", 0xFF)
    sp = _register("sp", "sp", 0xFF)
    pc = _register("pc", "pc", 0xFFFF)
    processorCycles = _register("processorCycles", "cycles", (1 << 64) - 1)

    @property
    def p(self):
        self.take_vars()
        return self._core.p

    @p.setter
    def p(self, v):
        self.take_vars()
        try:
            self._core.p = v & 0xFF
        except RuntimeError:
            if "defer-p" not in self.compat:
                raise
            changed = (self._core.p ^ v) & 0xFF
            mask, value = self._pending_p or (0, 0)
            self._pending_p = (mask | changed, value & ~changed | v & changed)
            return
        self.show_vars()

    stPush = py65_mpu.MPU.stPush
    stPop = py65_mpu.MPU.stPop
    stPushWord = py65_mpu.MPU.stPushWord
    stPopWord = py65_mpu.MPU.stPopWord


def install(module=None, compat=None):
    """Make ``module`` (default ``nybulah.sim``) build :class:`DriveMPU`s with ``compat``
    options (default from $NYBULAH_SIM_COMPAT, comma-separated); the module."""
    if module is None:
        import nybulah.sim as module  # pylint: disable=import-outside-toplevel,import-error
    if compat is None:
        compat = filter(None, os.environ.get(COMPAT_ENV, "").split(","))
    DriveMPU.compat = frozenset(compat)
    unknown = DriveMPU.compat - set(COMPAT)
    if unknown:
        raise ValueError(f"unknown compat options: {sorted(unknown)}")
    module.MPU = DriveMPU
    return module


def pytest_configure(config):  # pragma: no cover - runs inside nybulah's pytest
    """pytest plugin entry: swap the MPU before nybulah's tests build drives."""
    install()


def pytest_report_header(config):  # pragma: no cover - runs inside nybulah's pytest
    return f"nybulah.sim.MPU: {DriveMPU.__module__}.DriveMPU (compat={sorted(DriveMPU.compat)})"


def sim_tests(nybulah):
    """Test files under nybulah/tests whose source uses the drive simulator, relative paths."""
    root = pathlib.Path(nybulah)
    return [
        str(f.relative_to(root))
        for f in sorted((root / "tests").glob("test_*.py"))
        if SIM_SOURCE.search(f.read_text())
    ]


def outcome(case):
    """passed, failed or skipped for a JUnit ``testcase`` element."""
    tags = {child.tag for child in case}
    if tags & {"failure", "error"}:
        return FAILED
    return SKIPPED if "skipped" in tags else PASSED


def case_id(case):
    """``tests/test_x.py::name`` of a JUnit ``testcase`` (``classname`` dotted, maybe a class)."""
    parts = case.get("classname", "").split(".")
    cls = []
    while parts and parts[-1][:1].isupper():
        cls.insert(0, parts.pop())
    return "::".join(["/".join(parts) + ".py"] + cls + [case.get("name", "")])


def message(case):
    """First line of a failing case's message, else ''."""
    for child in case:
        if child.tag in ("failure", "error"):
            text = (child.get("message") or child.text or "").strip()
            return text.splitlines()[0] if text else child.tag
    return ""


def parse_junit(path):
    """{test id: (outcome, message)} from a JUnit XML file; a failure outranks a pass."""
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        tid, got = case_id(case), (outcome(case), message(case))
        if tid not in out or got[0] == FAILED:
            out[tid] = got
    return out


def summarize(results):
    """(Markdown table lines, :func:`differing`) of {engine: {test id: (outcome, message)}}."""
    engines = [e for e in ENGINES if e in results]
    files = sorted({tid.split("::")[0] for r in results.values() for tid in r})
    head = "| file | " + " | ".join(f"{e} pass/fail/skip" for e in engines) + " |"
    lines = [head, "|---" * (len(engines) + 1) + "|"]
    for f in tqdm(files, desc="summarize", unit="file", disable=None):
        cells = []
        for e in engines:
            n = Counter(o for tid, (o, _) in results[e].items() if tid.split("::")[0] == f)
            cells.append(f"{n[PASSED]}/{n[FAILED]}/{n[SKIPPED]}")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return lines, differing(results)


def differing(results):
    """{engine: [(test id, message)]} failing on that engine only (both engines present)."""
    if len(results) < 2:
        return {}
    out = {}
    for e in ENGINES:
        other = results[next(o for o in ENGINES if o != e)]
        out[e] = sorted(
            (tid, msg)
            for tid, (o, msg) in results[e].items()
            if o == FAILED and other.get(tid, (FAILED,))[0] != FAILED
        )
    return out


def engine_argv(engine, tests, junit, options):
    """argv for one engine's pytest run; ``options`` has ``n``, ``timeout`` and ``slow``."""
    argv = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rN"]
    argv += [f"--junitxml={junit}", "-o", "junit_family=xunit1"]
    if options.n:
        argv += ["-n", str(options.n)]
    if options.timeout:
        argv += [f"--timeout={options.timeout}"]
    if not options.slow:
        argv += ["-m", "not slow"]
    if engine == "jennings":
        argv += ["-p", "nybulah_sim"]
    return argv + list(tests)


def engine_env(nybulah, compat=(), drivecode=None):
    """Environment for a pytest run in the nybulah tree that writes nothing there; built drive
    code from ``drivecode`` when that directory exists."""
    env = dict(os.environ)
    path = [str(nybulah), env.get("PYTHONPATH", ""), str(pathlib.Path(__file__).parent)]
    path.append(str(pathlib.Path(jennings.__file__).resolve().parent.parent))
    env["PYTHONPATH"] = os.pathsep.join(p for p in path if p)
    env.update(NYBULAH_SIM="py65", PYTHONDONTWRITEBYTECODE="1")
    env["NUMBA_CACHE_DIR"] = str(OUT / "numba")
    env[COMPAT_ENV] = ",".join(compat)
    if drivecode is not None and pathlib.Path(drivecode).is_dir():
        env["NYBULAH_DRIVECODE"] = str(drivecode)
    return env


def run_engine(engine, args, tests):
    """Run one engine's tests (unless ``args.no_run``); its JUnit path."""
    junit = args.out / f"{engine}.xml"
    if not args.no_run:
        args.out.mkdir(parents=True, exist_ok=True)
        argv = engine_argv(engine, tests, junit, args)
        print(f"## {engine}: {' '.join(argv[1:])}", flush=True)
        env = engine_env(args.nybulah, args.compat, args.drivecode)
        subprocess.run(argv, cwd=args.nybulah, env=env, check=False)
    return junit


def report(results, show_messages):
    """Lines of the Markdown summary."""
    out, diff = summarize(results)
    for e, cases in diff.items():
        out += ["", f"### failing on {e} only ({len(cases)})", ""]
        out += [f"- `{tid}`" + (f": {msg}" if show_messages and msg else "") for tid, msg in cases]
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "--nybulah",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("NYBULAH", ROOT.parent / "nybulah")),
        help="nybulah checkout (default $NYBULAH or a sibling of this repo)",
    )
    ap.add_argument(
        "--drivecode",
        type=pathlib.Path,
        default=OUT / "drivecode",
        help="built drive code for NYBULAH_DRIVECODE (default out/nybulah-sim/drivecode)",
    )
    ap.add_argument(
        "--out", type=pathlib.Path, help="JUnit XML directory (default out/nybulah-sim)"
    )
    ap.add_argument("--tests", nargs="+", help="pytest paths or node ids, from the checkout")
    ap.add_argument("--engine", choices=("jennings", "py65", "both"), default="both")
    ap.add_argument("-n", default="auto", help="pytest-xdist workers (0: none)")
    ap.add_argument("--timeout", type=int, default=300, help="seconds a test may run (0: none)")
    ap.add_argument("--slow", action="store_true", help="include tests marked slow")
    ap.add_argument("--compat", nargs="+", choices=COMPAT, default=[], help="py65 bridges")
    ap.add_argument("--messages", action="store_true", help="show differing failures' messages")
    ap.add_argument("--no-run", action="store_true", help="summarize the last runs' XML only")
    args = ap.parse_args(argv)
    args.nybulah = args.nybulah.resolve()
    args.out = (args.out or OUT).resolve()
    args.n = None if args.n in ("0", "") else args.n
    return args


def main(argv=None):
    args = parse_args(argv)
    tests = args.tests or sim_tests(args.nybulah)
    engines = ENGINES if args.engine == "both" else (args.engine,)
    results = {e: parse_junit(run_engine(e, args, tests)) for e in engines}
    print("\n".join(report(results, args.messages)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
