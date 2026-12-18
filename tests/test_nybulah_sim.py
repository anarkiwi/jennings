"""tools/nybulah_sim.py: DriveMPU over a drive's decoded memory against py65, and the report."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from jennings.memory import NativeMemory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import nybulah_sim  # pylint: disable=wrong-import-position,wrong-import-order

py65mpu = pytest.importorskip("py65.devices.mpu6502")

RAM, ROM, IO = range(3)
TRAP = 0xFFF0
PROGRAM = bytes.fromhex(
    "a955"  # F000 LDA #$55
    "8510"  # F002 STA $10
    "ad1008"  # F004 LDA $0810 (mirror of $0010)
    "8d0020"  # F007 STA $2000
    "ad0120"  # F00A LDA $2001
    "8d00f1"  # F00D STA $F100 (ROM)
    "ad00f1"  # F010 LDA $F100
    "48"  # F013 PHA
    "a9e8"  # F014 LDA #$E8 (INX)
    "8d000c"  # F016 STA $0C00 (mirror of $0400)
    "a960"  # F019 LDA #$60 (RTS)
    "8d010c"  # F01B STA $0C01
    "200004"  # F01E JSR $0400
    "68"  # F021 PLA
    "200005"  # F022 JSR $0500
    "200005"  # F025 JSR $0500
    "08"  # F028 PHP
    "28"  # F029 PLP
    "60"  # F02A RTS
)
SECOND_CALL = 0xF025


class FakeDrive:
    """2K RAM mirrored at $0800, I/O at $2000-$EFFF answering a read count, 4K ROM at $F000."""

    def __init__(self):
        a = np.arange(0x10000)
        kind, phys = np.full(0x10000, IO), np.zeros(0x10000, np.int64)
        ram, rom = a < 0x1000, a >= 0xF000
        kind[ram], phys[ram] = RAM, a[ram] & 0x7FF
        kind[rom], phys[rom] = ROM, 0x800 + (a[rom] & 0xFFF)
        self._kind, self._phys = kind.tolist(), phys.tolist()
        self.store = bytearray(0x1800)
        self.store[0x800 : 0x800 + len(PROGRAM)] = PROGRAM
        self.store[0x500:0x502] = b"\xc8\x60"
        self.log, self.reads, self.mpu = [], 0, None

    def read(self, addr):
        if self._kind[addr] != IO:
            return self.store[self._phys[addr]]
        self.reads += 1
        value = (addr ^ self.reads) & 0xFF
        self.log.append(("r", addr, value))
        return value

    def write(self, addr, value):
        self.log.append(("w", addr, value))
        if self._kind[addr] == RAM:
            self.store[self._phys[addr]] = value & 0xFF


class DriveMemory(list):
    """nybulah.sim._Memory: every subscript goes through the drive."""

    def __init__(self, drive):
        super().__init__([0] * 0x10000)
        self.drive = drive

    def __getitem__(self, addr):
        if isinstance(addr, slice):
            return [self[a] for a in range(*addr.indices(0x10000))]
        return self.drive.read(addr)

    def __setitem__(self, addr, value):
        self.drive.write(addr, value)


def run(cls, edit=None):
    """PROGRAM called as nybulah's Drive1541.call does, to its return; the drive and MPU."""
    drive = FakeDrive()
    mpu = drive.mpu = cls(memory=DriveMemory(drive))
    mpu.sp = 0xFF
    mpu.stPushWord(TRAP - 1)
    mpu.pc = 0xF000
    for _ in range(100):
        if mpu.pc == TRAP:
            break
        if edit is not None and mpu.pc == SECOND_CALL:
            edit(drive)
        mpu.step()
    return drive, mpu


def regs(mpu):
    return mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p, mpu.pc, mpu.processorCycles


def dey(drive):
    drive.store[0x500] = 0x88


def test_drive_program_matches_py65():
    ref, ref_mpu = run(py65mpu.MPU, dey)
    got, mpu = run(nybulah_sim.DriveMPU, dey)
    assert regs(mpu) == regs(ref_mpu)
    assert got.log == ref.log and got.store == ref.store
    assert (mpu.pc, mpu.x, mpu.y, mpu.sp) == (TRAP, 1, 0, 0xFF)
    assert got.store[0x10] == 0x55 and got.store[0x400:0x402] == b"\xe8\x60"
    assert got.store[0x900] == 0 and ("w", 0x2000, 0x55) in got.log
    assert ("w", 0x01FF, (TRAP - 1) >> 8) in got.log


LEGAL = [op for op, f in enumerate(py65mpu.MPU.instruct) if f.__name__ != "inst_not_implemented"]
#: py65 counts DEC abs as 3 cycles.
PY65_CYCLES = {0xCE: 3}


def one_opcode(cls, op):
    """op with operand $2010 (zero page $10, pointing at $2000) from $0300: the drive's I/O log,
    registers and cycles."""
    drive = FakeDrive()
    drive.store[0x300:0x303] = bytes((op, 0x10, 0x20))
    drive.store[0x10:0x12] = b"\x00\x20"
    mpu = drive.mpu = cls(memory=DriveMemory(drive))
    mpu.pc, mpu.sp, mpu.p = 0x300, 0xF0, 0x30
    mpu.step()
    return drive.log, regs(mpu)[:-1], mpu.processorCycles


@pytest.mark.parametrize("op", LEGAL)
def test_every_legal_opcode_accesses_the_drive_as_py65(op, monkeypatch):
    log, state, cycles = one_opcode(nybulah_sim.DriveMPU, op)
    ref_log, ref_state, ref_cycles = one_opcode(py65mpu.MPU, op)
    assert (log, state) == (ref_log, ref_state)
    assert ref_cycles == PY65_CYCLES.get(op, cycles)
    monkeypatch.setattr(nybulah_sim.DriveMPU, "compat", frozenset({"dec-abs-3"}))
    assert one_opcode(nybulah_sim.DriveMPU, op) == (ref_log, ref_state, ref_cycles)


def test_fetch_sees_store_changes_and_mirrors():
    drive = FakeDrive()
    mpu = nybulah_sim.DriveMPU(memory=DriveMemory(drive))
    drive.store[0x123:0x126] = b"\xad\x01\x20"
    mpu.pc = 0x0923
    assert mpu.fetch() == b"\xad\x01\x20" and not drive.log
    assert bytes(mpu.memory)[0x923:0x926] == b"\xad\x01\x20"
    drive.store[0x123] = 0xEA
    mpu.step()
    assert mpu.pc == 0x0924 and not drive.log


def test_fetch_wraps_the_address_space():
    drive = FakeDrive()
    drive.store[0x17FF] = 0x4C
    drive.store[0:2] = b"\x34\x12"
    mpu = nybulah_sim.DriveMPU(memory=DriveMemory(drive))
    mpu.pc = 0xFFFF
    assert mpu.fetch() == b"\x4c\x34\x12"
    mpu.step()
    assert mpu.pc == 0x1234


def test_stack_words_round_trip_through_the_drive():
    drive = FakeDrive()
    mpu = nybulah_sim.DriveMPU(memory=DriveMemory(drive))
    mpu.sp = 0x10
    mpu.stPushWord(0xBEEF)
    assert drive.store[0x10F:0x111] == b"\xef\xbe" and mpu.sp == 0x0E
    assert mpu.stPopWord() == 0xBEEF and mpu.sp == 0x10


class SODrive(FakeDrive):
    """An I/O read sets V on the drive's MPU, as nybulah.simdisk's byte-ready does."""

    def read(self, addr):
        if self._kind[addr] == IO:
            self.mpu.p |= 0x40
        return super().read(addr)


def so_step(cls, code):
    drive = SODrive()
    drive.store[0x200 : 0x200 + len(code)] = code
    mpu = drive.mpu = cls(memory=DriveMemory(drive))
    mpu.pc, mpu.p = 0x200, 0x30
    mpu.step()
    return mpu


def test_p_write_inside_an_access_raises_unless_deferred(monkeypatch):
    lda = b"\xad\x80\x20"
    with pytest.raises(RuntimeError):
        so_step(nybulah_sim.DriveMPU, lda)
    monkeypatch.setattr(nybulah_sim.DriveMPU, "compat", frozenset({"defer-p"}))
    mpu, ref = so_step(nybulah_sim.DriveMPU, lda), so_step(py65mpu.MPU, lda)
    assert mpu.p == ref.p == 0xF0 and mpu.a == ref.a == 0x81


def test_plain_memory_runs_as_mpu():
    mpu = nybulah_sim.DriveMPU(memory=bytearray(b"\xa9\x07" + bytes(0xFFFE)))
    mpu.step()
    assert mpu.drive is None and mpu.a == 7 and isinstance(mpu.memory, NativeMemory)


def test_install(monkeypatch):
    module = types.SimpleNamespace(MPU=py65mpu.MPU)
    monkeypatch.setenv(nybulah_sim.COMPAT_ENV, "defer-p,vars")
    monkeypatch.setattr(nybulah_sim.DriveMPU, "compat", frozenset())
    assert nybulah_sim.install(module).MPU is nybulah_sim.DriveMPU
    assert nybulah_sim.DriveMPU.compat == {"defer-p", "vars"}
    nybulah_sim.install(module, compat=())
    assert not nybulah_sim.DriveMPU.compat
    with pytest.raises(ValueError):
        nybulah_sim.install(module, compat=["jam"])


def vars_run(cls):
    """Two instructions from registers assigned through vars(mpu), as simfast's unpack does."""
    drive = FakeDrive()
    drive.store[0x300:0x303] = b"\xa9\x42\xe8"
    mpu = drive.mpu = cls(memory=DriveMemory(drive))
    vars(mpu).update(pc=0x300, x=7, sp=0x80, processorCycles=100)
    mpu.step()
    mpu.step()
    return mpu


def test_vars_registers_follow_py65(monkeypatch):
    """With ``vars``, registers read and assigned through vars(mpu) behave as py65's."""
    monkeypatch.setattr(nybulah_sim.DriveMPU, "compat", frozenset({"vars"}))
    ref, mpu = vars_run(py65mpu.MPU), vars_run(nybulah_sim.DriveMPU)
    assert {n: vars(mpu)[n] for n in nybulah_sim.REGISTERS} == {
        n: vars(ref)[n] for n in nybulah_sim.REGISTERS
    }
    assert (mpu.a, mpu.x, mpu.sp, mpu.pc, mpu.processorCycles) == (0x42, 8, 0x80, 0x303, 104)
    assert not {"_core", "_memory", "_shown", "_pending_p"} & set(vars(mpu))
    mpu.y = 9
    assert vars(mpu)["y"] == 9
    for value in (5, 0x42):
        vars(mpu)["a"] = value
        assert mpu.a == value


def test_vars_show_the_registers_after_a_raising_access(monkeypatch):
    monkeypatch.setattr(nybulah_sim.DriveMPU, "compat", frozenset({"vars"}))
    drive = FakeDrive()
    drive.store[0x300:0x303] = b"\x8d\x00\xf0"
    mpu = drive.mpu = nybulah_sim.DriveMPU(memory=DriveMemory(drive))
    mpu.pc = 0x300
    monkeypatch.setattr(drive, "write", lambda addr, value: 1 // 0)
    with pytest.raises(ZeroDivisionError):
        mpu.step()
    assert vars(mpu)["pc"] == mpu.pc and vars(mpu)["processorCycles"] == mpu.processorCycles


def test_registers_stay_out_of_vars_by_default():
    mpu = nybulah_sim.DriveMPU(memory=DriveMemory(FakeDrive()))
    vars(mpu)["a"] = 5
    assert mpu.a == 0 and "x" not in vars(mpu)


JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_a" name="test_ok" />
<testcase classname="tests.test_a" name="test_bad[1]"><failure message="assert 1 == 2&#10;more">x</failure></testcase>
<testcase classname="tests.test_a" name="test_skip"><skipped message="no vice" /></testcase>
<testcase classname="tests.test_b.TestCase" name="test_err"><error>RuntimeError: boom</error></testcase>
<testcase classname="tests.test_b" name="test_twice" />
<testcase classname="tests.test_b" name="test_twice"><error message="" /></testcase>
%s
</testsuite></testsuites>
"""


def write_junit(path, extra=""):
    path.write_text(JUNIT % extra)
    return path


def test_parse_junit(tmp_path):
    got = nybulah_sim.parse_junit(write_junit(tmp_path / "r.xml"))
    assert got == {
        "tests/test_a.py::test_ok": ("passed", ""),
        "tests/test_a.py::test_bad[1]": ("failed", "assert 1 == 2"),
        "tests/test_a.py::test_skip": ("skipped", ""),
        "tests/test_b.py::TestCase::test_err": ("failed", "RuntimeError: boom"),
        "tests/test_b.py::test_twice": ("failed", "error"),
    }


def test_report_counts_files_and_differences(tmp_path):
    py65 = nybulah_sim.parse_junit(write_junit(tmp_path / "p.xml"))
    extra = '<testcase classname="tests.test_a" name="test_ok"><failure message="jam" /></testcase>'
    jen = nybulah_sim.parse_junit(write_junit(tmp_path / "j.xml", extra))
    jen["tests/test_a.py::test_bad[1]"] = ("passed", "")
    lines = nybulah_sim.report({"py65": py65, "jennings": jen}, show_messages=True)
    assert lines[:5] == [
        "| file | py65 pass/fail/skip | jennings pass/fail/skip |",
        "|---|---|---|",
        "| tests/test_a.py | 1/1/1 | 1/1/1 |",
        "| tests/test_b.py | 0/2/0 | 0/2/0 |",
        "",
    ]
    assert "- `tests/test_a.py::test_bad[1]`: assert 1 == 2" in lines
    assert "- `tests/test_a.py::test_ok`: jam" in lines
    assert lines[lines.index("### failing on jennings only (1)") + 2 :] == [
        "- `tests/test_a.py::test_ok`: jam"
    ]
    assert not nybulah_sim.differing({"py65": py65})


def test_sim_tests_select_drive_users(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_drive.py").write_text("from nybulah.sim import Drive1541\n")
    (tests / "test_host.py").write_text("from nybulah import formats, simhost\n")
    (tests / "test_rig.py").write_text("def test_x(make_rig):\n    pass\n")
    (tests / "test_plain.py").write_text("from nybulah import formats\n")
    (tests / "helper.py").write_text("from nybulah.sim import Drive1541\n")
    assert nybulah_sim.sim_tests(tmp_path) == [
        "tests/test_drive.py",
        "tests/test_host.py",
        "tests/test_rig.py",
    ]


def test_engine_command_and_environment(tmp_path):
    junit = tmp_path / "j.xml"
    options = nybulah_sim.parse_args(["-n", "4", "--timeout", "9"])
    argv = nybulah_sim.engine_argv("jennings", ["tests/test_a.py"], junit, options)
    assert argv[argv.index("-n") + 1] == "4" and "--timeout=9" in argv
    assert argv[argv.index("not slow") - 1] == "-m"
    assert argv[-3:] == ["-p", "nybulah_sim", "tests/test_a.py"]
    options = nybulah_sim.parse_args(["-n", "0", "--timeout", "0", "--slow"])
    argv = nybulah_sim.engine_argv("py65", [], junit, options)
    assert not {"-n", "not slow", "nybulah_sim"} & set(argv)
    assert not any("timeout" in a for a in argv)
    assert "NYBULAH_DRIVECODE" not in nybulah_sim.engine_env(tmp_path, (), tmp_path / "none")
    assert nybulah_sim.engine_env(tmp_path, (), tmp_path)["NYBULAH_DRIVECODE"] == str(tmp_path)
    env = nybulah_sim.engine_env(tmp_path, ["defer-p", "vars"])
    assert env["NYBULAH_SIM"] == "py65" and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert (
        env["PYTHONPATH"].split(":")[0] == str(tmp_path)
        and env[nybulah_sim.COMPAT_ENV] == "defer-p,vars"
    )


FAKE_TEST = """
import nybulah.sim


def test_engine():
    assert nybulah.sim.MPU.__name__ == "DriveMPU"
"""


def test_main_runs_both_engines(tmp_path, monkeypatch, capsys):
    """A checkout whose one test passes only with the MPU swapped fails on py65 only."""
    (tmp_path / "nybulah").mkdir()
    (tmp_path / "nybulah" / "__init__.py").write_text("")
    (tmp_path / "nybulah" / "sim.py").write_text("MPU = None\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_swap.py").write_text(FAKE_TEST)
    monkeypatch.setattr(nybulah_sim, "OUT", tmp_path / "out")
    assert nybulah_sim.parse_args(["--out", "x"]).out == Path("x").resolve()
    assert nybulah_sim.main(["--nybulah", str(tmp_path), "-n", "0", "--timeout", "0"]) == 0
    out = capsys.readouterr().out
    assert "| tests/test_swap.py | 0/1/0 | 1/0/0 |" in out
    assert "### failing on py65 only (1)" in out and "### failing on jennings only (0)" in out
    argv = ["--nybulah", str(tmp_path), "--no-run", "--engine", "py65"]
    assert nybulah_sim.main(argv + ["--out", str(tmp_path / "out")]) == 0
    assert "| tests/test_swap.py | 0/1/0 |" in capsys.readouterr().out
