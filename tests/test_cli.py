import runpy
import sys
from pathlib import Path

import pytest

from jennings import cli
from jennings.acme import Acme
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from jennings.image import Image, read_labels

BIN = Path(__file__).parent / "fixtures" / "sequencer" / "sequencer.bin"
PRG = "%s@1000" % BIN
#: The sequencer loaded with its two entries named.
SEQ = (PRG, "-D", "INIT=1000", "-D", "PLAY=1003")


def _main(capsys, status, *argv):
    assert cli.main([str(a) for a in argv]) == status
    return capsys.readouterr()


def run(capsys, *argv):
    return _main(capsys, 0, *argv).out


def fail(capsys, *argv):
    return _main(capsys, 1, *argv).err


def assemble(org, src):
    return Assembler(MPU()).assemble_program(src, org)[0]


@pytest.fixture
def drive(tmp_path):
    img = bytearray(0x800)
    for org, src in (
        (0x500, "wait: LDA $7C00; AND #$10; BEQ wait; RTS"),
        (
            0x544,
            "JSR $0500; LDA #$08; ORA $7C00; STA $7C00; INC $7C00; JSR $E100;"
            "BIT $7800; BMI out; JMP $E969; out: RTS",
        ),
        (0x600, "JMP $0544"),
    ):
        code = assemble(org, src)
        img[org : org + len(code)] = code
    img[0x5B8:0x5C1] = b"PROTECTED"
    path = tmp_path / "drive.bin"
    path.write_bytes(img)
    return path


@pytest.fixture
def ports(tmp_path):
    """A label file naming the drive dump's buffers and its two ports' registers."""
    path = tmp_path / "ports.lbl"
    names = {"BUF2": 0x500, "BUF3": 0x600, "PORTA_PB": 0x7800, "PORTB_PB": 0x7C00}
    path.write_text("".join("%s = $%04X\n" % kv for kv in names.items()))
    return path


@pytest.fixture
def odd(tmp_path):
    """Illegal opcodes, accumulator mode, a JAM, a non-canonical NOP and an abs-encoded
    zero-page operand loaded at $C000."""
    code = assemble(0xC000, "ASL A; LAX $10; SLO ($20),Y; ANC #$0F; RTS")
    code += bytes([0xBD, 0x10, 0x00, 0x12, 0x1A, 0x0C, 0x34, 0x12, 0xAD, 0x10, 0x00]) + b"HI!\x8d!"
    path = tmp_path / "odd.bin"
    path.write_bytes(code)
    return "%s@c000" % path, code


def roundtrip(capsys, *argv):
    src = run(capsys, "dis", *argv, "--source")
    acme = Acme([("out.a", src)], cpu="6510").run()
    return src, acme


def test_image_loading(tmp_path):
    img = Image().load(PRG)
    assert (img.lo, img.hi) == (0x1000, 0x138A)
    assert img.mem[0x1000:0x1003] == b"\x4c\x06\x10"
    raw = tmp_path / "rom.bin"
    raw.write_bytes(bytes(range(16)))
    img = Image().load(str(raw) + "@$e000").load(str(raw) + "@0xe008")
    assert img.merged() == [(0xE000, 0xE018)] and img.mem[0xE009] == 1
    assert Image().load(str(raw), base=0x800).spans == [(0x800, 0x810)]
    assert Image().load(str(raw)).spans == [(0, 16)]
    weird = tmp_path / "a@b.bin"
    weird.write_bytes(b"\x01")
    assert Image().load(str(weird)).spans == [(0, 1)]
    with pytest.raises(ValueError):
        Image().load(str(raw) + "@fff8")


def test_read_labels_formats():
    acme = Acme([("t", "!cpu 6510\n* = $1000\nstart nop\nzp = $fb\n")]).run().symbol_list()
    text = acme + "al C:c100 .romcall\nal 1c00 via\nport=0x0001\nbank = $01\njunk\n"
    got = read_labels(text)
    assert got == {
        "start": 0x1000,
        "zp": 0xFB,
        "romcall": 0xC100,
        "via": 0x1C00,
        "port": 1,
        "bank": 1,
    }


def test_hex(capsys, tmp_path):
    raw = tmp_path / "s.bin"
    raw.write_bytes(b"\x41\x61\xc1\x01\x20\x7f" + bytes(range(0x30, 0x3A)) + b"\xff")
    out = run(capsys, "hex", str(raw) + "@400").splitlines()
    assert out[0] == "0400  41 61 C1 01 20 7F 30 31 32 33 34 35 36 37 38 39  Aa.. .0123456789"
    assert out[1] == "0410  FF" + " " * 45 + "  ."
    assert run(capsys, "hex", raw, "0+4").split("  ")[-1] == "Aa..\n"
    out = run(capsys, "hex", raw, "2", "0:1", "-n", "3", "-w", "2").splitlines()
    assert out == ["0002  C1 01  ..", "0004  20      ", "", "0000  41     A"]


def test_find(capsys, odd):
    path, _ = odd
    assert run(capsys, "find", path, "13 ?? 0B").splitlines() == ["C003"]
    assert run(capsys, "find", path, "a7", "10").splitlines() == ["C001"]
    assert run(capsys, "find", path, "--text", "HI").splitlines() == ["C013"]
    assert run(capsys, "find", path, "12??").splitlines() == ["C00B", "C00F"]
    assert "bad pattern" in fail(capsys, "find", path, "1")
    assert "PATTERN or --text" in fail(capsys, "find", path)


def test_asm(capsys, tmp_path):
    out = run(capsys, "asm", "loop: LDA #$01; STA $0300; BNE loop", "--org", "c000")
    assert out.splitlines() == ["C000  A9 01 8D 00 03 D0 F9", "loop = $C000"]
    at, raw = tmp_path / "o.out", tmp_path / "o.bin"
    run(capsys, "asm", "SLO $20", "--org", "$0801", "-o", at)
    run(capsys, "asm", "SLO $20", "-o", raw)
    assert at.read_bytes() == raw.read_bytes() == b"\x07\x20"
    assert "assembly failed" in fail(capsys, "asm", "FOO $10")


def test_run_calls(capsys, tmp_path):
    raw = tmp_path / "r.bin"
    code = assemble(0x1000, "STX $2000; STY $2001; STA $2002; INX; RTS")
    raw.write_bytes(code.ljust(16, b"\xea") + assemble(0x1010, "JMP $1010"))
    out = run(
        capsys,
        "run",
        str(raw) + "@1000",
        "--call",
        "1000:7:5:9",
        "--call",
        "1010",
        "--max-cycles",
        "30",
        "--dump",
        "2000+3",
    ).splitlines()
    assert out[0] == "1000 $1000  20 cycles  A=07 X=06 Y=09 SP=FF P=30"
    assert out[1].startswith("1010 $1010  3") and "(budget)" in out[1]
    assert "changed 01FE:01FF  01" in out and "changed 2000:2003  05 09 07" in out
    assert out[-1] == "2000  05 09 07"


def test_run_init_and_play(capsys):
    out = run(capsys, "run", *SEQ, "--init", "--play", "50").splitlines()
    assert out[0] == "INIT $1000  525 cycles  A=0F X=03 Y=06 SP=FF P=31"
    assert out[1].startswith("PLAY $1003 x50  ")
    assert "changed B418:B419  0F" in out


def test_run_errors(capsys, odd):
    path, _ = odd
    assert "nothing to run" in fail(capsys, "run", path)
    assert "unknown label: 'PLAY'" in fail(capsys, "run", path, "--play", "1")


def test_info(capsys, tmp_path):
    assert run(capsys, "info", PRG).splitlines() == ["span    1000:138A  (906 bytes)"]
    rom = tmp_path / "rom.bin"
    rom.write_bytes(bytes(0x1FFA) + b"\x01\xfe\x02\xfe\x03\xfe")
    out = run(capsys, "info", rom, "--base", "e000")
    assert "NMI     $FE01" in out and "RESET   $FE02" in out and "IRQ     $FE03" in out
    assert "NMI" not in run(capsys, "info", PRG, "--overlay", str(rom) + "@0")


def test_errors(capsys, tmp_path):
    assert "bad address or unknown label" in fail(capsys, "hex", PRG, "nolabel")
    assert "bad address" in fail(capsys, "hex", PRG, "10 00")
    assert "out of range" in fail(capsys, "hex", PRG, "ffff+2:10001")
    assert "NAME=ADDR" in fail(capsys, "hex", PRG, "-D", "x")
    assert "decimal N" in fail(capsys, "hex", PRG, "1000+x")
    assert "No such file" in fail(capsys, "hex", tmp_path / "missing.bin")


def test_module_entry(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jennings", "hex", PRG, "1000+1"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(Path(cli.__file__).with_name("__main__.py")), run_name="__main__")
    assert e.value.code == 0 and capsys.readouterr().out.startswith("1000  4C")
