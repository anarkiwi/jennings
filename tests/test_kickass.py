"""jennings.kickass against what Kick Assembler 5.25 makes of tests/kickass_cases.py."""

import re
import sys
from pathlib import Path

import pytest
from deity_informant_6502.isa import length
from kickass_cases import FILES, SOURCES, UNSUPPORTED

from jennings.kickass import Kick, KickError, assemble
from jennings.kickass.__main__ import main

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import kickass_oracle  # noqa: E402  pylint: disable=wrong-import-position,wrong-import-order

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EXPECTED = kickass_oracle.recorded()


@pytest.fixture(name="directory", scope="module")
def _directory(tmp_path_factory):
    path = tmp_path_factory.mktemp("kickass")
    for name, data in FILES.items():
        (path / name).write_bytes(data)
    return path


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_cases(name, directory):
    """The same file, labels and printed lines, or a rejection of the same line."""
    want, got = EXPECTED[name], kickass_oracle.candidate(SOURCES[name], directory)
    assert kickass_oracle.difference(SOURCES[name], want, got) is None
    line = isinstance(want, str) and re.match(r"[\w.]+:\d+: ", want)
    if line and ".return" not in SOURCES[name]:
        assert got.startswith(str(directory / line[0].strip()))


def test_cases_are_recorded():
    assert set(EXPECTED) == set(SOURCES)


@pytest.mark.parametrize("source", sorted(UNSUPPORTED))
def test_unsupported(source, directory):
    """What is outside the subset fails loudly instead of assembling wrongly."""
    with pytest.raises(KickError, match="u.asm:[12]: Unsupported: .*" + UNSUPPORTED[source]):
        Kick(source, str(directory / "u.asm")).run()


def test_disassembled_opcodes():
    """dejennings' source for every opcode, with operands in and outside the zero page."""
    want = b"".join(
        bytes([op, 0x34, high])[: length(op)] for high in (0, 0x12) for op in range(256)
    )
    data, _ = assemble((FIXTURES / "kickass_opcodes.asm").read_text(encoding="utf-8"))
    assert data == b"\x00\x20" + want


SOURCE = """\
#if WIDE
.const size = 2
#else
.const size = 1
#endif
        *=$c000 "Code"
start:  { loop: jmp loop }
        .fill size, cmdLineVars.get("fill").asNumber()
.print "size " + size
.print start
.print late
        *=$c008
late:
.namespace n { inner: }"""


def test_api():
    kick = Kick(SOURCE, defines=["WIDE"], variables={"fill": "7"}).run()
    data = bytes.fromhex("4c00c00707")
    assert kick.image() == (0xC000, data)
    assert kick.output() == b"\x00\xc0" + data
    assert kick.symbols() == {
        "start": 0xC000,
        "start.loop": 0xC000,
        "late": 0xC008,
        "n.inner": 0xC008,
    }
    assert kick.symbol_file() == (
        ".label start=$c000 {\n  .label loop=$c000\n}\n.label late=$c008\n"
        ".namespace n {\n  .label inner=$c008\n}\n"
    )
    assert kick.printed == ["size 2", "49152", "49160"]
    assert kick.passes == 2
    assert assemble(SOURCE, variables={"fill": "5"}) == (
        b"\x00\xc0" + data[:3] + b"\x05",
        kick.symbols(),
    )


def test_passes_follow_dependencies():
    """A pass learns every value that reads only known ones, so a chain takes a pass a link."""
    chain = ["        .byte l0"] + [".label l%d = l%d" % (k, k + 1) for k in range(4)]
    assert Kick("\n".join(chain + [".label l4 = 9"])).run().passes == 6


def test_error_in_a_macro_names_its_line():
    with pytest.raises(KickError, match="^prog.asm:2: Can't get a double"):
        assemble("m(true)\n.macro m(a) { .byte a }", "prog.asm")


def test_error_in_a_system_macro_names_its_call():
    with pytest.raises(KickError, match="^prog.asm:2: You can't start a new memoryblock"):
        assemble(".pseudopc 5 {\n BasicUpstart2(5) }", "prog.asm")


def test_deep_recursion_is_an_error():
    with pytest.raises(KickError, match="^x:1: Too deeply nested"):
        assemble(".function f(n) { .return f(n + 1) }\n.byte f(0)", "x")
    with pytest.raises(KickError, match="^x:1: Too deeply nested"):
        assemble(".byte " + "(" * 9999, "x")


def test_imports_search_the_source_directory_first(tmp_path, monkeypatch):
    places = [tmp_path / name for name in ("source", "cwd", "lib1", "lib2")]
    for k, place in enumerate(places):
        place.mkdir()
        (place / "f.asm").write_text(".byte %d" % k)
    monkeypatch.chdir(places[1])
    for k, place in enumerate(places):
        data, _ = assemble('#import "f.asm"', str(places[0] / "m.asm"), places[2:])
        assert data[2:] == bytes([k])
        (place / "f.asm").unlink()


def test_not_utf8(tmp_path):
    (tmp_path / "latin.asm").write_bytes(b'.text "\xe9"')
    with pytest.raises(KickError, match="m.asm:1: Unsupported: latin.asm is not UTF-8"):
        assemble('#import "latin.asm"', str(tmp_path / "m.asm"))


def test_command_line(tmp_path, capsys):
    source = tmp_path / "prog.asm"
    source.write_text(SOURCE)
    assert main([str(source), ":fill=7", "-define", "WIDE", "-symbolfile"]) == 0
    assert capsys.readouterr().out == "size 2\n49152\n49160\n"
    assert (tmp_path / "prog.prg").read_bytes() == bytes.fromhex("00c04c00c00707")
    assert (tmp_path / "prog.sym").read_text().startswith(".label start=$c000 {\n")
    (tmp_path / "inc").mkdir()
    (tmp_path / "inc" / "a.asm").write_text(".byte 1")
    source.write_text('#import "a.asm"')
    out = tmp_path / "out.bin"
    assert main(["-binfile", "-o", str(out), "-libdir", str(tmp_path / "inc"), str(source)]) == 0
    assert out.read_bytes() == b"\x01"


def test_command_line_errors(tmp_path, capsys):
    source = tmp_path / "prog.asm"
    assert main([str(source)]) == 1
    source.write_text("\n jam")
    assert main([str(source)]) == 1
    assert "Error: %s:2: " % source in capsys.readouterr().err
    assert not (tmp_path / "prog.prg").exists()
    with pytest.raises(SystemExit):
        main([str(source), "stray"])
