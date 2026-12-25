"""jennings.acme against the files acme 0.97 writes (tests/acme_cases.py)."""

import os
import subprocess
import sys
from bisect import bisect_left

import pytest

from acme_cases import ERRORS, EXPECTED, SOURCES, UNSUPPORTED
from jennings.acme import SOL, Acme, AcmeError, assemble, main, mnemonics, read_symbol_list


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_to_directive(name):
    """Without -o, !to names the file and picks the format; the symbol list matches."""
    acme = Acme([("src.asm", SOURCES[name])]).run()
    want = {k: v for k, v in EXPECTED[name].items() if k not in ("labels", "out")}
    assert ({acme.outname: acme.output()} if acme.outname else {}) == want
    assert acme.symbol_list() == EXPECTED[name]["labels"]


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_read_symbol_list_inverts_symbol_list(name):
    """The defined symbols, values as the list prints them (32-bit), size suffixes dropped."""
    acme = Acme([("src.asm", SOURCES[name])]).run()
    want = {n: v & 0xFFFFFFFF for n, v in acme.symbols().items() if v is not None}
    assert read_symbol_list(EXPECTED[name]["labels"]) == want


def test_read_symbol_list_forms():
    text = "\tb+2\t= $3\n\tz\t= ?\t; ?\n  name=$C000\t; unused\nnot a line\n"
    assert read_symbol_list(text) == {"b": 3, "name": 0xC000}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_outfile_overrides_to(name):
    """-o wins over !to, whose format is then ignored: the output stays plain."""
    acme = Acme([("src.asm", SOURCES[name])], outname="out").run()
    assert (acme.outname, acme.output()) == ("out", EXPECTED[name]["out"])


@pytest.mark.parametrize("source", sorted(ERRORS))
def test_errors(source):
    with pytest.raises(AcmeError) as info:
        Acme([("e.asm", source)]).run()
    assert ERRORS[source] in str(info.value)
    assert str(info.value).startswith("e.asm:")


@pytest.mark.parametrize("source", sorted(UNSUPPORTED))
def test_unsupported(source):
    """ACME features outside the subset fail loudly instead of assembling wrongly."""
    with pytest.raises(AcmeError, match="Unsupported: " + UNSUPPORTED[source]):
        Acme([("u.asm", source)]).run()


def test_assemble():
    """The API returns the output file bytes and the global symbols in list order."""
    data, symbols = assemble(SOURCES["player"])
    assert data == EXPECTED["player"]["out"]
    assert list(symbols) == ["ADDR", "init", "_init", "TRACK", "frc", "tab", "play"]
    assert symbols["frc"] == 0x1023 and symbols["TRACK"] == 0xF0


def test_formats():
    """-f selects the apple header; a !to format wins over it, as in ACME. A !to without a
    format takes -f's, and with neither there is no format to write."""
    text = "*=$c000\n!by 1, 2\n"
    assert assemble(text, fmt="apple")[0] == b"\x00\xc0\x02\x00\x01\x02"
    assert assemble('!to "x", plain\n' + text, fmt="apple")[0] == b"\x01\x02"
    assert assemble('!to "x"\n' + text, fmt="plain")[0] == b"\x01\x02"
    with pytest.raises(AcmeError, match="No output format given"):
        Acme([("s", '!to "x"\n' + text)]).run()
    with pytest.raises(AcmeError, match="Unknown output format"):
        Acme([("s", text)], fmt="d64")


def test_cpu():
    """The 6502 set has no illegals; 6510 adds them with ACME's ASR alias of ALR."""
    assert "lax" not in mnemonics("6502") and mnemonics("6510")["lax"]["abs"] == {1: 0xA7, 2: 0xAF}
    assert mnemonics("6510")["asr"] is mnemonics("6510")["alr"]
    assert mnemonics("NMOS6502") is mnemonics("6510")
    assert assemble("*=0\nlax $12\n", cpu="6510")[0] == b"\xa7\x12"
    with pytest.raises(AcmeError, match="Unsupported: !cpu 65816"):
        mnemonics("65816")


def test_multiple_sources():
    """Sources are assembled in order every pass, sharing symbols."""
    acme = Acme([("a", "*=$1000\njmp b\n"), ("b", "b nop\n")], outname="o").run()
    assert acme.output() == b"\x4c\x03\x10\xea"
    assert acme.image() == (0x1000, b"\x4c\x03\x10\xea")


def test_passes():
    """Passes repeat while undefined results remain, as many as acme -v2 reports."""
    acme = Acme([("s", "*=0\n!by a\na = b\nb = c\nc = 1\n")]).run()
    assert acme.passno == 4 and acme.output() == b"\x01"
    acme = Acme([("s", "*=0\nc = b\nb = a\na = 1\n!by c\n")]).run()
    assert acme.passno == 3


class _Listing(Acme):
    """Reference for ``Acme(sites=True)``: the sites of each pass taken at the private hooks."""

    def __init__(self, sources):
        super().__init__(sources, cpu="6510")
        self.lines = [i for i, char in enumerate(self.streams[0][1]) if char == SOL]
        self.sites = {}

    def _pass(self):
        self.sites.clear()
        super()._pass()

    def _instruction(self, modes):
        pc, offset, line = self.pc, self.wi, bisect_left(self.lines, self.i) + 1
        super()._instruction(modes)
        self.sites[pc] = line, bytes(self.mem[offset : self.wi])


_SITES = """; three lines of
; comment

*=$1000
!macro store .v {
    lda #.v
    sta $d020 : inx
}
start
    +store 1
    jmp end
    !byte 1, 2
    +store 2
    lax table,y
    bne start
end rts
table !word start
"""


def test_sites():
    """Instruction sites of the final pass: macro bodies by their own lines, data left out."""
    acme = Acme([("a.asm", _SITES)], cpu="6510", sites=True).run()
    assert acme.passno > 1
    assert acme.sites == {
        0x1000: (6, b"\xa9\x01"),
        0x1002: (7, b"\x8d\x20\xd0"),
        0x1005: (7, b"\xe8"),
        0x1006: (11, b"\x4c\x16\x10"),
        0x100B: (6, b"\xa9\x02"),
        0x100D: (7, b"\x8d\x20\xd0"),
        0x1010: (7, b"\xe8"),
        0x1011: (14, b"\xbf\x17\x10"),
        0x1014: (15, b"\xd0\xea"),
        0x1016: (16, b"\x60"),
    }
    assert acme.sites == _Listing([("a.asm", _SITES)]).run().sites
    assert acme.output() == Acme([("a.asm", _SITES)], cpu="6510").run().output()


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_sites_match_private_hooks(name):
    """Every test source yields the sites a subclass records at ``_pass``/``_instruction``."""
    sources = [("src.asm", SOURCES[name])]
    assert Acme(sources, cpu="6510", sites=True).run().sites == _Listing(sources).run().sites


def test_sites_first_source_only():
    """Sites are off by default and cover only the first of several sources."""
    sources = [("a.asm", "*=$1000\n nop\n jmp b\n"), ("b.asm", "b rts\n")]
    assert Acme(sources).run().sites is None
    assert Acme(sources, sites=True).run().sites == {
        0x1000: (2, b"\xea"),
        0x1001: (3, b"\x4c\x04\x10"),
    }


def test_cli(tmp_path, monkeypatch, capsys):
    src = tmp_path / "p.asm"
    src.write_text(SOURCES["player"], encoding="latin-1")
    out, labels = tmp_path / "p.bin", tmp_path / "p.lbl"
    assert main(["-l", str(labels), "-o", str(out), str(src)]) == 0
    assert out.read_bytes() == EXPECTED["player"]["out"]
    assert labels.read_text(encoding="latin-1") == EXPECTED["player"]["labels"]
    monkeypatch.chdir(tmp_path)
    assert main(["--symbollist", "q.lbl", str(src)]) == 0
    assert (tmp_path / "player.bin").read_bytes() == EXPECTED["player"]["player.bin"]
    src.write_text("x = 1\n", encoding="latin-1")
    assert main([str(src)]) == 0
    assert "No output file specified" in capsys.readouterr().err
    src.write_text("nop\n", encoding="latin-1")
    assert main(["-o", str(out), str(src)]) == 1
    assert "Program counter undefined" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.asm")]) == 1


def test_module_entry(tmp_path):
    """``python -m jennings.acme`` is the same command line."""
    src = tmp_path / "p.asm"
    src.write_text("*=$1000\nrts\n", encoding="ascii")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run(
        [sys.executable, "-m", "jennings.acme", "-f", "apple", "-o", "p.out", "p.asm"],
        cwd=tmp_path,
        check=True,
        env=env,
    )
    assert (tmp_path / "p.out").read_bytes() == b"\x00\x10\x01\x00\x60"
