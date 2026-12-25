"""The DASM-style front end on small original sources."""

import pytest

from jennings.dasm import DasmError, Scope, assemble, main, parse, referenced, walk


def code(text, **symbols):
    return assemble(text, symbols).code.hex(" ")


def test_program():
    """Labels with and without a colon, equates, assertions and what a program reports."""
    found = assemble(
        """
        processor 6502
        org $1000
ptr     = $fb           ; a zero page pointer
COUNT   = STEP*2
entry:  ldx #COUNT-1
.IF (STEP > 9)
        nop
.ENDIF
loop    lda table,x
        sta (ptr),y
        dex
        bpl loop
        rts
table:  dc.b 1,2,<table,>table
        ds.b 2,$ea
words:dc.w table+1
        if (entry & $ff00) != (words & $ff00)
        err
        endif
""",
        {"STEP": 2},
    )
    assert found.origin == 0x1000
    assert found.code == bytes.fromhex("a203 bd0b10 91fb ca 10f8 60 01020b10 eaea 0c10")
    assert found.labels == {"entry": 0x1000, "loop": 0x1002, "table": 0x100B, "words": 0x1011}
    assert found.equates == {"ptr": 0xFB, "COUNT": 4}
    assert found.instructions == (0x1000, 0x1002, 0x1005, 0x1007, 0x1008, 0x100A)
    assert found.data["table"] == (0x100B, 6) and found.data["words"] == (0x1011, 2)
    assert found.data["entry"] == (0x1000, 0)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("asl", "0a"),
        ("asl a", "0a"),
        ("brk", "00"),
        ("lda #-1", "a9 ff"),
        ("lda ($12,x)", "a1 12"),
        ("lda ($12),y", "b1 12"),
        ("lda ($12)+1", "a5 13"),
        ("sta <$12,x", "95 12"),
        ("sta <$1234,x", "9d 34 12"),
        ("lda <$1234+1", "a5 35"),
        ("lda #<$1234", "a9 34"),
        ("lda ($1200+$34),y", None),
        ("jmp ($1234)", "6c 34 12"),
        ("jmp $12", "4c 12 00"),
        ("lda $12,y", "b9 12 00"),
        ("ldx $12,y", "b6 12"),
        ("ldy $1234,y", "bc 34 12"),
        ("sty $12,y", "94 12"),
        ("ldx $1234,x", "be 34 12"),
        ("stx $1234,y", None),
        ("slo $1234,y", "1b 34 12"),
        (".BYTE (1, 2)", "01 02"),
        (".byte (1)+(2)", "03"),
        ("dc.b 256", None),
        ("ds.w 2,$1234", "34 12 34 12"),
        ("ds.b 0-1", None),
        ("beq $0100", None),
    ],
)
def test_statement(text, expected):
    if expected is None:
        with pytest.raises(DasmError, match="line 2: "):
            assemble("\n " + text)
    else:
        assert code(" " + text) == expected


@pytest.mark.parametrize(
    "text, value",
    [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("10-3-2", 5),
        ("7/2", 3),
        ("7 % 4", 3),
        ("%101", 5),
        ("1 << 4 >> 2", 4),
        ("$f0 | $0f & $3 ^ 1", 0xF2),
        ("<$1234 + >$1234", 0x46),
        ("!0 + !5", 1),
        ("2 > 1 == 1", 1),
        ("3 <= 2 || 4 >= 4 && 1 != 1", 0),
        ("1 || nothing", 1),
        ("nothing && 0", 0),
        ("nothing || 1", 1),
        ("1 && 2", 1),
        ("0 || 0", 0),
        ("two + 1", 3),
        ("loop", None),
        ("nothing || 0", None),
        (".DEFINED(two)", 1),
        ("!.DEFINED(nothing)", 1),
    ],
)
def test_expression(text, value):
    ((_, _, tree),) = parse(f"it = {text}")
    scope = Scope({}, {"two": 2, "loop": "loop"}, {"two"})
    assert scope.value(tree) == value


def test_conditions_stay_open_in_the_tree():
    """Both sides are in the tree; statements may share a line with their condition."""
    source = """
 .IF (A == 0) .BYTE (1) .ELSE .BYTE (2) .ENDIF
 .IF (.DEFINED(A))
 .IF (B) inx .ENDIF
 .ELSE
 iny
 .ENDIF
"""
    tree = parse(source)
    assert tree[0] == ("if", ("==", "A", 0), (("data", (1,), 1),), (("data", (2,), 1),))
    assert (tree[0].line, tree[1].line, tree[1][3][0].line) == (2, 3, 6)
    assert [n[0] for n in walk(tree)] == ["if", "data", "data", "if", "if", "op", "op"]
    assert referenced(tree) == {"A", "B"}
    assert assemble(tree, {"A": 0, "B": 1}).code == b"\x01\xe8"
    assert assemble(tree, {"A": 1, "B": 0}).code == b"\x02"
    assert tree == parse(source.replace("\n .ELSE\n iny", " ; comment\n\n .ELSE\n iny"))


def test_referenced_names():
    source = "l = e+1\n org o\nm: lda (p),y\n dc.b <d,3\n ds.b s,f\n"
    assert referenced(parse(source)) == {"e", "o", "p", "d", "s", "f"}


def test_zero_page_forms_of_forward_names():
    """An operand is absolute until its name is known to be below $100."""
    assert code(" lda late\nlate = $12") == "a5 12"
    assert code(" lda late\n rts\nlate:") == "a5 03 60"
    assert code(" org $1000\n lda late\n rts\nlate:") == "ad 04 10 60"


def test_origin():
    """The code runs from the lowest address to the highest."""
    found = assemble(" org 5\n nop\n org 2\n inx")
    assert (found.origin, found.code) == (2, b"\xe8\0\0\xea")
    assert found.instructions == (5, 2)
    assert (assemble(" org 5").origin, assemble(" org 5").code) == (5, b"")
    found = assemble("l: jmp l", origin=0x2000)
    assert (found.origin, found.code) == (0x2000, b"\x4c\0\x20")


def test_an_equate_goes_over_a_symbol():
    found = assemble("A = 2\nB = missing\n dc.b A", {"A": 1})
    assert found.code == b"\x02" and found.equates == {"A": 2}


@pytest.mark.parametrize(
    "text, message",
    [
        ("\n lda nowhere+1", "line 2: unknown nowhere"),
        (" .IF (OPEN)\n nop\n .ENDIF", "line 1: unknown OPEN"),
        ("x: nop\nx: nop", "line 2: duplicate label x"),
        (" .IF (1)\n nop", "line 1: if without endif"),
        (" nop\n .ENDIF", "line 2: endif without if"),
        (" .IF (1)\n .ELSE\n .ELSE\n .ENDIF", "line 3: second else"),
        (" if 1\n err\n endif", "line 2: err"),
        (" frob 1", "line 1: unknown statement frob"),
        (" processor 6803", "line 1: unknown statement processor"),
        (" inx 1", "line 1: INX has no such addressing mode"),
        (" lda 1,z", "line 1: unexpected ,z"),
        (" lda 1 2", "line 1: unexpected 2"),
        (" lda (1", "line 1: unbalanced"),
        (" lda #1+(2", "line 1: missing \\)"),
        (" lda 1+", "line 1: expected an operand, not the end"),
        (" lda @", "line 1: expected an operand, not @"),
        (" lda #.DEFINED(1)", "line 1: expected .DEFINED"),
        (" ds.b 1,2,3", "line 1: too many operands"),
        (" dc.b 1/0", "line 1: .*zero"),
        (" nop\n org 0-1", "line 2: cannot set the origin to -1"),
        (" org $ffff\n lda #1", "line 2: code runs past"),
        ("far: ds.b 200\n bne far", "line 2: branch out of range by 74"),
        (" ds.b $fc\n lda x\nx = ($ff-y)*$100\ny:", "do not settle"),
    ],
)
def test_errors_name_the_line(text, message):
    with pytest.raises(DasmError, match=message):
        assemble(text)


def test_command_line(tmp_path, capsys):
    source, out = tmp_path / "in.s", tmp_path / "out"
    source.write_text(" org $c000\n lda #SPEED\n")
    assert main([str(source), "-DSPEED=$10+1", "-o", str(out)]) == 0
    assert out.read_bytes() == b"\0\xc0\xa9\x11"
    assert main([str(source), "-DSPEED", "-f3", "-o", str(out)]) == 0
    assert out.read_bytes() == b"\xa9\x01"
    assert main([str(source)]) == 1
    assert "line 2: unknown SPEED" in capsys.readouterr().err
