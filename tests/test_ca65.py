"""Ca65 translation, relocation and object layout on small original sources."""

import pytest

from jennings.ca65 import assemble
from jennings.ca65.__main__ import main


def build(tmp_path, text, **kwargs):
    source = tmp_path / "input.s"
    source.write_text(text)
    return assemble([source], **kwargs)["%O"]


def test_addressing(tmp_path):
    data = build(
        tmp_path,
        """
    .org $2340
    : lda #<*
    sta $f0,x
    ldx $01,y
    eor ($42,x)
    ora [$32],y
    asl a
    lsr
    bne :-
    .reloc
    jmp (target)
    target: jsr target
    jmp $3456
    """,
        start=0x1000,
    )
    assert data == bytes.fromhex("a940 95f0 b601 4142 1132 0a 4a d0f2 6c1110 201110 4c5634")


def test_macros_and_conditionals(tmp_path):
    data = build(
        tmp_path,
        r"""
    .linecont+
    .define lowmask(operand) operand & $0f
    .macro choose value,other
        .local again
        .if .blank(other)
            .byte lowmask(value)
            .exitmacro
        .elseif .xmatch(other,"go")
        again:  dex
                bne again
        .else
            .error "unrecognized option"
        .endif
    .endmacro
    .ifdef NEVER
        .fatal "wrong branch"
    .endif
    .ifndef NEVER
        .repeat 2, idx
            choose idx, "go"
            choose $1f + idx
        .endrep
    .endif
    .macpack cpu
    .if .cpu .bitand CPU_ISET_6502X
        axs #$80
        lax $f4
    .endif
    .byte .min(5,2), \
          .strlen("hi;")
    """,
    )
    assert data == bytes.fromhex("ca d0fd 0f ca d0fd 00 cb80 a7f4 02 03")


def test_scopes_strings_and_layout(tmp_path):
    data = build(
        tmp_path,
        """
    .struct Pair
        left .byte
        right .word 2
    .endstruct
    .enum Bits
        one=1
        two
        both=one | two
    .endenum
    .proc start
        .tag Pair
        @n = Bits::both
        @loop: lda #@n
        bne @loop
        .proc sub
            rts
        .endproc
    .endproc
    .charmap 65,$7e
    .byte .sizeof(Pair),.sizeof(Pair::right),Pair::right
    .addr start::sub
    .byte .sizeof(start),.sizeof(::start::sub),"Az",'b'
    """,
        start=0xC000,
    )
    assert data == bytes.fromhex("0000000000 a903 d0fc 60 050401 09c0 0a017e5a42")


def test_nested_definitions(tmp_path):
    data = build(
        tmp_path,
        """
    index .set 3
    .macro bind symbol
        .local temp
        temp .set index+1
        .ident(.concat("data_",symbol)) = temp
        index .set temp
    .endmacro
    bind "first"
    bind "second"
    .if .defined(data_first)
        .byte data_first, data_second
    .endif
    .scope local
        count = 1
    .endscope
    .byte local::count
    """,
    )
    assert data == bytes([4, 5, 1])


def test_relocations_and_data_types(tmp_path):
    data = build(
        tmp_path,
        """
    : bpl :+
    .word $c0de
    : .addr :--
    .dbyt $1234
    .lobytes :+,$abcd
    .hibytes :+,$abcd
    : .faraddr $123456
    .dword $12345678
    .word .loword($123456)
    .assert * <= $4100, error, "too long"
    """,
        start=0x4000,
    )
    assert data == bytes.fromhex("1002 dec0 0040 1234 0ccd 40ab 563412 78563412 5634")


def test_expression_binding(tmp_path):
    data = build(
        tmp_path,
        """
    .byte 2+3*4, 3|2<<4, 14 .mod 3, (7/2), 2+5 ^ 1
    .byte <($0100-$02), >$1234, ^$123456, <~$42, <(-7/2)
    .byte !0, (%111 <> 1) && (2=2), 1 || 0
    """,
    )
    assert data == bytes([14, 35, 2, 3, 6, 254, 18, 18, 189, 253, 1, 1, 1])


def test_link_files_and_imports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.s").write_text("""
    .import other:absolute, low:direct
    .import entry
    .segment "HEAD"
    .word entry
    .code
    lda low
    jmp other
    .zeropage
    .res 2
    """)
    (tmp_path / "b.s").write_text("""
    .export low:direct=4
    .export other
    other: rts
    .data
    .addr *
    .res 2,$ff
    .align 8,$12
    """)
    (tmp_path / "map.cfg").write_text("""
    SYMBOLS { entry: type=export, value=__CODE_RUN__; }
    MEMORY {
        ZP: file="", start=0,size=256;
        HEADER: start=%S-2,size=2;
        BANK: start=%S,size=16,fill=yes,fillval=$ee;
        RUNTIME: file="",start=$d000,size=256;
        EXTRA: file="extra.bin",start=__BANK_LAST__,size=256;
    }
    SEGMENTS {
        ZEROPAGE: load=ZP,type=bss;
        HEAD: load=HEADER;
        CODE: load=BANK,run=RUNTIME,define=yes;
        DATA: load=EXTRA;
        UNUSED: load=ZP,optional=yes;
    }
    """)
    main(["-o", "image.prg", "-S", "$4000", "-C", "map.cfg", "a.s", "b.s"])
    assert (tmp_path / "image.prg").read_bytes() == bytes.fromhex("00d0 a504 4c05d0 60") + bytes(
        [238]
    ) * 10
    assert (tmp_path / "extra.bin").read_bytes() == bytes.fromhex("0640 ffff 12121212")


def test_include_and_slice(tmp_path):
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "macros.inc").write_text(".define block $aa,$bb\n")
    (inc / "asset.bin").write_bytes(b"abcdef")
    path = tmp_path / "driver.s"
    path.write_text("""
    .include "macros.inc"
    .if .defined(MODE)
        .byte block
        .incbin "asset.bin",MODE,2
    .endif
    """)
    out = tmp_path / "image.bin"
    main(["-I", str(inc), "-DMODE=2", "-o", str(out), str(path)])
    assert out.read_bytes() == b"\xaa\xbbcd"


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ("lda missing", "undefined symbol missing"),
        ("bne target\n.res 128\ntarget: rts", "too big"),
        ("lda #$100", "too big"),
        ("fake $20", "unknown instruction"),
        (".align 3", "power of two"),
        (".byte 1+", "missing operand"),
        (".word 2 3", "unexpected"),
        (".word (2+3", "unbalanced"),
        (".proc a", "unclosed scope"),
        (".macro m", "unterminated"),
        (".if 1", "unterminated"),
        ('.fatal "stop"', "stop"),
        ('.assert 0,error,"failure"', "failure"),
        ('.include "absent.s"', "cannot locate"),
        ('.segment "BAD"\nnop', "unmapped segment"),
        ("loop: nop\nloop: rts", "duplicate symbol"),
        ("lax $12", "unknown instruction"),
        (".res -1", "invalid reserve"),
    ],
)
def test_diagnostics(tmp_path, source, match):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, source, cpu="6502")


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("FEATURES {}", "unsupported section"),
        ("SEGMENTS { CODE:load=M; }", "unknown region"),
        ("MEMORY { M:start=0,size=1; } SEGMENTS { CODE:load=M; }", "exceeds"),
        ("MEMORY { M:start=8,size=16; } SEGMENTS { CODE:load=M,start=1; }", "overlap"),
        ("MEMORY { M:start=0,size=2; M:start=2,size=2; }", "duplicate"),
    ],
)
def test_invalid_configs(tmp_path, config, message):
    with pytest.raises(ValueError, match=message):
        build(tmp_path, "lda #1", config=config)
