"""Kick Assembler sources for the tests and the oracle, and the files they import."""

FILES = {
    "data.bin": b"aAbBcC",
    "lib.asm": b".filenamespace lib\nvalue: .byte 7\n.macro @poke(a) { sta a }\n",
    "once.asm": b"#importonce\n#define SEEN\n.byte 9\n.label seen = 3\n",
    "twice.asm": b".byte 8\n",
    "broken.asm": b"#if A\n#foo\n#endif\n#foo",
    "latin.bin": b"\xe9",
}

# What .print shows for each expression, or its rejection.
EXPRESSIONS = r"""
1+2*3-4/2
2+3<<1
10-2-3
100/5/2
7/2
1/3
0.1+0.2
1/0
0/0
-1/0
1.5&3
$ffffffff&-1
1<<32
1<<64
1<<-1
-7>>1
~5
~5000000000
6|1^1
6^7|1
1^3&2
1000000
12345678
123456789012
2147483648
-2147483648
0.0001
0.00012345
10000000.5
$ffffffffffffffff
1_000
%101
<$1234
>$1234
<$1234+$ff
>$1234+$ff
<$1234<<2
2*<$1234
-<$1234+1
<$1234|$100
>-1
1<2==true
true||false&&false
true?1:false?2:3
1 == 1 ? "a" : "b" + "c"
!(1<2)||true
"a"+1+2
"a"+(1+2)
"a"+1*2
"a"+true+null+'b'
"1"==1
1=="1"
true==1
null==null
null!=null
'a'
'a'+1
'a'+'b'
'\''
'\\'
"a\b"
@"a\"b\\"
"abc".charAt(1)+1
"abc".substring(1,2)
"abc".size()
"ab".toUpperCase()
"35".asNumber()+1
"ff".asNumber(16)
"true".asBoolean()
1234.string().charAt(2)
[1+2]*3
PI
sin(1)
round(2.5)
round(-2.5)
mod(-7,3)
mod(7.9,3)
max(1,2)+min(1,2)
floor(-1.5)
sqrt(-1)
cbrt(1/0)
cbrt(2)
exp(1000)
round(1/0)
round(-1/0)
-1/0*0
max(1,0/0)
0/0==0/0
log(0)
pow(2,3)
hypot(3,4)
IEEEremainder(5,3)
toDegrees(PI)
signum(-3)
toHexString(-1)
toHexString(1.5)
toHexString(255,4)
toIntString(5,4)
toBinaryString(5,8)
toOctalString(8,4)
List().add(3,1,2).sort()
List().add(1,"b",'c').reverse()
List().add(1,2).remove(0).add(5).set(0,"x")
List(2).get(1)
List().add(1).addAll(List().add(2)).size()
Hashtable().put("b",2,"a",3,1,4,"zz",5).keys()
Hashtable().put(1,2).get("1")
Hashtable().put(1,2).get(5)
Hashtable().put(1,2).containsKey(1)
Hashtable().put(1,2).remove(1)
CmdArgument(AT_IMMEDIATE,5)
CmdArgument(AT_INDIRECT,5).getType()
""+AT_ABSOLUTE+AT_ABSOLUTEX+AT_ABSOLUTEY+AT_IZEROPAGEX+AT_IZEROPAGEY+AT_NONE
LDA_IMM+RTS+BNE_REL+asmCommandSize(LDA_ABS)
LIGHT_GREY
cmdLineVars.get("x").asNumber()+1
getNamespace()
true||foo
<$1234==52
1+"a"
1|2==2
"a"*2
"a"<"b"
true+1
-true
1?2:3
1||true
1&&true
+1
1--1
.5
5.
$
$1.5
0x10
1e3
%2
1_
"ab
@"\q"
'ab'
foo
foo(1)
sin()
mod(7,0)
"abc".charAt(5)
"abc".substring(1,5)
"3x".asNumber()
"a".foo()
"a".size(5)
5[0]
asmCommandSize(LDA_IMM)
asmCommandSize(2)
100000*100000
10000000000*1000000000000
1000000/10000000000000000000000
$11112222333344445
Hashtable().put("a1",1,"b2",1,"c3",1,"d4",1,"e5",1,"f6",1,"g7",1,"h8",1,"i9",1,"j10",1,"k11",1,"l12",1,"m13",1).keys()
List().addAll(5)
"zz".asNumber(16)
"zz".asNumber(36)
"0x10".asNumber(16)
"0b1".asNumber(16)
"0b1".asNumber(2)
"+f".asNumber(16)
"".asNumber(16)
"".asNumber()
"-".asNumber(16)
"1_0".asNumber(16)
"1".asNumber(1)
"1".asNumber(99)
"12".asNumber(10)
"1.5".asNumber(10)
"ffffffffff".asNumber(16)
"-80000000".asNumber(16)
"80000000".asNumber(16)
!5
!"a"
'a' == "a"
'a' == "b"
'a' != "a"
Hashtable().put(1,2)
"f f".asNumber(16)
"-f".asNumber(16)
(5).string(1)
(5).number(1)
(5).charAt(0)
5 == "5"
5 == true
"3.5".asNumber()
" 5 ".asNumber()
"1e3".asNumber()
"-5".asNumber()
(0/0)/0
toIntString(-5,4)
true != null
"abc".charAt(0,1)
"abc".charAt()
true && 1
false || 1
getNamespace(1)
"a".x
5.x
(late).x
(1+2
"a" == 'a'
'a' == 1
true == 5
"a" != 5
null == 5
1 == true
List() == List()
toHexString("a")
List().get(0)
List().add(1).lock().add(2)
Hashtable().put(1)
1 2
(1
""".strip().split("\n")

_ENCODED = "".join(
    '.encoding "%s"\n.text "az AZ@[]~£←"\n.text @"\\n\\r\\t\\$ff"\n.byte \'a\', \'Z\'+1\n' % name
    for name in "ascii petscii_mixed screencode_mixed petscii_upper screencode_upper".split()
)
_ENCODED = _ENCODED.replace("£←", "", 1) + '.text "π"\n'

SOURCES = {"expression %s" % expression: ".print " + expression for expression in EXPRESSIONS}
SOURCES.update(
    {
        "encodings": _ENCODED,
        "blocks": """\
        *=$1010 "Late"
        .byte 1
        *=$1000 "Early"
start:  jmp *
        .pc = $c000 "Tables" virtual
table:  .fill 256, 0
after:  .byte 0
        *=$1008
        .word table, after
        .memblock "More"
        nop""",
        "overlap": "*=$1000\n nop\n nop\n*=$1001\n nop",
        "default block": " nop\n .word *",
        "empty": "*=$1000",
        "forward origin": "*=late\na: jmp a\n.label late = after\n.label after = $1500",
        "sizes": """\
.label zp = $12
        lda zp; lda zp,x; lda (zp,x); lda (zp),y; ldx zp,y; sta zp,y
        lda.abs zp; lda.a zp,x; lda.zp $1234; lda.z later; lda later; lda later,x; stx.zp later,y
        lda (later),y; lda #later; lda <later; lda -1; lda 5.5; lda (zp)+1; lda (zp+1)*2,x
        lda [zp]; jmp [zp]; jmp (zp); jmp zp; lda $12345; lda #$1234; lda #-1; asl; asl zp
        lda.imm zp; lda.izy zp; lda.absx zp; bne.r *
.label later = $34""",
        "undocumented": """\
        slo $12,y; sax $12,y; lax #5; lxa #5; lax $5,y; ahx ($5),y; sha $1234,y; shx $5,y
        shy $5,x; sbc2 #4; las $5,y; lae $5,y; anc #3; anc2 #3; alr #1; asr #1; arr #1; axs #1
        sbx #1; xaa #1; ane #1; tas $5,y; shs $5,y; dcp $5; dcm $5; isc $5; ins $5; isb ($5),y
        rla $5; rra $5; sre $5; nop $5; nop $1234,x; nop #5; nop""",
        "documented": ".cpu _6502NoIllegals\n.pseudocommand slo { .byte 1 }\n lda #5\n slo",
        "sized indirect": " lda.zp ($5,x)\n lda.z ($1234,x)\n lda.z (late,x)\n lda.abs ($5),y\n"
        " lda.a #late\n.label late = 5",
        "no undocumented": ".cpu _6502NoIllegals\n slo $5",
        "zero page labels": """\
        lda first,y; lda.abs first; ldx first,y; jmp first; lda first; lda first+1,x; lda 1+first; lda (first,x); lda max(first,1); lda n.second
*=$10 virtual
.zp { first: .byte 0 }
.namespace n { .zp { second: .byte 0 } }""",
        "multi labels": """\
!:      bne !-
        bne !+
!:
!a:     bne !a-
        {
        bne !--
!:      bne !-
        bne !---
        bne !++
        }
!:      lda !-
!:      nop""",
        "argument labels": " ldx tmp:#5\n stx tmp\n lda a:$1234,x\n lda b:($12),y\n .word a, b",
        "scopes": """\
.label q = $10
outer: {
        lda q
        lda inner.c
q:      nop
inner:  {
c:      jmp outer
@up:    nop
        }
        }
        .word outer.q, outer.inner.c, up, @q
after:

        { x: nop }
.label value = $1234
        { y: nop }
        .word after.x, value.y, value""",
        "no scope": "a: ;\n{ b: nop }\n.word a.b",
        "loop labels": """\
        .word loop[1].x, loop[1].sub[0].y, test.z, call.again, cmd.again
loop:   .for (var i = 0; i < 2; i++) { x: .byte i
sub:    .for (var j = 0; j < 1; j++) { y: nop } }
test:   .if (1 > 2) { nop } else { nop
z:      nop }
call:   m()
cmd:    p
.macro m() { nop
again:  nop }
.pseudocommand p { nop
again:  nop }""",
        "namespaces": """\
.namespace vic { .label border = $d020
.const c = 5
.function f() { .return getNamespace() } }
.namespace vic { .label ground = border + 1
        .byte c
        .print f()
.namespace sub { .print getNamespace()
here:   nop } }
        sta vic.border
        sta vic.ground
        jmp vic.sub.here
.function f() { .return "root" }
        .print f()
.namespace lib { .function @g() { .return @f() } }
        .print g()
.filenamespace rest
tail:   jmp tail""",
        "namespace constant": ".namespace n { .const c = 5 }\n .byte n.c",
        "variables": """\
.var x = 5
        .byte x++, x--, x
.eval x += 3
.eval x *= 2
.eval x -= 1
.eval x /= 3
.eval var y = x
        .byte x, y, x = 7, x
.enum { A, B = 9, C }
.enum { D = "d" }
        .byte A, B, C
        .text D
.const s = "s"
        .text s + x
.var none
        .print none
        .print late
.var z = late
        .byte z
.eval z = z + 1
        lda z
.label late = 5""",
        "data": """\
        .byte 256, -1, 1.9, -1.9, 5000000000
        .word $12345, -1, 'a', *, *
        .dword $123456789, -1
        .fill 3, i
        .fill 2, [i, i*2, 'a']
        .fill 2, (i+1)*2
        .fill 1, 5000000000
        .fillword 2, i*$101
table:  .lohifill 3, i*$101
        lda table.lo,x
        lda table.hi,x
        .align 16
        .byte 1
        .align 3
        .text "a" + 5
        .te 'b'
        .byte
        .fill mod(7,4), mod(i,2)==0 ? $01 : (mod(i,3)==1 ? $00 : ($02))""",
        "cubes": ".for (var i = -9; i < 99; i++) .print cbrt(i*i*i)",
        "conditions": """\
.if (1 == 1) lda #1; lda #2
.if (1 == 2) { lda #3 } else lda #4
.if (false)
        lda #5
else {
        lda #6 }
.if (true) .if (false) nop
else rts
.if (true) { .var x = 5 }
        rts""",
        "loops": """\
.for (var i = 0, var j = 5; i < 3; i++, j--) .byte i + j
.for (var i = 0; i < 2; i++) { .for (var j = 0; j < 2; j++) { l: .word l } }
.var k = 0
.while (k < 3) { .byte k
.eval k++ }
.for (; k > 1;) .eval k = k - 1
        .byte k
.for (var i = 0; i < 0; i++) nop""",
        "functions": """\
.function area(w, h) { .return w * h }
.function area(w) { .return area(w, w) }
.function fact(n) { .if (n > 1) .return n * fact(n - 1)
  .return 1 }
.function count(n) { .var s = 0
  .while (s < n) .eval s++
  .return s }
.function nothing() { }
.function shifted(a) { .return a + late }
.var g = 1
.function bump() { .eval g = g + 1
  .return g }
        .byte area(2, 3), area(4), fact(5), count(3), shifted(1), bump(), bump(), g
        .print nothing()
.function list() { .var l = List()
  .for (var i = 0; i < 3; i++) .eval l.add(i)
  .return l }
        .print list()
.label late = 9""",
        "macros": """\
        m(1, $20)
x:      m(2, late)
        :m(3, 4)
        .word x.again
        none()
        down(3)
.macro m(a, b) {
again:  lda #a
        sta b
        bne again
}
.macro none() nop
.macro down(n) { .if (n > 0) down(n - 1)
        .byte n }
.label late = 5""",
        "macro scope": ".macro m() { .byte q }\n{ .label q = 5\n m() }\n.label q = 6",
        "pseudo commands": """\
.function next(arg) {
  .if (arg.getType() == AT_IMMEDIATE) .return CmdArgument(AT_IMMEDIATE, >arg.getValue())
  .return CmdArgument(arg.getType(), arg.getValue() + 1) }
.pseudocommand mov16 src : tar {
        lda src
        sta tar
        lda next(src)
        sta next(tar) }
.pseudocommand nop arg { .byte arg.getType() == AT_NONE ? 0 : 1 }
        mov16 #late : $20
        mov16 $1234,x : ($30),y
        mov16 late : $1000
        :nop
        :nop ($5,x)
        nop $5
.label late = $1234""",
        "locked values": """\
.define list, table {
  .var list = List()
  .for (var i = 0; i < 3; i++) .eval list.add(i)
  .var table = Hashtable().put("a", 1) }
.const more = List().add(late).lock()
        .byte list.get(1) + late, table.get("a"), more.get(0)
.label late = 5""",
        "unlocked value": ".var l = List().add(1)\n .byte l.get(0) + late\n.label late = 5",
        "pseudopc": """\
*=$1001
.pseudopc $2002 { a: jmp a
        .align 8
b:      jmp b }
c:      jmp c
        .word a, b
.pseudopc late { d: jmp d }
.label late = $3000""",
        "braces on their own line": """\
.pseudopc 5

// here
{ .word * }
.zp
{ nop }
.namespace n
{ nop }
.enum
{ A,
  B
  , C
}
.macro m(a)
{ .byte a }
.pseudocommand p a
{ .byte 6 }
        m(C)
        p 5""",
        "far pseudopc": ".pseudopc $12345 { a: .dword a }\n.pseudopc 1<<40 { b: .dword b }",
        "nested pseudopc": ".pseudopc $20 { .pseudopc $30 { nop } }",
        "block in pseudopc": ".pseudopc $20 {\n*=$3000\n nop }",
        "preprocessor": """\
/*
#if NOT
*/
#define A // set
#if A && !B || C
        .byte 1
#elif A
        .byte 2
#else
        .byte 3
#endif
#undef A
  #if A
        ? don't [ ~
    #if GIVEN
        .byte 4
    #endif
  #elif (GIVEN)
        .byte 5
  #else
        .byte 6
  #endif
#importif GIVEN "twice.asm"
#importif A "missing.asm" """,
        "imports": """\
#import "once.asm"
#import "once.asm"
#import "twice.asm"
#import "twice.asm"
#if SEEN
        .byte seen
#endif
{
#import "lib.asm"
}
        lda lib.value
        poke($1234)
        .import source "twice.asm"
        .import binary "data.bin"
        .import binary "data.bin", 2
        .import binary "data.bin", 2, 1
        .import binary "data.bin", 20
        .import c64 "data.bin", 1, 2
        .import text "data.bin", 1, 3""",
        "missing import": '#import "missing.asm"',
        "short import": '.import binary "data.bin", 2, 20',
        "basic upstart": """\
        BasicUpstart2(start)
start:  inc $d020
        jmp start""",
        "basic upstart at": """\
        *=$0801
        BasicUpstart($0810)
        *=$0810
        rts""",
        "unresolvable upstart": " BasicUpstart(start)\nstart: nop",
        "separators": "a:b: nop;;nop;\n{ nop } nop\n /* c */ lda /*\n*/ #max(1,\n2) // d",
        "ignored": ' .break\n .break "if y<5"\n .watch $d018\n .watch 5,,"hex8"\n nop',
        "printed": '.var x = 2\n.print "x=" + x\n.print @"two\\nlines"',
        "errorif": '.errorif late > 5, "no"\n.errorif late == 5, "late"\n.label late = 5',
        "generated": """\
.cpu _6502
.label KEY_A = $01
.label dj_cell = $34
.label dj_table = $1234
*=$0010 virtual
record: {
  slot: .byte 0
        .fill 2, 0    // tail
}
*=$0013 virtual
other: { slot: .byte 0 }
        *=$0800
entry:                  ldx  #$05    // $0800
l_1:                    lda.abs dj_cell
                        lda  dj_table,x
                        sta  record.slot
                        lax  (dj_cell),y
                        inc  other.slot + $1
                        slo dj_table
                        beq  paint.l_1
                        cpy  #KEY_A
                        jmp  smc + $1
        .encoding "screencode_upper"
        .text "SID#2 "
        .for (var i=0; i<3; i++) {
        .text "0123456789ABCDEF"
        }
        .fill 8, mod(i,4)==0 ? $01 : (mod(i,4)==1 ? $00 : ($02))
paint: {
l_1:                    dex
smc:                    lda  #$00
                        bpl  l_1
                        rts
}
smc:    rts
.pseudopc $C000 {
dj_copy:
        jmp dj_copy
}""",
    }
)
REJECTED = [
    "x: .lohifill 2, i\n.label b = b",
    " .byte @v\n.var v = 5",
    ".if (false) { .byte @v }\n.var v = 5",
    " bne #*",
    " bne (*),y",
    ".var 5 = 6",
    ".pseudopc 5 { a: }\n{ x: nop }\n .word a.x",
    ".label a = 5;;\n\n{ x: nop }\n .word a.x",
    ".label a = 5 nop",
    ".pseudocommand p { nop }\n p 5 : 6",
    "a: b: { x: nop }\n .word a.x",
    " .lohifill 1, [1, 2]",
    " lda (5,x),y",
    ".define l { .var l = List() }\n.eval l.add(1)",
    ".function f() { *=$1000 }",
    ".function f() { !: }",
    ".function f() { @x: }",
    ") x: nop",
    " .encoding 5",
    " m()\n.macro m() { .byte v }\n.var v = 5\n .byte late\n.label late = 5",
    "a: nop\n.label b = b",
    ".eval a.b = 5\na: { b: nop }",
    '#if NOT\n "abc\n#endif',
    " .memblock late\n.label late = 5",
    "*=$1000 5\n nop",
    "#if A &\n#endif",
    "#if 1\n#endif",
    "#if A\n#endif A",
    "#if A\n#else A\n#endif",
    '#import GIVEN "twice.asm"',
    ".var true = 5",
    ".eval 5 = 6",
    ".pseudocommand p a : b { nop }\n p true ? 1 : 2",
    "b: nop\n .word b[0]",
    " .word b[0]\nb: nop",
    " .word b.x\nb: nop",
    ".if (true) ;",
    ".if (true) }",
    " lda",
    " rts 5",
    " sta #5",
    " lda.foo 5",
    " lda.imm",
    " lda.abs (5,x)",
    " lda.zp (5),y",
    " bne #5",
    " bne",
    " lda.zp #5",
    " lda.zp $5,y",
    " bne.abs *",
    " jmp.z 5",
    " stx $1234,y",
    " stx late,y\n.label late = 5",
    " lda ($123,x)",
    " lda (late,x)\n.label late = 5",
    " lda (5)",
    " lda (5,y)",
    " lda [5,x]",
    " lda 5,z",
    " lda asl a",
    " asl a",
    ' lda "a"',
    " LDA #5",
    " jam",
    " bne *+130",
    " bne *-127",
    " foo #5",
    " foo(5)",
    " lda foo",
    ".if (false) { lda foo }",
    ".macro m() { foo() }",
    ".function f() { .return foo() }",
    " .byte 1,",
    " .byte 1 .byte 2",
    " .byte true",
    ' .byte "a"',
    " .word null",
    ' .text "a", 5',
    " .fill 3",
    " .fill -1, 5",
    " .fill late, 5\n.label late = 5",
    " .fill 2, 1, 2",
    " .fill 2, [i+1]*2",
    " .align 0",
    "*=-1\n nop",
    '*=$1000, "a"\n nop',
    '*=$1000 virtual "a"\n nop',
    ".cpu _6502nope",
    '.encoding "ASCII"',
    ".foo",
    ".CPU _6502",
    "a : nop",
    "a: nop\na: nop",
    "a: nop\n.label a = 5",
    ".var a = 5\n.var a = 6",
    ".const a = 5\n.eval a = 6",
    ".label a = 5\n.eval a = 6",
    ".eval PI = 5",
    ".eval b = 5",
    ".const a",
    ".label a = b\n.label b = a",
    ".label a = true",
    " lda x\n.var x = 5",
    ".var q = 1\n{ lda q\n.var q = 2 }",
    ".byte 5++",
    ".var x = 1, y = 2",
    ".namespace n { a: nop }\n.namespace n { a: nop }",
    ".namespace n { }\n.byte n",
    "{ .namespace n { } }",
    "{ .function f() { } }",
    ".function f() { }\n.function f() { }",
    ".macro m() { }\n.macro m(a) { }",
    ".macro m(a) { }\n m()",
    ".macro m(a) { a: nop }\n m(1)",
    ".function f(a, a) { }",
    ".function f() { lda #5 }",
    ".function f() { .byte 5 }",
    ".function f() { .return }",
    ".pseudocommand p a { }\n p #1 : #2",
    ".pseudocommand p a { lda a+1 }\n p 5",
    ".pseudocommand p a { lda #a }\n p 5",
    ".pseudocommand p { }\n p()",
    ".return 5",
    ".define a { nop }",
    ".define a { .var b = 5 }",
    ".if (5) nop",
    ".if (late == 5) nop\n.label late = 5",
    ".if (true) lda #5 else lda #6",
    ".if 1 == 1 nop",
    ".for (var i = 0; i < 2; i++) ;",
    ".for (var i = 0; ; i++) nop",
    ".for (var i = 0; i < 2; i++) nop\n .byte i",
    ".while (late < 5) nop\n.label late = 5",
    " .text late > 5 ? 1 : 2\n.label late = 5",
    " bne !-",
    "{ !: }\n bne !-",
    " .word a[5].x\na: .for (var i = 0; i < 2; i++) { x: nop }",
    ".var l = List()\n .byte l[1]",
    "a: { }\n .byte a.b",
    ".var a = 5\n .byte a.b",
    "{ nop",
    " nop }",
    '.error "no"',
    "#endif",
    "#if A\n#else\n#else\n#endif",
    "#if A == 1\n#endif",
    "#if true\n#endif",
    "#foo",
    "#define",
    "#define A B",
    "#else",
    '#import "twice.asm" nop',
    ' .import foo "data.bin"',
    ' .import binary "missing.bin"',
    ' .import binary "data.bin", -1',
    ".zp nop",
    ".pseudopc 5 nop",
    ".pseudopc 1<<40 { nop\na: }",
    " \\",
    " 5",
    " (",
    " lda (5",
    ".function f() { m() }",
    ".function f() { .return\n5 }",
    ".return",
    '.text\n"a"',
    " .byte 1,\n2",
    ".var\na = 5",
    ".enum { }",
    ".enum { A, }",
    ".enum { A B }",
    ".define p .var p = 5",
    ".pseudocommand p a nop",
    ".pseudocommand p a b { nop }",
    ".if (false) { .var v = v }",
    ".if (false) { .byte v }\n.var v = 5",
    ".function f() { .var v = v }",
    " m()\n.macro m() { .byte v }\n.var v = 5",
    "a: nop\n.namespace a { }",
    "#if (A\n#endif",
    "#if A B\n#endif",
    "#import twice.asm",
    '#import "broken.asm"',
    ' .import binary "data.bin", 1, 2, 3',
    "/* open",
]


def _unescaped(lines):
    """The sources of ``lines``, one on each, whose line ends are written as escapes."""
    return [line.replace("\\n", "\n") for line in lines.strip("\n").split("\n")]


# What later passes evaluate again: the encoding at the end of the first is theirs up to the
# next .encoding, and what a variable holds must not change under them.
_LATE = """\
%s
.encoding "petscii_mixed"
.label late = 5"""
AGAIN = r"""
a: .for (var i = 0; i < 2; i++) { x: nop }\n .word a[late - 5].x
 .byte Hashtable().put(5, 7).get(late)
 .byte Hashtable().put(5, 7).containsKey(late) ? 1 : 2
.var v = 1\n.eval <v = 7\n .byte v, <v += $1ff, v
*=late\na: .lohifill 2, 'b' + i
*=late\n lda a:#'b'\n sta a
 lda x.hi\nx: .lohifill 2, late
 lda w[1].x\n.var k = 0\nw: .while (k < 2) { x: .eval k++ }
 .align late\na: .word a\n .byte late
*=late2\n.pseudopc 5 { nop }\na: .word a\n.label late2 = $1000
*=late2\n bne $1010\n.label late2 = $1000
 .print late > 4 && true
 .print late > 9 || false
 .print true && late > 4
 .print false || late > 4
 .word a[late - 5].x\na: .for (var i = 0; i < 2; i++) { x: nop }
 .word a[1].x\na: .for (var i = 0; i < 2; i++) { x: nop }
 .byte max(1, late), max(late, 1), CmdArgument(AT_ABSOLUTE, late).getType()
 .print List().add(1).get(late - 5)
 .print Hashtable().put(5, 7).get(late)
 .print Hashtable().put(5, 7).containsKey(late)
 .print 'a' == late
 .print "a" + late
 .print -late + ~late
 .print "abc".charAt(late - 5)
 .byte 'b'\n .byte 'b', late\n .byte 'b'
.if ('b' == 2) { lda late } else { nop }
.for (var i = 'b'; i < 'e'; i++) { .byte i, 'b'\n .byte late }
 m('b' + late, 'b')\n .byte 'c'\n.macro m(k, j) { .byte k, j, 'b'\n .byte j, 'b' }
.pseudopc 2 { .byte 'b'\n .byte late, 'b', *\n .fill 2, 'b' + * }
.pseudopc 'Z' { nop }\n .byte late
.pseudopc 'Z' { nop }
.namespace q { .byte 'b', late\n .byte 'b' }\n.zp { .byte 'b', late\n .byte 'b' }
.var q = 'b' + late * 0\n .byte q\n.label z = 'b' + late * 0\n .byte z
 .text late + "a"\n .align 16\na: nop\n .word a
*=late2\n .align 16\na: bne a\n .byte late > 4 && true ? 1 : 0\n.label late2 = $1001
.pseudopc late { nop }\na: .byte 'a' & a
.pseudopc $20 { .text "x" + late }\na: .byte 'a' & a
 .byte "abc".charAt(late - 4), (late).string().size(), late.number(), "abc".substring(late - 5, 2).size()
 .byte late < 6 || true ? 1 : 0"""
SOURCES.update(("again " + source, _LATE % source) for source in _unescaped(AGAIN))
_HELD = """\
.var held = List().add(1)
.const made = List().add(1)
%s
.label late = 5"""
HELD = r"""
 .byte held.get(0), late
 .byte made.get(0) + late
.const copy = held\n .byte copy.get(0) + late
.var copy = made\n .byte copy.get(0) + late
.eval held.lock()\n .byte held.get(0) + late
.eval held = held.lock()\n .byte held.get(0) + late
.if (held.size() == 1) { lda late }
.pseudopc held.get(0) { nop }\n .byte late
.pseudopc held.get(0) { nop }
 m(held, late)\n.macro m(a, b) { .byte b }
 m(held, 5)\n.macro m(a, b) { .byte a.get(0) + late }
 m(made, 5)\n.macro m(a, b) { .byte a.get(0) + late }
 m(held.get(0), 5)\n.macro m(a, b) { .byte a + late }
 m(5)\n.macro m(a) { .eval a = List().add(5)\n .byte a.get(0) + late }
 p #held.get(0) : #late\n.pseudocommand p a : b { lda a\n lda b }
 .byte f(held) + late\n.function f(a) { .return a.get(0) }
 .byte f(made) + late\n.function f(a) { .var k = a\n .return k.get(0) }
.for (var i = held.get(0), var j = late; i < 3; i++) lda late
.for (var i = 0; i < held.size(); i++) lda late
.errorif late == 6, "x" + held
.var h = Hashtable().put(0, 5)\n .byte h.get(0) + late
 .byte Hashtable().put(0, 5).containsKey(late)
 .byte Hashtable().put(5, 7).get(late), made.get(late - 5)"""
SOURCES.update(("held " + source, _HELD % source) for source in _unescaped(HELD))
LAYOUT = [
    ".namespace n { a: }\n{ x: nop }\n .word n.a",
    ".pseudopc 5 { a: }\n{ a: nop }\n .word a",
    ".pseudocommand p { nop }\n p 5",
    " .lohifill 2, i * 300",
    " .lohifill 1, 5000000000",
    "a: .lohifill 2, [i]\n .byte a.hi - a.lo",
    " lda (5)+y,x\n lda (5),x\n lda (5),Y\n lda (5),y\n.label y = 1",
    "a:\n\nb:\n{ x: nop }\n .word b.x",
    "a: nop\n{ x: nop }",
    "a: ;\n{ x: nop }",
    ".label a = 5; { x: nop }\n .word a.x",
    ".label a = 5;\n\n{ x: nop }\n .word a.x",
    " .memblock 5+1\n nop",
    "#if NOT\n don't ) ]\n#endif\n nop",
    "#if NOT\n .byte (1\n#endif\n nop\n nop",
    ".macro m() { .byte v }\n.namespace n { .macro m() { { .byte v } }\n m() }\n.var v = 5",
    ".namespace n { .macro m() { { .byte v } } }\n.var v = 5",
    ".label q = 1\n.function f() { .return 1 }\n.namespace n { .label q = 2\n"
    ".function f() { .return 2 }\n .byte q, @q, f(), @f() }",
    " lda #(5)\n lda #(5)+1",
    ".pseudocommand p a : b { .byte a.getValue(), b.getValue() }\n p (true ? 1 : 2) : 3",
    *(
        "#if %s\n .byte 1\n#elif GIVEN\n .byte 2\n#else\n .byte 3\n#endif" % condition
        for condition in (
            "GIVEN || NOT",
            "NOT || GIVEN",
            "GIVEN && NOT",
            "NOT && GIVEN",
            "GIVEN && GIVEN",
            "NOT||NOT",
            "!GIVEN",
            "!NOT && GIVEN",
            "NOT && NOT || GIVEN",
            "GIVEN || NOT && NOT",
            "(GIVEN || NOT) && NOT",
        )
    ),
    "#if NOT\n#if GIVEN\n .byte 1\n#elif GIVEN\n .byte 2\n#else\n .byte 3\n#endif\n#if NOT\n"
    " .byte 4\n#else\n .byte 5\n#endif\n .byte 6\n#endif\n .byte 7",
    "#if NOT\n .byte 1\n#elif NOT\n .byte 2\n#elif GIVEN\n .byte 3\n#elif GIVEN\n .byte 4\n#endif",
    " m()\n n()\n.macro m() { .eval v = 5 }\n.macro n() { .byte v }\n.var v = 6\n .byte v",
    ".for (var i = 0; i < 2; i++) { .const @x = i\n .byte x }",
    ".function\n\nf\n(a)\n{ .return 1 }\n .byte f(5)",
    ".macro\nm\n()\nnop\n m()",
    ".pseudocommand\np\na\n:\nb\n{ .byte 1 }\n p 5 : 6",
    ".pseudocommand nop { .byte 1 }\n :nop",
    ".namespace\nn\n{ nop }",
    ".define\nq,\nr\n{ .var q = 1\n.var r = 5 }\n .byte q, r",
    ".while\n(false)\nnop",
    ".enum\n{ A\n=\n5\n+ // five\n1, B }\n .byte A, B",
    ".filenamespace\nr\n nop",
    ".byte (5\n+1), [2\n+3]",
    ".if (true)\n\nnop\n\nelse\n\nnop",
    "a:\n:p 5\n.pseudocommand p a { b: nop }\n .word a.b",
    ".if (false) { .var v = 5\n.eval v = v + 1 }",
    ".macro m() { .byte v }\n.var v = 5\n m()",
    '.byte 1\n#if NOT\n#define A\n#import "missing.asm"\n#endif\n#if A\n.byte 2\n#endif',
    "*=late\na: bne a\n.label late = $1000",
]
SOURCES.update(("layout " + source, source) for source in LAYOUT)
SOURCES.update(("rejected " + source, source) for source in REJECTED)
UNSUPPORTED = {
    ".eval List().add(0 / 0).sort()": "sorting",
    '.define a {\n#import "twice.asm"\n}': "importing a source in a loop, macro or function",
    ".print CmdArgument(9, 1)": "argument type 9",
    '#importif "twice.asm"': "#importif without a condition",
    ".for (var i = 0; i < 2; i++) { @x: nop }": "a label defined by each of several scopes",
    ".pseudopc 'b' { .byte late }\n.encoding \"petscii_mixed\"\n"
    ".label late = 5": "a pseudo pc that moves",
    ".cpu _65c02\n bra *": ".cpu _65c02",
    ".print random()": "Function 'random'",
    '.var x = LoadBinary("data.bin")': "Function 'LoadBinary'",
    ".var l = List().add(1).shuffle()": "shuffle",
    ".segment Code": ".segment",
    " .importonce": ".importonce, use #importonce",
    "{ .filenamespace n }": ".filenamespace inside a block",
    ' .import text "latin.bin"': "latin.bin is not UTF-8",
    ".eval List().add(1).set(late, 2)\n.label late = 0": "changing a list or hashtable",
    ".print Vector(1, 2, 3)": "Function 'Vector'",
    ".struct P { x, y }": ".struct",
    '.macro m() {\n#import "twice.asm"\n}': "importing a source in a loop, macro or function",
    ' .text "Ł"': "character",
    ".var a = late\n.eval a++\n.label late = 5": "updating a variable",
    '.const l = List().add("b", "a").sort()': "sorting",
    '.import source "twice" + ".asm"': ".import source of an expression",
}
