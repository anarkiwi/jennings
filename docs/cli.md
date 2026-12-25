# Command line

`jennings` (or `python -m jennings`) dumps, searches, assembles and runs 6502 images
without writing a script. Full ACME sources go to `jennings-acme` ([acme.md](acme.md)),
Kick Assembler ones to `jennings-kickass` ([kickass.md](kickass.md)) and DASM-style ones to
`jennings-dasm` ([dasm.md](dasm.md)).
Listings, cross-references, disassembly at search matches and ACME source from an image are
[dejennings](https://github.com/anarkiwi/dejennings)'.

```
jennings {hex,find,run,info} IMAGE [options]
jennings asm "STATEMENTS" [--org ADDR] [-o OUT]
```

## Images

`IMAGE` is `PATH[@ADDR]`: the file's raw bytes loaded at `ADDR` (`--base ADDR` when there
is no `@ADDR`, else address 0). A container format with a header is unwrapped by the caller
first. `--overlay PATH[@ADDR]` (repeatable) loads more files on top, e.g. a RAM dump over a
ROM. Commands default to the loaded spans.

## Addresses, ranges and labels

An address is hex (`c000`, `$c000`, `0xc000`), a label, or `label+hex`/`label-hex`.
A `RANGE` is `LO:HI` or `LO-HI` (half-open), `LO+N` (N bytes, N decimal) or a bare `LO`
(`-n` units). Use `:` when a bound needs arithmetic
(`INIT+4:INIT+20`).

Labels come from `--labels FILE` (repeatable; each line an ACME symbol list entry, an
ld65 `-Ln` entry `al C:1234 .name` or `al 1234 name`, or `name = $1234` /
`name=0x1234`) and `-D NAME=ADDR`. Later sources win. A machine's register names are a
label file the caller supplies.

## hex

```
$ jennings hex seq.bin@1000 12e5+20
12E5  06 04 F3 12 F7 12 FA 12 FC 12 FF 12 01 13 00 00  ................
12F5  01 FF 02 03                                      ....
```

`-w` bytes per row; the text column shows printable ASCII.

## find

```
$ jennings find seq.bin@1000 "8d ?? b4"
1050
```

Hex bytes with `??` wildcards (spaces optional), or `--text STRING`.

## run

```
$ jennings run seq.bin@1000 -D INIT=1000 -D PLAY=1003 --init --play 1000
INIT $1000  525 cycles  A=0F X=03 Y=06 SP=FF P=31
PLAY $1003 x1000  678870 cycles (min 570 max 2619)  A=00 X=FF Y=06 SP=FF P=B1
changed 00E2:00E6  B3 08 18 9C
...
```

Calls the `INIT` label with `--init [A]` (A default 0), each
`--call ADDR[:A[:X[:Y]]]` in order, then `PLAY` `--play N` times (with a progress bar),
each to its `RTS` within `--max-cycles` (`(budget)` if it ran out). Then lists memory that
changed as `LO:HI` ranges; `--dump RANGE` hex dumps after the run. A per-instruction trace is
`dejennings trace`.

## info

```
$ jennings info tests/fixtures/sequencer/sequencer.bin@1000
span    1000:138A  (906 bytes)
```

Spans and, when loaded, the `$FFFA`-`$FFFF` vectors.

## asm

```
$ jennings asm "loop: INC $0300; JMP loop" --org c000 -o loop.bin
C000  EE 00 03 4C 00 C0
loop = $C000
```

`;`-separated statements (`Assembler.assemble_program`); `-o` writes the raw bytes.
