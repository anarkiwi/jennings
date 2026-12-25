# Kick Assembler compatible assembler

`jennings.kickass` assembles [Kick Assembler](https://theweb.dk/KickAssembler/) 5 sources
for the NMOS 6502/6510 to the same `.prg`, byte for byte, without Java. Behaviour the
manual leaves open follows Kick Assembler 5.25.

## Use

```python
from jennings.kickass import Kick, assemble

data, symbols = assemble(open("prog.asm").read(), "prog.asm")   # .prg bytes, {label: value}

kick = Kick(text, "src/prog.asm", libdirs=["lib"], defines=["DEBUG"], variables={"n": "5"}).run()
kick.output()        # .prg bytes
kick.image()         # (start address, bytes) without the load address
kick.symbols()       # {"outer.inner": value} of the labels
kick.symbol_file()   # the -symbolfile text
kick.printed         # what .print wrote
kick.passes
```

The second argument names the source in messages and is where its imports are looked for
first, then the working directory, then `libdirs`. Errors raise
`KickError("name:line: message")`.

```
jennings-kickass [-o OUT] [-libdir DIR]... [-define NAME]... [-symbolfile] [-binfile] SOURCE [:name=value]...
python -m jennings.kickass ...
```

The options are Kick Assembler's: `-binfile` leaves out the load address, `-symbolfile`
writes `SOURCE.sym`, `:name=value` fills `cmdLineVars`. The output is `SOURCE.prg` without
`-o`.

## Supported

| | |
|---|---|
| Instructions | documented and undocumented mnemonics with Kick Assembler's aliases (`_6502`, `_6502NoIllegals`), size suffixes (`.z .zp .a .abs .im .imm .zx .zpx .zy .zpy .izx .izpx .izy .izpy .ax .absx .ay .absy .i .ind .r .rel`), argument labels `lda x:#0` |
| Labels and scopes | labels, `@` root names, multi labels `!name:` with `!name-`/`!name+`, scopes and their fields (`outer.inner`, `loop[2].x`, `macrocall.x`), `.namespace`, `.filenamespace`, `.zp` |
| Memory | `*=`/`.pc =` with name and `virtual`, `.memblock`, `.align`, `.pseudopc` |
| Data | `.byte .word .dword .text` and their short forms, `.fill`, `.fillword`, `.lohifill`, `.encoding` (`ascii`, `petscii_*`, `screencode_*`), `.import binary`/`c64`/`text`/`source` |
| Script | `.var .const .label .eval .enum .define`, `.if`/`else`, `.for`, `.while`, `.function`, `.macro`, `.pseudocommand`, `.print`, `.printnow`, `.error`, `.errorif`, `BasicUpstart`, `BasicUpstart2` |
| Values | numbers (doubles), booleans, chars, strings, `null`, `List`, `Hashtable`, `CmdArgument` and their methods, the math functions, opcode and colour constants, `cmdLineVars` |
| Preprocessor | `#import #importif #importonce #define #undef #if #elif #else #endif` |

`.break` and `.watch` are read and have no effect.

## Rejected

These raise `KickError("... Unsupported: ...")` instead of assembling differently:

- `.cpu` other than the two above (65C02, DTV, 65CE02 …), `.segment*`, `.file`, `.disk`,
  `.modify`, `.filemodify`, `.plugin`, `.struct`, `.assert`, `.asserterror`, `.importonce`;
- the functions `random`, `createFile` and `Load*`, vectors and matrices, `shuffle`, and `sort` of
  anything but numbers;
- importing a source in a loop, macro or function, or by a computed name; sources that are
  not UTF-8;
- characters that have no code of one byte;
- updating a variable or a list by a value that is not resolved in the first pass, an `@` label
  defined several times, and labels whose address would differ between passes.

## Semantics

- **Passes.** The source is parsed once into closures, and names are resolved there: a name
  nobody declares is an error in code that never runs, too. A pass runs the closures; labels
  keep their values for the next one. Assembly ends with the first pass that met no
  unresolved value, and fails if a pass resolves nothing new.
- **Operand sizes.** A value unknown when first read takes the absolute mode in every pass,
  unless it leads with a label declared in `.zp { }`.
- **First pass values.** Conditions, loops and the counts of fills must be known in the first
  pass.
- **Encoding.** A char is a number in the encoding current when it is evaluated.
- **Math functions** are the C library's: a result can differ from Java's in the last of its
  16 or 17 digits, which shows if it is printed or lies next to the integer it is cut to.
- **Lists.** An unlocked list or hashtable of a variable can't be used in an expression that
  needs another pass; `.lock()` or `.define` makes it usable.

## Differential testing against Kick Assembler

`tools/kickass_oracle.py` assembles sources with both `KickAss.jar` and `jennings.kickass`
and compares the `.prg`, the labels, the printed lines and the rejections:

```bash
export KICKASS_JAR=/path/to/KickAss.jar         # default build/KickAss.jar
python tools/kickass_oracle.py SOURCE... [--cases] [--fuzz 1000 --seed 0] [--keep DIR]
python tools/kickass_oracle.py --record         # tests/fixtures/kickass.json from the test cases
```

It needs a JDK (`--java` or `KICKASS_JAVA` names another command to run it); one JVM
assembles a batch of sources. `--fuzz` adds random programs, a third of them damaged.
Sources jennings calls unsupported are left out unless `--unsupported` is given.
`tests/test_kickass.py` checks the recorded results without Java;
`tests/test_kickass_oracle.py` runs the jar `KICKASS_JAR` names, as the CI `kickass` job
does with a download pinned by its hash. The jar is not part of this repository.
