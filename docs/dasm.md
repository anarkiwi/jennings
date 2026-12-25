# DASM-style assembler

`jennings.dasm` assembles the syntax the playroutine sources of GoatTracker 1 and 2 are
written in: the part of [DASM](https://dasm-assembler.github.io/)'s they use, and the
`.IF`/`.BYTE` directives of the assembler inside GoatTracker 2's relocator. It is not all of
DASM; anything else is an error.

## Use

```python
from jennings.dasm import assemble, parse, referenced

program = assemble(text, {"NUMCHANNELS": 3}, origin=0x1000)
program.origin, program.code   # lowest address, bytes up to the highest
program.labels                 # {label: address}
program.equates                # {name: value} of the equates whose value is known
program.instructions           # address of each instruction, in source order
program.data                   # {label: (address, length)} of the data right after a label

tree = parse(text)             # both sides of every condition
referenced(tree)               # the names its expressions mention
assemble(tree, symbols)        # the same as for the text
```

`symbols` gives the values the source leaves open; an equate of the source goes over a symbol
of its name. `origin` is for code before any `org`. Errors raise
`DasmError("line N: message")`, a `ValueError`.

```
jennings-dasm [-D NAME=VALUE]... [-f 1|3] [-o OUT] SOURCE
python -m jennings.dasm ...
```

`-f1`, the default, writes the origin before the code and `-f3` the code alone, to `a.out`
without `-o`, as `dasm` does.

## Syntax

| | |
|---|---|
| Lines | a name in the first column is a label, with or without a colon; `name:` is one in any column; `;` starts a comment |
| Equates | `name = expression`, in the first column or not |
| Conditions | `.IF expression`, `.ELSE`, `.ENDIF` and `if`, `else`, `endif`, nested, on lines of their own or with statements between them on one line; `err` is an error where it is reached |
| Directives | `processor 6502`; `org`, `.ORG`; `.BYTE` and `dc.b`, `dc.w` with a list, which parentheses may enclose; `ds.b` and `ds.w` with a size and a fill value |
| Expressions | `$` hexadecimal, `%` binary and decimal numbers, names, `.DEFINED(name)`, parentheses, prefix `<` `>` `-` `!`, and by rising precedence `\|\|`, `&&`, `\|`, `^`, `&`, `==` `!=`, `<` `>` `<=` `>=`, `<<` `>>`, `+` `-`, `*` `/` `%` |
| Instructions | the documented and undocumented mnemonics in either case; `ldy a,y`, `sty a,y` and `ldx a,x`, which the 6502 has not, take the index register it has |

## Layout

Passes repeat until the labels and equates settle. An operand is zero page where the
instruction has the form and its value is known to be below `$100`, else absolute. A `<`
before a whole address operand (`sta <ghost,x`) does not shorten it: an address from `$100`
up stays absolute, as in the players GoatTracker 2 packs. Everywhere else `<` is the low byte.
`.DEFINED` is true of a symbol given and of a label or equate the pass has gone by. `&&` and
`||` need no more than the side that decides them. A value that does not fit is an error,
negative ones down to `-$80` and `-$8000` fit.

## Tree

A tree is a tuple of `Node`s, tuples that also have the `line` they are on, which equality
leaves out. `walk(tree)` gives every node, those inside conditions too.

| Node | |
|---|---|
| `("label", name)`, `("equ", name, expression)`, `("org", expression)`, `("err",)` | |
| `("if", expression, then, else)` | two trees, the second empty without an `.ELSE` |
| `("data", expressions, width)`, `("fill", size, value, width)` | `width` in bytes |
| `("op", mnemonic, mode, expression)` | `mode` is `cloudchaymber.isa`'s; `mem`, `memx`, `memy` for zero page or absolute; no expression is `None` |

An expression is an `int`, a name, `(prefix, a)`, `(operator, a, b)` or `(".DEFINED", name)`.
`names(expression)` gives its names. `Scope(sym, equ, passed)` holds what names stand for:
`value(expression)` is `None` while a name it needs is unknown and `unknowns(expression)`
lists those names, so a caller can walk a tree and decide its conditions itself.
