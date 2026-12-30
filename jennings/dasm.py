"""DASM-style assembler for the syntax of the GoatTracker playroutine sources: docs/dasm.md.

:func:`parse` gives a source as a tree whose conditions are undecided, :func:`assemble` lays a
tree out in passes until its labels settle.
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from deity_informant_6502.isa import MODE_LEN, OPCODES

from jennings.assembler import encoding
from jennings.ca65.expressions import BINARY, UNARY, group, split

__all__ = [
    "DasmError",
    "Node",
    "Program",
    "Scope",
    "assemble",
    "main",
    "names",
    "parse",
    "referenced",
    "walk",
]

_TOKEN = re.compile(r"\$[\da-fA-F]+|%[01]+|\d+|\.?[A-Za-z_][\w.]*|[=!<>]=|&&|\|\||<<|>>|\S")
_NAME = re.compile(r"[A-Za-z_]\w*")
_PRECEDENCE = {
    op: level
    for level, ops in enumerate("||;&&;|;^;&;== !=;< > <= >=;<< >>;+ -;* / %".split(";"))
    for op in ops.split()
}
_CA65_NAMES = {"==": "=", "!=": "<>", "%": ".mod"}
_BINARY = {op: BINARY[_CA65_NAMES.get(op, op)] for op in _PRECEDENCE}
_PREFIX = frozenset("<>-!")
_RADIX = {"$": 16, "%": 2}
_DATA = {"byte": 1, "dc.b": 1, "dc.w": 2}
_FILL = {"ds.b": 1, "ds.w": 2}
_ENCODING = encoding([OPCODES[op] for op in range(256)])
_MODES = {mode: (mode,) for mode in MODE_LEN} | {
    "mem": ("zp", "abs"),
    "memx": ("zpx", "absx"),
    "memy": ("zpy", "absy"),
}
#: (mnemonic, mode of the source) -> opcodes of its shortest and longest form.
_FORMS = {
    (mnemonic, mode): (ops[0], ops[-1])
    for mnemonic in {mnemonic for mnemonic, _ in _ENCODING}
    for mode, forms in _MODES.items()
    if (ops := [_ENCODING[mnemonic, form] for form in forms if (mnemonic, form) in _ENCODING])
}
#: The index register these mnemonics take in place of the one they are written with.
_INDEX = {("LDY", "y"): "x", ("STY", "y"): "x", ("LDX", "x"): "y"}
#: Where the nodes of each kind but ``data`` hold expressions.
_NONE = slice(0)
_TREES = {"if": slice(1, 2), "equ": slice(2, 3), "org": slice(1, 2), "fill": slice(1, 3)}
_TREES["op"] = slice(3, 4)
_PASSES = 8


class DasmError(ValueError):
    """An error of the source, or syntax this front end does not cover."""


class Node(tuple):
    """A statement: ``(kind, ...)``, equal to any other node of the same contents, and the
    source ``line`` it is on."""

    line = None

    def __new__(cls, parts, line=None):
        node = super().__new__(cls, parts)
        node.line = line
        return node


@dataclass(frozen=True)
class Program:
    """Assembled code: the bytes from its lowest address ``origin``, the addresses of its
    ``labels``, the values of its ``equates`` (those known), the addresses of its
    ``instructions`` in source order and ``data``, ``{label: (address, length)}`` of the data
    directives right after each label."""

    origin: int
    code: bytes
    labels: dict
    equates: dict
    instructions: tuple
    data: dict


def _atom(toks, i):
    tok = toks[i] if i < len(toks) else ""
    if tok in _PREFIX:
        tree, i = _atom(toks, i + 1)
        return (tok, tree), i
    if tok == "(":
        tree, i = _binary(toks, i + 1)
        if toks[i : i + 1] != [")"]:
            raise ValueError("missing )")
        return tree, i + 1
    if tok.upper() == ".DEFINED":
        inner, end = group(toks[i + 1 :] or [""], 0)
        if len(inner) != 1 or not _NAME.fullmatch(inner[0]):
            raise ValueError("expected .DEFINED(name)")
        return (".DEFINED", inner[0]), i + 1 + end
    if tok[1:] and tok[0] in _RADIX:
        return int(tok[1:], _RADIX[tok[0]]), i + 1
    if tok.isdecimal():
        return int(tok), i + 1
    if _NAME.fullmatch(tok):
        return tok, i + 1
    raise ValueError(f"expected an operand, not {tok or 'the end'}")


def _binary(toks, i, level=0):
    """``(tree, end)`` of the longest expression of ``toks`` from ``i``."""
    left, i = _atom(toks, i)
    while i < len(toks) and _PRECEDENCE.get(toks[i], -1) >= level:
        op = toks[i]
        right, i = _binary(toks, i + 1, _PRECEDENCE[op] + 1)
        left = (op, left, right)
    return left, i


def _expression(toks):
    tree, end = _binary(toks, 0)
    if end < len(toks):
        raise ValueError(f"unexpected {toks[end]}")
    return tree


def _inside(toks):
    """The tokens of ``toks`` inside parentheses around all of it, else None."""
    if toks[:1] == ["("]:
        inner, end = group(toks, 0)
        if end == len(toks):
            return inner
    return None


def _operand(mnemonic, toks):
    """``(mode, tree)`` of an operand; modes ``mem*`` leave zero page or absolute open, and a
    ``<`` before all of their address takes no part of it away."""
    if not toks or ((mnemonic, "acc") in _FORMS and [t.lower() for t in toks] == ["a"]):
        return ("acc" if (mnemonic, "acc") in _FORMS else "impl"), None
    if toks[0] == "#":
        return "imm", _expression(toks[1:])
    if (mnemonic, "rel") in _FORMS:
        return "rel", _expression(toks)
    address, *index = split(toks)
    index = ",".join("".join(part).lower() for part in index)
    inner = _inside(address)
    if inner is not None:
        base, *inner_index = split(inner)
        if index == "y" and not inner_index:
            return "indy", _expression(base)
        if not index and [[t.lower() for t in part] for part in inner_index] == [["x"]]:
            return "indx", _expression(base)
        if not index and (mnemonic, "ind") in _FORMS:
            return "ind", _expression(inner)
    if index not in ("", "x", "y"):
        raise ValueError(f"unexpected ,{index}")
    tree = _expression(address)
    if isinstance(tree, tuple) and tree[0] == "<" and len(tree) == 2:
        tree = tree[1]
    return "mem" + _INDEX.get((mnemonic, index), index), tree


def _statement(toks):
    """The node of one statement, None for one without effect."""
    word, rest = toks[0].lower().removeprefix("."), toks[1:]
    if rest[:1] == ["="] and _NAME.fullmatch(toks[0]):
        return "equ", toks[0], _expression(rest[1:])
    if [word, *rest] == ["processor", "6502"]:
        return None
    if word == "org":
        return "org", _expression(rest)
    if [word, *rest] == ["err"]:
        return ("err",)
    if word in _DATA:
        inner = _inside(rest)
        items = split(rest if inner is None else inner)
        return "data", tuple(map(_expression, items)), _DATA[word]
    if word in _FILL:
        size, fill, *more = [*map(_expression, split(rest)), 0]
        if more[1:]:
            raise ValueError("too many operands")
        return "fill", size, fill, _FILL[word]
    mnemonic = toks[0].upper()
    if not any((mnemonic, mode) in _FORMS for mode in _MODES):
        raise ValueError(f"unknown statement {toks[0]}")
    mode, tree = _operand(mnemonic, rest)
    if (mnemonic, mode) not in _FORMS:
        raise ValueError(f"{mnemonic} has no such addressing mode")
    return "op", mnemonic, mode, tree


def _line(raw):
    """The nodes of one source line; ``if``, ``else`` and ``endif`` are still markers."""
    toks = _TOKEN.findall(raw.split(";", 1)[0])
    while toks and _NAME.fullmatch(toks[0]):
        colon = toks[1:2] == [":"]
        if not colon and (raw[0].isspace() or toks[1:2] == ["="]):
            break
        yield "label", toks[0]
        toks = toks[1 + colon :]
        raw = " "
    while toks:
        word = toks[0].lower().removeprefix(".")
        if word == "if":
            tree, end = _binary(toks, 1)
            yield word, tree
        elif word in ("else", "endif"):
            end = 1
            yield (word,)
        else:
            closers = (i for i, tok in enumerate(toks) if tok.lower() in (".else", ".endif"))
            end = next(closers, len(toks))
            node = _statement(toks[:end])
            if node:
                yield node
        toks = toks[end:]


def _lines(text):
    for number, raw in enumerate(text.replace("\r", "").split("\n"), 1):
        try:
            nodes = list(_line(raw))
        except ValueError as error:
            raise DasmError(f"line {number}: {error}") from None
        for node in nodes:
            yield Node(node, number)


def _block(stream, opener=None):
    """``(nodes, closer)`` of ``stream`` up to the ``else`` or ``endif`` closing ``opener``."""
    nodes = []
    for node in stream:
        if node[0] == "if":
            then, closer = _block(stream, node)
            other = ()
            if closer[0] == "else":
                other, closer = _block(stream, node)
                if closer[0] == "else":
                    raise DasmError(f"line {closer.line}: second else")
            nodes.append(Node((*node, then, other), node.line))
        elif node[0] in ("else", "endif"):
            if opener is None:
                raise DasmError(f"line {node.line}: {node[0]} without if")
            return tuple(nodes), node
        else:
            nodes.append(node)
    if opener is not None:
        raise DasmError(f"line {opener.line}: if without endif")
    return tuple(nodes), None


def parse(text):
    """The :class:`Node` tree of source ``text``, both sides of every condition in it."""
    return _block(_lines(text))[0]


def walk(nodes):
    """Every node of a tree in source order, with those of both sides of its conditions."""
    for node in nodes:
        yield node
        if node[0] == "if":
            yield from walk(node[2])
            yield from walk(node[3])


def names(tree):
    """The symbol names in an expression."""
    if isinstance(tree, str):
        yield tree
    elif isinstance(tree, tuple):
        for part in tree[1:]:
            yield from names(part)


def referenced(nodes):
    """The set of symbol names the expressions of a tree mention."""
    return {
        name
        for node in walk(nodes)
        for tree in (node[1] if node[0] == "data" else node[_TREES.get(node[0], _NONE)])
        for name in names(tree)
    }


class Scope:
    """What names stand for: the values of symbols ``sym``, the expressions of equates ``equ``
    and the names ``passed`` so far, which are ``.DEFINED``."""

    __slots__ = ("sym", "equ", "passed")

    def __init__(self, sym=None, equ=None, passed=None):
        self.sym = {} if sym is None else sym
        self.equ = {} if equ is None else equ
        self.passed = set() if passed is None else passed

    def value(self, tree, seen=()):
        """The value of expression ``tree``, None while a symbol it needs is unknown."""
        if isinstance(tree, int):
            return tree
        if isinstance(tree, str):
            if tree in self.sym:
                return self.sym[tree]
            if tree in self.equ and tree not in seen:
                return self.value(self.equ[tree], (*seen, tree))
            return None
        op = tree[0]
        if op == ".DEFINED":
            return int(tree[1] in self.passed)
        a = self.value(tree[1], seen)
        if len(tree) == 2:
            return None if a is None else int(UNARY[op](a))
        if op in ("&&", "||"):
            stop = op == "||"
            if a is not None and bool(a) == stop:
                return int(stop)
            b = self.value(tree[2], seen)
            if b is not None and bool(b) == stop:
                return int(stop)
            return None if a is None or b is None else int(not stop)
        b = self.value(tree[2], seen)
        return None if a is None or b is None else int(_BINARY[op](a, b))

    def unknowns(self, tree, seen=()):
        """The unknown symbols expression ``tree`` depends on, through its equates."""
        if isinstance(tree, str):
            if tree in self.sym:
                return []
            if tree in self.equ and tree not in seen:
                return self.unknowns(self.equ[tree], (*seen, tree))
            return [tree]
        if isinstance(tree, int) or tree[0] == ".DEFINED":
            return []
        return [name for part in tree[1:] for name in self.unknowns(part, seen)]


class _Pass:
    """One layout of a tree from the labels and equates of the pass before; ``fault`` is its
    first error, which counts only once they have settled."""

    def __init__(self, tree, origin, symbols, labels, equates):
        self.scope = Scope(symbols | labels, dict(equates), set(symbols))
        self.pc, self.chunks, self.fault = origin, [], None
        self.labels, self.instructions, self.data = {}, [], {}
        head = None
        for node in self.taken(tree):
            kind = node[0]
            if kind == "label":
                head = node[1]
                if head in self.labels:
                    self.fail(node, f"duplicate label {head}")
                self.labels[head] = self.scope.sym[head] = self.pc
                self.scope.passed.add(head)
                self.data[head] = (self.pc, 0)
                continue
            if kind in ("data", "fill"):
                chunk = self.stored(node)
                if head:
                    self.data[head] = (self.data[head][0], self.data[head][1] + len(chunk))
            else:
                head, chunk = None, b""
                if kind == "op":
                    self.instructions.append(self.pc)
                    chunk = self.instruction(node)
                elif kind == "equ":
                    self.scope.equ[node[1]] = node[2]
                    self.scope.sym.pop(node[1], None)
                    self.scope.passed.add(node[1])
                elif kind == "org":
                    self.org(node)
                else:
                    self.fail(node, "err")
            if self.pc + len(chunk) > 0x10000:
                self.fail(node, "code runs past $FFFF")
            if chunk:
                self.chunks.append((self.pc, chunk))
                self.pc += len(chunk)

    def image(self):
        """``(origin, code)`` from the lowest address to the highest, zeros between."""
        if not self.chunks:
            return self.pc, b""
        origin = min(pc for pc, _ in self.chunks)
        code = bytearray(max(pc + len(chunk) for pc, chunk in self.chunks) - origin)
        for pc, chunk in self.chunks:
            code[pc - origin : pc - origin + len(chunk)] = chunk
        return origin, bytes(code)

    def fail(self, node, message):
        line = getattr(node, "line", None)
        self.fault = self.fault or (f"line {line}: {message}" if line else message)

    def value(self, node, tree):
        """The value of ``tree``, None with a fault while it has none."""
        try:
            value = self.scope.value(tree)
        except (ArithmeticError, ValueError) as error:
            self.fail(node, error)
            return None
        if value is None:
            self.fail(node, "unknown " + ", ".join(self.scope.unknowns(tree)))
        return value

    def taken(self, nodes):
        for node in nodes:
            if node[0] != "if":
                yield node
            elif (value := self.value(node, node[1])) is not None:
                yield from self.taken(node[2] if value else node[3])

    def encoded(self, node, value, width):
        """``value`` as ``width`` bytes, low byte first."""
        limit = 1 << 8 * width
        if value is not None and not -limit // 2 <= value < limit:
            self.fail(node, f"{value} does not fit {width} byte{'s'[: width - 1]}")
        return ((value or 0) % limit).to_bytes(width, "little")

    def stored(self, node):
        if node[0] == "data":
            return b"".join(self.encoded(node, self.value(node, t), node[2]) for t in node[1])
        size = self.value(node, node[1]) or 0
        if not 0 <= size * node[3] <= 0x10000:
            self.fail(node, f"cannot store {size}")
            size = 0
        return self.encoded(node, self.value(node, node[2]), node[3]) * size

    def org(self, node):
        target = self.value(node, node[1])
        if target is not None and not 0 <= target <= 0x10000:
            self.fail(node, f"cannot set the origin to {target}")
        elif target is not None:
            self.pc = target

    def instruction(self, node):
        _, mnemonic, mode, tree = node
        short, long = _FORMS[mnemonic, mode]
        if tree is None:
            return bytes((short,))
        value = self.value(node, tree)
        op = short if value is not None and 0 <= value < 0x100 else long
        if mode == "rel" and value is not None:
            value -= self.pc + 2
            if not -128 <= value < 128:
                self.fail(node, f"branch out of range by {max(value - 127, -128 - value)}")
                value = 0
        return bytes((op,)) + self.encoded(node, value, MODE_LEN[OPCODES[op][1]] - 1)


def assemble(source, symbols=None, origin=0):
    """The :class:`Program` of ``source``, a text or the tree :func:`parse` gives of one, with
    the values of ``symbols`` it leaves open. ``origin`` is where code before any ``org`` goes. An
    equate of the source goes over a symbol."""
    tree = parse(source) if isinstance(source, str) else source
    labels, equates = {}, {}
    for _ in range(_PASSES):
        found = _Pass(tree, origin, dict(symbols or {}), labels, equates)
        if (found.labels, found.scope.equ) == (labels, equates):
            break
        labels, equates = found.labels, found.scope.equ
    else:
        raise DasmError("labels do not settle")
    if found.fault:
        raise DasmError(found.fault)
    values = {name: found.scope.value(name) for name in equates}
    return Program(
        *found.image(),
        labels,
        {name: value for name, value in values.items() if value is not None},
        tuple(found.instructions),
        found.data,
    )


def _define(text):
    name, _, value = text.partition("=")
    return name, Scope().value(_expression(_TOKEN.findall(value or "1")))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jennings-dasm", description=assemble.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-D", action="append", default=[], type=_define, metavar="NAME=VALUE")
    parser.add_argument("-f", choices="13", default="1", help="1: origin first, 3: code alone")
    parser.add_argument("-o", type=Path, default="a.out")
    args = parser.parse_args(argv)
    try:
        program = assemble(args.source.read_text(encoding="latin-1"), dict(args.D))
    except (DasmError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    origin = program.origin.to_bytes(2, "little") if args.f == "1" else b""
    args.o.write_bytes(origin + program.code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
