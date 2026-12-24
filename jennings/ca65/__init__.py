"""ca65 source front end with in-process segment linking for Jennings."""

from collections import ChainMap, defaultdict
from pathlib import Path
from cloudchaymber.isa import ILLEGAL_OPCODES, MODE_TOKEN, OPCODES
from tqdm import tqdm
from jennings.assembler import encoding

from .expressions import expression, group, reference, resolve, split, tokens
from .linker import Segment, align, link, parse_config

_OPS = encoding([(mn, MODE_TOKEN[mode]) for mn, mode in map(OPCODES.__getitem__, range(256))])
_SIZES = {
    ".byte": 1,
    ".word": 2,
    ".addr": 2,
    ".faraddr": 3,
    ".dword": 4,
    ".dbyt": 2,
    ".lobytes": 1,
    ".hibytes": 1,
}
_FUNCTIONS = {".concat", ".ident", ".defined", ".blank", ".xmatch", ".strlen"}
_IF = {".if", ".ifdef", ".ifndef"}


def _lines(path):
    lines = []
    continued = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = tokens(line)
        if parts and parts[-1] == "\\":
            continued.extend(parts[:-1])
            continue
        if parts or continued:
            lines.append((path, line_no, continued + parts))
            continued = []
    if continued:
        raise ValueError(f"{path}: unfinished continuation")
    return lines


def _body(lines, index, directive):
    depth = 1
    for end in range(index, len(lines)):
        first = lines[end][2][0].lower()
        if first == directive:
            depth += 1
        elif first in ((".endmacro",) if directive == ".macro" else (".endrepeat", ".endrep")):
            depth -= 1
        if depth == 0:
            return lines[index:end], end + 1
    raise ValueError(f"unterminated {directive}")


def _substitute(items, bindings):
    return [value for item in items for value in bindings.get(item, (item,))]


def _parameters(names, arguments):
    expected = [n for n in names if n != ","]
    values = list(split(arguments)) if arguments else []
    if len(values) > len(expected):
        raise ValueError("excess arguments")
    return dict(zip(expected, values + [[]] * (len(expected) - len(values))))


def _inline_arguments(names, items, i):
    """Define-style arguments are token runs separated by commas."""
    values = {}
    for name in names:
        if name == ",":
            if i >= len(items) or items[i] != ",":
                raise ValueError("missing macro argument")
            i += 1
        else:
            start = i
            while i < len(items) and items[i] != ",":
                i += 1
            values[name] = items[start:i]
    return values, i


def _literal(token):
    if len(token) < 2 or not token.startswith('"') or not token.endswith('"'):
        raise ValueError(f"expected string, got {token}")
    return token[1:-1]


def _address(op, args):
    if not args:
        return ("imp" if (op, "imp") in _OPS else "acc"), []
    if args[0] == "#":
        return "imm", args[1:]
    if (op, "rel") in _OPS:
        return "rel", args
    if len(args) == 1 and args[0].upper() == "A":
        return "acc", []
    if args[0] in ("[", "("):
        closing = "]" if args[0] == "[" else ")"
        if args[-1] == closing:
            if len(args) > 3 and args[-3] == "," and args[-2].upper() == "X":
                return "inx", args[1:-3]
            return "ind", args[1:-1]
        if args[-3:-1] == [closing, ","] and args[-1].upper() == "Y":
            return "iny", args[1:-3]
        raise ValueError("invalid indirect address")
    if args[-2:-1] == [","]:
        return {"X": "abx", "Y": "aby"}[args[-1].upper()], args[:-2]
    return "abs", args


class Unit:
    """One assembly translation unit. Constants are private unless exported."""

    def __init__(self, segments, exports, defines, includes, cpu):
        self.segments = segments
        self.segment = segments["CODE"]
        self.exports = exports
        self.symbols = ChainMap(dict(defines))
        self.symbols[".cpu"] = int(cpu == "6502X")
        self.direct = set()
        self.includes = includes
        self.macros = {}
        self.definitions = {}
        self.anchor = ""
        self.anonymous = 0
        self.expansion = 0
        self.procedures = []
        self.declaration = None
        self.origin = None
        self.where = ""
        self.path = None
        self.charmap = bytearray(range(256))
        self.charmap[65:91] = range(193, 219)
        self.charmap[97:123] = range(65, 91)
        self.charmap[10], self.charmap[13] = 13, 10

    def pc(self):
        if self.origin is not None:
            return self.origin + len(self.segment.data)
        return self.segment.pc()

    def expr(self, items):
        def rename(item):
            if item.startswith("::"):
                return item[2:]
            if self.declaration and (field := self.declaration[1] + "::" + item) in self.symbols:
                return field
            if item.startswith("@"):
                return self.anchor + item
            if item.startswith(":+"):
                return f":{self.anonymous+len(item)-1}"
            if item.startswith(":-"):
                return f":{self.anonymous-len(item)+2}"
            if item.startswith("'"):
                return str(self.charmap[ord(item[1])])
            return item

        return expression([rename(x) for x in items], self.symbols, self.pc())

    def const(self, items):
        return resolve(self.expr(items))

    def find(self, filename):
        for directory in (self.path.parent, *self.includes, Path.cwd()):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        raise ValueError(f"cannot locate {filename}")

    def function(self, name, args):
        if name == ".defined":
            return str(int(args[0] in self.symbols))
        if name == ".blank":
            return str(int(not args))
        if name == ".xmatch":
            a, b = split(args)
            return str(int(a == b))
        if name == ".strlen":
            return str(len(_literal(args[0])))
        if name == ".ident":
            return _literal(args[0])
        return '"' + "".join(_literal(x) for x in args if x != ",") + '"'

    def expand(self, items):
        result = []
        i = 0
        while i < len(items):
            name = items[i]
            i += 1
            if name in self.definitions:
                names, body = self.definitions[name]
                if names is not None:
                    values, i = _inline_arguments(names, items, i)
                    body = _substitute(body, values)
                result.extend(self.expand(body))
            elif name in _FUNCTIONS:
                args, i = group(items, i)
                result.append(self.function(name, self.expand(args)))
            else:
                result.append(name)
        return result

    def condition(self, op, args):
        if op in (".ifdef", ".ifndef"):
            return (args[0] in self.symbols) == (op == ".ifdef")
        return bool(self.const(self.expand(args)))

    def process(self, lines, bindings=None):
        bindings = {} if bindings is None else bindings
        flags = []
        active = True
        index = 0
        while index < len(lines):
            self.path, line_no, raw = lines[index]
            index += 1
            self.where = f"{self.path}:{line_no}"
            parts = _substitute(raw, bindings) if bindings else raw
            op = parts[0].lower()
            args = parts[1:]
            if op in _IF:
                take = active and self.condition(op, args)
                flags.append((active, take))
                active = take
            elif op in (".else", ".elseif"):
                outer, taken = flags[-1]
                active = outer and not taken and (op == ".else" or self.condition(op, args))
                flags[-1] = (outer, taken or active)
            elif op == ".endif":
                active, _ = flags.pop()
            elif not active:
                continue
            elif op in (".macro", ".repeat"):
                body, index = _body(lines, index, op)
                if op == ".macro":
                    self.macros[args[0]] = (args[1:], body)
                else:
                    count, *var = split(self.expand(args))
                    for i in range(self.const(count)):
                        values = {} if not var else {var[0][0]: [str(i)]}
                        self.process(body, {**bindings, **values})
            elif op == ".exitmacro":
                return
            elif op == ".local":
                for name in args:
                    if name != ",":
                        bindings[name] = [f"?{self.expansion}.{name}"]
            elif op == ".define":
                names = None
                i = 1
                if args[1:2] == ["("]:
                    names, i = group(args, i)
                self.definitions[args[0]] = (names, args[i:])
            else:
                self.statement(self.expand(parts))
        if flags:
            raise ValueError("unterminated .if")

    def data(self, op, args):
        width = _SIZES[op]
        for item in split(args):
            if len(item) == 1 and item[0].startswith('"') and op == ".byte":
                self.segment.data.extend(_literal(item[0]).encode("latin1").translate(self.charmap))
                continue
            if op in (".lobytes", ".hibytes"):
                item = ["<" if op == ".lobytes" else ">", "(", *item, ")"]
            self.segment.emit(
                width, self.expr(item), self.where, "big" if op == ".dbyt" else "little"
            )

    def instruction(self, op, args):
        op = op.upper()
        if op == "AXS":
            op = "SBX"
        mode, operand = _address(op, args)
        value = self.expr(operand) if operand else None
        if mode in ("abs", "abx", "aby"):
            zp = {"abs": "zpg", "abx": "zpx", "aby": "zpy"}[mode]
            short = isinstance(value, int) and 0 <= value < 256
            if (op, zp) in _OPS and (short or operand[0] in self.direct or (op, mode) not in _OPS):
                mode = zp
        opcode = _OPS.get((op, mode))
        if opcode is None or (not self.symbols[".cpu"] and opcode in ILLEGAL_OPCODES):
            raise ValueError(f"unknown instruction {op} {mode}")
        before = self.pc()
        self.segment.data.append(opcode)
        if mode not in ("acc", "imp"):
            if value is None:
                raise ValueError("missing operand")
            width = 2 if mode in ("abs", "abx", "aby", "ind") else 1
            self.segment.emit(width, value, self.where, relative=before if mode == "rel" else None)

    def field(self, parts):
        kind, prefix, offset = self.declaration
        name = prefix + "::" + parts[0]
        if kind == ".struct":
            size = _SIZES[parts[1]]
            if len(parts) > 2:
                size *= self.const(parts[2:])
            self.symbols["#" + name] = size
        else:
            if len(parts) > 1:
                offset = self.const(parts[2:])
            size = 1
        self.symbols[name] = offset
        self.declaration = (kind, prefix, offset + size)

    def define(self, name, value):
        if name in self.symbols.maps[0]:
            raise ValueError(f"duplicate symbol {name}")
        self.symbols[name] = value

    def statement(self, parts):
        op = parts[0].lower()
        if op in (".endstruct", ".endenum"):
            kind, name, length = self.declaration
            if kind == ".struct":
                self.symbols["#" + name] = length
            self.declaration = None
            return
        if self.declaration:
            self.field(parts)
            return
        if op == ":":
            self.anonymous += 1
            self.define(f":{self.anonymous}", self.pc())
            parts = parts[1:]
        elif parts[1:2] == [":"]:
            label = parts[0]
            if label.startswith("@"):
                label = self.anchor + label
            elif not label.startswith("?"):
                self.anchor = label
            self.define(label, self.pc())
            if self.segment is self.segments.get("ZEROPAGE"):
                self.direct.add(label)
            parts = parts[2:]
        if not parts:
            return
        op = parts[0].lower()
        args = parts[1:]
        if parts[0] in self.macros:
            self.expansion += 1
            names, body = self.macros[parts[0]]
            self.process(body, _parameters(names, args))
        elif args and args[0] in ("=", ":=", ".set"):
            if args[0] == ".set":
                self.symbols[parts[0]] = self.const(args[1:])
            else:
                self.define(
                    (self.anchor if op.startswith("@") else "") + parts[0], self.expr(args[1:])
                )
        elif op == ".import":
            for item in split(args):
                if item[1:] in ([":", "direct"], [":", "zeropage"]):
                    self.direct.add(item[0])
                self.symbols[item[0]] = reference(self.exports, item[0])
        elif op == ".export":
            for row in split(args):
                if row[1:2] == [":"]:
                    row = [row[0], *row[3:]]
                if len(row) > 1:
                    self.statement(row)
                if row[0] in self.exports:
                    raise ValueError(f"duplicate export {row[0]}")
                self.exports[row[0]] = reference(self.symbols, row[0])
        elif op == ".include":
            self.process(_lines(self.find(_literal(args[0]))))
        elif op == ".incbin":
            name, *fields = split(args)
            data = self.find(_literal(name[0])).read_bytes()
            offset = self.const(fields[0]) if fields else 0
            length = self.const(fields[1]) if len(fields) > 1 else len(data) - offset
            if offset < 0 or length < 0 or offset + length > len(data):
                raise ValueError("invalid binary slice")
            self.segment.data.extend(data[offset : offset + length])
        elif op in (".proc", ".scope"):
            self.procedures.append((args[0], len(self.segment.data), self.anchor))
            if op == ".proc":
                self.define(args[0], self.pc())
            self.anchor = args[0]
            self.symbols = self.symbols.new_child()
        elif op in (".endproc", ".endscope"):
            name, offset, self.anchor = self.procedures.pop()
            local = self.symbols.maps[0]
            self.symbols = self.symbols.parents
            self.symbols["#" + name] = len(self.segment.data) - offset
            for key, value in local.items():
                if key.startswith("#"):
                    self.symbols["#" + name + "::" + key[1:]] = value
                if not key.startswith(("?", "#", ":")):
                    self.symbols[name + "::" + key] = value
        elif op in (".enum", ".struct"):
            self.declaration = (op, args[0], 0)
        elif op == ".tag":
            self.segment.data.extend(bytes(self.symbols["#" + args[0]]))
        elif op in (".segment", ".code", ".data", ".zeropage"):
            self.segment = self.segments[_literal(args[0]) if args else op[1:].upper()]
        elif op in _SIZES:
            self.data(op, args)
        elif op in (".res", ".align"):
            first, *rest = split(args)
            count = self.const(first)
            if op == ".align":
                size = len(self.segment.data)
                count = align(size, count) - size
            if not 0 <= count <= 65536:
                raise ValueError("invalid reserve size")
            self.segment.data.extend(bytes([self.const(rest[0]) if rest else 0]) * count)
        elif op == ".assert":
            condition, _, message = split(args)
            self.segment.checks.append((self.expr(condition), self.where, message[0]))
        elif op == ".charmap":
            key, value = split(args)
            self.charmap[self.const(key)] = self.const(value)
        elif op == ".macpack" and args == ["cpu"]:
            self.symbols["CPU_ISET_6502X"] = 1
        elif op == ".linecont" and args == ["+"]:
            return
        elif op in (".error", ".fatal"):
            raise ValueError(" ".join(args))
        elif op == ".org":
            self.origin = self.const(args) - len(self.segment.data)
        elif op == ".reloc":
            self.origin = None
        else:
            self.instruction(op, args)

    def assemble(self, path):
        try:
            self.process(_lines(path))
            if self.declaration or self.procedures:
                raise ValueError("unclosed scope")
        except (ValueError, KeyError, OverflowError, IndexError) as exc:
            raise ValueError(f"{self.where}: {exc}") from exc


def assemble(sources, config=None, start=0, defines=None, includes=(), cpu="6502X", progress=False):
    """Assemble and link source paths, returning file names mapped to binary data."""
    if cpu not in ("6502", "6502X"):
        raise ValueError("unknown CPU")
    segments = defaultdict(Segment)
    exports = {}
    for path in tqdm(sources, unit="unit", disable=not progress):
        Unit(segments, exports, defines or {}, list(map(Path, includes)), cpu).assemble(Path(path))
    if config is None:
        config = (
            "MEMORY { RAM: start=%S, size=$10000-%S; } SEGMENTS { CODE: load=RAM; DATA: load=RAM; }"
        )
    return link(segments, exports, parse_config(config, start))
