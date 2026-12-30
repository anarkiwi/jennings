"""The state a pass works on: scopes, memory blocks and the 6502 instruction table."""

from collections import Counter, defaultdict

from deity_informant_6502.isa import ILLEGAL_OPCODES

from jennings.assembler import ENCODING

from . import values
from .values import UNKNOWN, KickError, Unknown, integer

_FORCED = (
    "im imm:imm;zx zpx:zpx;zy zpy:zpy;izx izpx:inx;izy izpy:iny;ax absx:abx;ay absy:aby;i ind:ind;"
    "r rel:rel"
)
FORCED = {
    name: mode
    for names, mode in (group.split(":") for group in _FORCED.split(";"))
    for name in names.split()
}
EXTENSIONS = {"a", "abs", "z", "zp", *FORCED}
# Operand kind: its zero page or byte mode, its other mode.
_MODES = {
    values.NONE: (None, "imp"),
    values.IMMEDIATE: (None, "imm"),
    values.ABSOLUTE: ("zpg", "abs"),
    values.ABSOLUTEX: ("zpx", "abx"),
    values.ABSOLUTEY: ("zpy", "aby"),
    values.INDIRECT: (None, "ind"),
    values.IZEROPAGEX: ("inx", None),
    values.IZEROPAGEY: (None, "iny"),
}
_CONSTANT = {
    "imm": "_IMM",
    "zpg": "_ZP",
    "zpx": "_ZPX",
    "zpy": "_ZPY",
    "inx": "_IZPX",
    "iny": "_IZPY",
    "imp": "",
}
_CONSTANT.update(abs="_ABS", abx="_ABSX", aby="_ABSY", ind="_IND", rel="_REL")
WIDTH = dict.fromkeys(_CONSTANT, 1)
WIDTH.update(imp=0, abs=2, abx=2, aby=2, ind=2)
_NAMES = {
    "SHA": "ahx sha",
    "ALR": "alr asr",
    "SBX": "axs sbx",
    "DCP": "dcp dcm",
    "ISC": "isc ins isb",
}
_NAMES.update(LAS="las lae lds", LAX="lax lxa", LXA="lax lxa", TAS="tas shs", ANE="xaa ane")
_NAMES["JAM"] = ""
_RENAMED = {0x2B: "anc2", 0xEB: "sbc2"}


def _instructions():
    table = defaultdict(dict)
    for (mnemonic, mode), op in ENCODING.items():
        for name in _NAMES.get(mnemonic, mnemonic.lower()).split():
            table[name]["imp" if mode == "acc" else mode] = op
    for op, name in _RENAMED.items():
        table[name] = {"imm": op}
    return dict(table)


ILLEGAL = _instructions()
CPUS = {
    "_6502": ILLEGAL,
    "_6502NoIllegals": {
        name: legal
        for name, modes in ILLEGAL.items()
        if (legal := {mode: op for mode, op in modes.items() if op not in ILLEGAL_OPCODES})
    },
}
_COLOURS = (
    "BLACK WHITE RED CYAN PURPLE GREEN BLUE YELLOW ORANGE BROWN LIGHT_RED DARK_GRAY GRAY "
    "LIGHT_GREEN LIGHT_BLUE LIGHT_GRAY"
)
CONSTANTS = {name: float(k) for k, name in enumerate(_COLOURS.split())}
CONSTANTS.update({name.replace("GRAY", "GREY"): v for name, v in CONSTANTS.items()})
CONSTANTS.update(PI=values.math.pi, E=values.math.e)
CONSTANTS.update({"AT_" + name: float(kind) for kind, name in values.ARGUMENTS.items()})
SIZES = {}
for _name, _modes in ILLEGAL.items():
    for _mode, _op in _modes.items():
        CONSTANTS[_name.upper() + _CONSTANT[_mode]] = float(_op)
        SIZES[_op] = float(1 + WIDTH[_mode])


def select(modes, mnemonic, extension, argument, chosen):
    """The addressing mode of ``argument``: the byte form where its value fits. ``chosen`` is
    the mode an earlier pass took for a value it did not know."""
    kind, value = argument.kind, argument.value
    narrow, wide = _MODES[kind]
    if extension in FORCED:
        mode = FORCED[extension] if kind != values.NONE else None
    elif extension in ("z", "zp"):
        mode = narrow
    elif kind == values.ABSOLUTE and "rel" in modes and not extension:
        mode = "rel"
    elif chosen:
        mode = chosen
    else:
        fits = value.zero_page if isinstance(value, Unknown) else integer(value, 32) < 256
        mode = narrow if fits and narrow in modes and not extension else wide
    if mode not in modes:
        raise KickError(
            "invalid adressingmode. '%s%s' doesn't support %s mode"
            % (mnemonic, "." * bool(extension) + extension, values.ARGUMENTS[kind])
        )
    return mode


ADDRESSES = ("label", "part")


class Symbol:
    """A name in a scope: a ``var``, a ``const``, a ``namespace``, a ``label`` or the ``part`` of
    a label that names a table. ``value`` lasts from pass to pass, ``stamp`` is the pass that last
    defined it, ``scope`` or ``items`` hold what ``name.field`` and ``name[n]`` read."""

    __slots__ = ("kind", "value", "local", "stamp", "scope", "items", "open")

    def __init__(self, kind, value=UNKNOWN, local=False):
        self.kind, self.value, self.local = kind, value, local
        self.stamp = self.scope = self.items = None
        self.open = False

    def store(self, value):
        """Set a variable's value; an ``open`` one is a list that can change in another pass."""
        self.value = value
        self.open = not self.local and values.unlocked(value)


class Scope:
    """Symbols by name. The parser declares into one per block; running the block works on an
    :meth:`instance` of it, except for a namespace, which exists once. ``local`` marks the
    symbols of functions, ``body`` the scope of a macro or
    function, which may read what is declared after it."""

    def __init__(self, parent, name=None, local=False):
        self.parent, self.name, self.local = parent, name, local
        self.names, self.counts, self.callables = {}, Counter(), {}
        self.body = False

    def outward(self):
        """This scope and those around it."""
        scope = self
        while scope:
            yield scope
            scope = scope.parent

    def declare(self, name, kind, value=UNKNOWN):
        if name in self.names:
            raise KickError("The symbol '%s' is already defined" % (name,))
        self.names[name] = Symbol(kind, value, self.local)

    def instance(self, parent):
        scope = Scope(parent, None, self.local)
        scope.body = self.body
        scope.names = {name: Symbol(s.kind, s.value, s.local) for name, s in self.names.items()}
        return scope

    def child(self, name):
        """The namespace ``name`` in this one."""
        symbol = self.names.get(name)
        if symbol is None:
            self.declare(name, "namespace")
            symbol = self.names[name]
            symbol.scope = Scope(self, name if self.name is None else self.name + "." + name)
        elif symbol.kind != "namespace":
            raise KickError("The symbol '%s' is already defined" % name)
        return symbol.scope

    def labels(self):
        """``(name, symbol)`` of the labels and namespaces a source can refer to by name."""
        return [
            (name, symbol)
            for name, symbol in self.names.items()
            if symbol.kind in ("label", "namespace") and isinstance(name, str)
        ]


class Block:
    """Contiguous bytes from ``start``, ``None`` while that address is unknown."""

    def __init__(self, start, name, virtual):
        self.start, self.name, self.virtual, self.data = start, name, virtual, bytearray()

    def __str__(self):
        end = self.start + len(self.data) - 1
        return "'%s' ($%04x-$%04x)" % (self.name, self.start, end)


def flatten(blocks):
    """``(start, bytes)`` from the lowest to the highest address of the blocks that are saved."""
    saved = sorted((b for b in blocks if b.data and not b.virtual), key=lambda b: b.start)
    if not saved:
        return 0, b""
    start, image = saved[0].start, bytearray()
    for before, block in zip([None] + saved, saved):
        if block.start < start + len(image):
            raise KickError("The memoryblock %s overlaps %s" % (block, before))
        image += bytes(block.start - start - len(image)) + block.data
    return start, bytes(image)
