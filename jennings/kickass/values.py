"""Kick Assembler's script values: Java doubles, chars, strings, lists, hashtables, operators."""

import math
import operator
import re
from functools import partial

import numpy as np

_ENCODINGS = {
    "ascii": "",
    "petscii_mixed": "a:8d c:93 f:8e 41-5a:c1 61-7a:41 7f:14 a0:e0 a3:5c 2190:5f 2191:5e 3c0:c0",
    "petscii_upper": "a:8d c:93 f:8e 7f:14 a0:e0 a3:5c 2190:5f 2191:5e 3c0:ff",
    "screencode_mixed": "a:cd c:d3 d:8d e:8e f:ce 40:0 5b:1b 5d:1d 61-7a:1 7f:94 a0:60 a3:1c "
    "2190:1f 2191:1e 3c0:c0",
    "screencode_upper": "a:cd c:d3 d:8d e:8e f:ce 40-5b:0 5d:1d 7f:94 a0:60 a3:1c "
    "2190:1f 2191:1e 3c0:5e",
}
RAW = 0x800
_NUMBER = re.compile(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*", re.ASCII)


class KickError(Exception):
    """A Kick Assembler source error, or a feature this implementation does not support."""


class Unknown:
    """The value of an expression over a label without an address yet; ``zero_page`` for one
    whose leftmost operand is declared in ``.zp``."""

    def __init__(self, zero_page):
        self.zero_page = zero_page


UNKNOWN, UNKNOWN_ZP = Unknown(False), Unknown(True)


class Char(float):
    """A character, a number in arithmetic: its code, a signed byte, in the encoding it was read
    under."""

    __slots__ = ("char",)

    def __new__(cls, char, encoding):
        code = encode(char, encoding)[0]
        self = super().__new__(cls, code - (code >> 7 << 8))
        self.char = char
        return self


class Mutable:
    """A list or hashtable: modifiable until locked, and then usable in every pass."""

    locked = False

    def __init__(self, items):
        self.items = items

    def lock(self):
        self.locked = True
        return self

    def writable(self):
        if self.locked:
            raise KickError("You can't modify a locked value")
        return self.items


def unlocked(value):
    return isinstance(value, Mutable) and not value.locked


class List(Mutable):
    def index(self, at):
        at = integer(at)
        if not 0 <= at < len(self.items):
            raise KickError("Index out of bound : %d" % at)
        return at

    def get(self, at):
        return at if isinstance(at, Unknown) else self.items[self.index(at)]

    def set(self, at, value):
        self.writable()[self.index(_known(at))] = value
        return self

    def add(self, *values):
        self.writable().extend(values)
        return self

    def addAll(self, other):
        if not isinstance(other, List):
            raise KickError("addAll takes a list")
        return self.add(*other.items)

    def size(self):
        return float(len(self.items))

    def remove(self, at):
        del self.writable()[self.index(_known(at))]
        return self

    def reverse(self):
        self.writable().reverse()
        return self

    def sort(self):
        items = self.writable()
        if all(isinstance(item, float) and not math.isnan(item) for item in items):
            items.sort()
            return self
        raise KickError("Unsupported: sorting values other than numbers")


class Hashtable(Mutable):
    buckets = 16

    def put(self, *pairs):
        if len(pairs) % 2:
            raise KickError("Missing value in key-value pair for hash table")
        for key, value in zip(pairs[::2], pairs[1::2]):
            self.writable()[text(_known(key))] = value
            while len(self.items) * 4 > self.buckets * 3:
                self.buckets *= 2
        return self

    def get(self, key):
        return key if isinstance(key, Unknown) else self.items.get(text(key))

    def containsKey(self, key):
        return key if isinstance(key, Unknown) else text(key) in self.items

    def remove(self, key):
        return self.writable().pop(text(_known(key)), None)

    def keys(self):
        """The keys as strings, in the order of a Java ``HashMap``."""

        def bucket(key):
            code = 0
            for unit in np.frombuffer(key.encode("utf-16-le"), "<u2").tolist():
                code = (code * 31 + unit) & 0xFFFFFFFF
            return (code ^ code >> 16) & (self.buckets - 1)

        return List(sorted(self.items, key=bucket))


class Argument:
    """A mnemonic's operand: a ``kind`` out of :data:`ARGUMENTS` and a number."""

    def __init__(self, kind, value):
        self.kind, self.value = kind, value

    def getType(self):
        return float(self.kind)

    def getValue(self):
        return self.value


NONE, IMMEDIATE, ABSOLUTE, ABSOLUTEX, ABSOLUTEY, INDIRECT, IZEROPAGEX, IZEROPAGEY = (
    *(0, 1, -1, -2, -3, -4, 5, 6),
)
ARGUMENTS = {
    NONE: "NONE",
    IMMEDIATE: "IMMEDIATE",
    ABSOLUTE: "ABSOLUTE",
    ABSOLUTEX: "ABSOLUTEX",
    ABSOLUTEY: "ABSOLUTEY",
    INDIRECT: "INDIRECT",
    IZEROPAGEX: "IZEROPAGEX",
    IZEROPAGEY: "IZEROPAGEY",
}


def _encoding_table(spec):
    table = {}
    for entry in spec.split():
        chars, code = entry.split(":")
        first, _, last = chars.partition("-")
        first, code = int(first, 16), int(code, 16)
        table.update((c, code + c - first) for c in range(first, int(last or chars, 16) + 1))
    return table


ENCODINGS = {name: _encoding_table(spec) for name, spec in _ENCODINGS.items()}


def encode(string, encoding):
    """The bytes of ``string``; an escaped ``\\$xx`` is its byte in every encoding."""
    table = ENCODINGS[encoding]
    codes = [table.get(c, c) for c in map(ord, string)]
    for c, code in zip(string, codes):
        if code > 0xFF and code & ~0xFF != RAW:
            raise KickError("Unsupported: character %r in %s" % (c, encoding))
    return bytes(code & 0xFF for code in codes)


def _known(value):
    if isinstance(value, Unknown):
        raise KickError("Unsupported: changing a list or hashtable at an unresolved position")
    return value


def _type(value):
    if value is None:
        return "Null"
    names = {bool: "boolean", str: "String", float: "number", Char: "char"}
    return names.get(type(value), type(value).__name__)


def number(value):
    if isinstance(value, float):
        return value
    raise KickError("Can't get a double representation from a value of type %s" % _type(value))


def boolean(value):
    if isinstance(value, bool):
        return value
    raise KickError("Can't get a boolean representation from a value of type %s" % _type(value))


def integer(value, bits=64):
    """Java's cast of a double to an integer: truncated, saturated, NaN to 0."""
    value, limit = number(value), 1 << (bits - 1)
    return int(min(max(value, -limit), limit - 1)) if not math.isnan(value) else 0


def _decimal(value):
    """``Double.toString``, integers in the range of ``int`` without a fraction."""
    if value == integer(value, 32):
        return str(int(value))
    if not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if 1e-3 <= abs(value) < 1e7:
        return repr(value)
    mantissa, _, exponent = ("%r" % value).partition("e")
    if not exponent:
        sign, digits = "-" * (value < 0), mantissa.lstrip("-")
        whole, _, fraction = digits.partition(".")
        if whole == "0":
            shown = fraction.lstrip("0")
            power = len(shown) - len(fraction) - 1
        else:
            shown, power = (whole + fraction).rstrip("0"), len(whole) - 1
        mantissa, exponent = sign + shown[0] + "." + (shown[1:] or "0"), power
    elif "." not in mantissa:
        mantissa += ".0"
    return "%sE%d" % (mantissa, int(exponent))


def text(value):
    """The string representation of any value."""
    if isinstance(value, str):
        return value
    if isinstance(value, Char):
        return value.char
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _decimal(value)
    if isinstance(value, List):
        return "[%s]" % ",".join(map(text, value.items))
    if isinstance(value, Argument):
        return "Argument<%s>" % ARGUMENTS[value.kind]
    return "Hashtable" if isinstance(value, Hashtable) else "Null"


def _divide(a, b):
    if b:
        return a / b
    return math.nan if not a or math.isnan(a) else math.copysign(math.inf, a) * math.copysign(1, b)


def _wrapped(value):
    value &= (1 << 64) - 1
    return float(value - (value >> 63 << 64))


_ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": _divide,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_BITWISE = {
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<<": lambda a, b: a << (b & 63),
    ">>": lambda a, b: a >> (b & 63),
}
_UNARY = {
    "-": operator.neg,
    "~": lambda a: _wrapped(~integer(a)),
    "<": lambda a: float(integer(a) & 0xFF),
    ">": lambda a: float(integer(a) >> 8 & 0xFF),
}


def _equal(a, b):
    if isinstance(a, str) or isinstance(a, Char) and isinstance(b, str):
        return text(a) == text(b)
    return isinstance(b, bool) == isinstance(a, bool) and a == b


def binary(op, a, b):
    """``a op b``, the operator chosen by the type of ``a``."""
    if isinstance(a, Unknown):
        return a
    if isinstance(b, Unknown):
        return UNKNOWN
    if op in ("==", "!="):
        return _equal(a, b) == (op == "==")
    if op == "+" and isinstance(a, str):
        return a + text(b)
    if not isinstance(a, float):
        raise KickError("Unknown function : " + op)
    if op in _BITWISE:
        return _wrapped(_BITWISE[op](integer(a), integer(b)))
    return _ARITHMETIC[op](a, number(b))


def unary(op, a):
    if isinstance(a, Unknown):
        return a
    if op == "!" and isinstance(a, bool):
        return not a
    if op == "!" or not isinstance(a, float):
        raise KickError("Unknown function : " + op)
    return _UNARY[op](a)


def _digits(spec, fill, value, width=0.0):
    value = integer(value)
    return format(value & (1 << 64) - 1 if spec else value, spec).rjust(integer(width), fill)


def _mod(a, b):
    a, b = integer(a), integer(b)
    if not b:
        raise KickError("The second argument of the mod function can't be zero")
    return float(math.copysign(abs(a) % abs(b), a))


def _round(a):
    if math.isfinite(a):
        a = float(math.floor(a) + (a - math.floor(a) >= 0.5))
    return float(integer(a))


def _cbrt(a):
    """Exact for cubes, which one Newton step makes of libm's root."""
    root = math.cbrt(a)
    return (
        root - (root * root * root - a) / (3 * root * root)
        if root and math.isfinite(root)
        else root
    )


def _java(precise, limits):
    """``precise`` where it is defined, else the IEEE result of numpy's ``limits``."""

    def function(*args):
        args = [number(arg) for arg in args]
        try:
            return float(precise(*args))
        except (ValueError, OverflowError):
            with np.errstate(all="ignore"):
                return float(limits(*args))

    return function


_MATH = {
    name: (1, _java(getattr(math, name), getattr(np, limits or name)))
    for name, _, limits in (
        entry.partition(":")
        for entry in "acos:arccos asin:arcsin atan:arctan ceil cos cosh exp expm1 floor log "
        "log10 log1p sin sinh sqrt tan tanh".split()
    )
}
_MATH.update(
    {
        "abs": (1, _java(abs, np.abs)),
        "atan2": (2, _java(math.atan2, np.arctan2)),
        "cbrt": (1, _java(_cbrt, np.cbrt)),
        "hypot": (2, _java(math.hypot, np.hypot)),
        "IEEEremainder": (2, _java(math.remainder, lambda a, b: math.nan)),
        "max": (2, _java(np.maximum, np.maximum)),
        "min": (2, _java(np.minimum, np.minimum)),
        "mod": (2, _mod),
        "pow": (2, _java(math.pow, np.power)),
        "round": (1, _java(_round, _round)),
        "signum": (1, _java(np.sign, np.sign)),
        "toDegrees": (1, _java(math.degrees, np.degrees)),
        "toRadians": (1, _java(math.radians, np.radians)),
    }
)
FUNCTIONS = {(name, arity): function for name, (arity, function) in _MATH.items()}
FUNCTIONS["List", 0] = lambda: List([])
FUNCTIONS["List", 1] = lambda size: List([None] * integer(size))
FUNCTIONS["Hashtable", 0] = lambda: Hashtable({})
for _name, _spec, _fill in (("Int", "", " "), ("Hex", "x", "0"), ("Octal", "o", "0")) + (
    ("Binary", "b", "0"),
):
    for _arity in (1, 2):
        FUNCTIONS["to%sString" % _name, _arity] = partial(_digits, _spec, _fill)


def argument(kind, value):
    kind = integer(kind)
    if kind not in ARGUMENTS:
        raise KickError("Unsupported: argument type %d" % kind)
    return Argument(kind, value)


FUNCTIONS["CmdArgument", 2] = argument


def _character(string, at):
    at = integer(at)
    if not 0 <= at < len(string):
        raise KickError("Index out of bounds: %d" % at)
    return string[at]


def _substring(string, first, last):
    first, last = integer(first), integer(last)
    if not 0 <= first <= last <= len(string):
        raise KickError("Index out of bounds: %d, %d" % (first, last))
    return string[first:last]


def _parse(string, radix=10.0):
    radix = integer(radix)
    if radix == 10 and _NUMBER.fullmatch(string):
        return float(string)
    digits = string[string[:1] in ("-", "+") :]
    valid = 2 <= radix <= 36 and digits.isalnum() and digits.isascii()
    if radix != 10 and valid and all(int(digit, 36) < radix for digit in digits):
        return float(int(string, radix))
    raise KickError("Not a valid number : " + string)


_STRING = {
    "asBoolean": lambda s: s.lower() == "true",
    "asNumber": _parse,
    "size": lambda s: float(len(s)),
    "substring": _substring,
    "toLowerCase": str.lower,
    "toUpperCase": str.upper,
}
_METHODS = {
    List: "get set add addAll size remove reverse sort lock",
    Hashtable: "put get containsKey remove keys lock",
    Argument: "getType getValue",
}
_METHODS = {
    kind: {name: getattr(kind, name) for name in names.split()} for kind, names in _METHODS.items()
}


def method(value, name, args, encoding):
    """The result of ``value.name(args)``."""
    if isinstance(value, Unknown):
        return UNKNOWN
    if name == "string" and not args:
        return text(value)
    if name == "number" and not args:
        return float(number(value))
    if isinstance(value, str) and name == "charAt" and len(args) == 1:
        return UNKNOWN if args[0] is UNKNOWN else Char(_character(value, args[0]), encoding)
    function = (_STRING if isinstance(value, str) else _METHODS.get(type(value), {})).get(name)
    if function is None:
        raise KickError("Unknown function : %s on a value of type %s" % (name, _type(value)))
    if isinstance(value, str) and any(isinstance(arg, Unknown) for arg in args):
        return UNKNOWN
    try:
        return function(value, *args)
    except TypeError:
        raise KickError("Invalid number of arguments : " + name) from None
