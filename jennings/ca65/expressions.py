"""ca65 tokens, constants and link-time expression evaluation."""

import operator
import re
from functools import partial

_TOKEN = re.compile(
    r"""(?:"[^"\n]*"|'[^'\n]'|;.*|\$[\da-fA-F]+|%[01]+|\d+|"""
    r"""(?:::)?[.@]?\w+(?:::\w+)*|:\++|:-+|:=|<<|>>|<>|<=|>=|&&|\|\||\S)"""
)
_PRECEDENCE = {
    token: level
    for level, ops in enumerate(("||", "&&", "= <> < > <= >=", "+ - |", "* / .mod & ^ << >>"), 1)
    for token in ops.split()
}
_BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": lambda a, b: abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1),
    ".mod": operator.mod,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<<": operator.lshift,
    ">>": operator.rshift,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "=": operator.eq,
    "<>": operator.ne,
    "&&": lambda a, b: bool(a and b),
    "||": lambda a, b: bool(a or b),
}
_UNARY = {
    "+": operator.pos,
    "-": operator.neg,
    "~": operator.invert,
    "!": operator.not_,
    "<": lambda a: a & 255,
    ">": lambda a: (a >> 8) & 255,
    "^": lambda a: (a >> 16) & 255,
    ".loword": lambda a: a & 65535,
}
_ALIASES = {
    ".bitand": "&",
    ".bitor": "|",
    ".bitxor": "^",
    ".and": "&&",
    ".or": "||",
    ".not": "!",
    ".shl": "<<",
    ".shr": ">>",
}


def tokens(line):
    result = _TOKEN.findall(line)
    if result and result[-1].startswith(";"):
        result.pop()
    return result


def split(items):
    """Split a comma list without breaking nested arguments."""
    depth = 0
    start = 0
    for i, token in enumerate(items):
        if not depth and token == ",":
            yield items[start:i]
            start = i + 1
        depth += (token == "(") - (token == ")")
        if depth < 0:
            raise ValueError("unexpected )")
    if depth:
        raise ValueError("unbalanced arguments")
    yield items[start:]


def group(items, start):
    if items[start] != "(":
        raise ValueError("expected (")
    depth = 1
    for index in range(start + 1, len(items)):
        depth += (items[index] == "(") - (items[index] == ")")
        if not depth:
            return items[start + 1 : index], index + 1
    raise ValueError("missing )")


def resolve(value):
    return value() if callable(value) else value


def _evaluate(function, args):
    return int(function(*(resolve(arg) for arg in args)))


def operation(function, *args):
    if any(map(callable, args)):
        return partial(_evaluate, function, args)
    return int(function(*args))


def lookup(symbols, name):
    if name not in symbols:
        raise ValueError(f"undefined symbol {name}")
    return resolve(symbols[name])


def reference(symbols, name):
    if name in symbols:
        return symbols[name]
    return partial(lookup, symbols, name)


def expression(items, symbols, pc=None):
    """Fold constants immediately while retaining relocations for the linker."""
    stream = iter([_ALIASES.get(item, item) for item in items])
    token = next(stream, None)

    def take():
        nonlocal token
        if token is None:
            raise ValueError("missing operand")
        cur, token = token, next(stream, None)
        return cur

    def parse(level):
        item = take()
        if item in _UNARY:
            left = operation(_UNARY[item], parse(0 if item == "!" else 6))
        elif item in ("(", ".min"):
            if item == ".min" and take() != "(":
                raise ValueError("expected (")
            left = parse(0)
            if item == ".min":
                if take() != ",":
                    raise ValueError("expected ,")
                left = operation(min, left, parse(0))
            if take() != ")":
                raise ValueError("expected )")
        elif item == ".sizeof":
            if take() != "(":
                raise ValueError("expected (")
            left = reference(symbols, "#" + take())
            if take() != ")":
                raise ValueError("expected )")
        elif item == "*" and pc is not None:
            left = pc
        elif item.startswith("$"):
            left = int(item[1:], 16)
        elif item.startswith("%"):
            left = int(item[1:], 2)
        elif item.isdigit():
            left = int(item)
        else:
            left = reference(symbols, item)
        while _PRECEDENCE.get(token, -1) >= level:
            op = take()
            left = operation(_BINARY[op], left, parse(_PRECEDENCE[op] + 1))
        return left

    value = parse(0)
    if token is not None:
        raise ValueError(f"unexpected {token} in {' '.join(items)}")
    return value
