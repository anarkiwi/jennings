"""Kick Assembler's expressions, compiled to functions. Names are resolved here: a reference
compiles to the number of scopes to go up."""

from .runtime import ADDRESSES, SIZES, Symbol
from .lexer import unescape
from .values import (
    FUNCTIONS,
    UNKNOWN,
    Char,
    KickError,
    Unknown,
    binary,
    boolean,
    integer,
    method,
    unary,
)

_LEVELS = ("||", "&&", "|", "^", "&", "== !=", "< <= > >=", "<< >>", "+ -", "* /")
_LEVELS = {op: level for level, ops in enumerate(_LEVELS) for op in ops.split()}
_ASSIGN = {"=": None, "+=": "+", "-=": "-", "*=": "*", "/=": "/"}
_UNSUPPORTED = (
    "random createFile LoadBinary LoadPicture LoadSid Vector Matrix MoveMatrix PerspectiveMatrix "
    "RotationMatrix ScaleMatrix"
).split()
_WORDS = {"true": True, "false": False, "null": None}


class Reference:
    """An expression that names a symbol; ``symbol()`` finds it in the running scope, ``None``
    while the scope it is a field of has not been run."""

    def __init__(self, kick, symbol):
        self.kick, self.symbol = kick, symbol

    def __call__(self):
        return self.kick.read(self.symbol())


class Expressions:
    """Reads the tokens of the statement at ``token`` in the scope ``scope``."""

    def __init__(self, kick, system):
        self.kick, self.root, self.space, self.scope = kick, system, system, system
        self.tokens, self.at, self.token, self.where = [], 0, None, None
        self.pending, self.ternary = [], True

    # Tokens

    def _load(self, at):
        self.at, self.token = at, self.tokens[at]

    def _next(self):
        token = self.token
        if self.at + 1 < len(self.tokens):
            self._load(self.at + 1)
        return token

    def _is(self, *texts):
        return self.token.text in texts

    def _accept(self, *texts):
        return self._next().text if self._is(*texts) else None

    def _expect(self, text):
        if not self._accept(text):
            raise KickError("Syntax error, expected %s" % text)

    def _open(self):
        """The brace of a block, on this line or a later one."""
        self._skip("\n")
        self._expect("{")

    def _join(self, text):
        """Drop the line ends before the next ``text``."""
        end = self.at
        while self.tokens[end].text != text and self.tokens[end].kind != "end":
            end += 1
        self.tokens[self.at : end] = [t for t in self.tokens[self.at : end] if t.kind != "nl"]
        self._load(self.at)

    def _names(self, separator):
        """The identifiers before a block in braces."""
        names = []
        self._join("{")
        while not self._is("{"):
            if names:
                self._expect(separator)
            names.append(self._identifier())
        return names

    def _identifier(self):
        if self.token.kind != "id" or self.token.text in _WORDS:
            raise KickError("Token must be an identifer")
        return self._next().text

    def _word(self):
        return self.token.kind == "id" and self.token.text

    def _peek(self, distance=1):
        return self.tokens[min(self.at + distance, len(self.tokens) - 1)]

    def _adjacent(self, text):
        """Whether ``text`` follows the current token without a space."""
        after = self._peek()
        here = self.token
        return after.text == text and after.start == here.start + len(here.text)

    def _skip(self, *texts):
        while self._accept(*texts):
            pass

    def _list(self, item, close=None):
        """Comma separated ``item()`` results, up to ``close`` or the end of the statement."""
        found = []
        if self._accept(close) if close else self._is("\n", ";", "}"):
            return found
        while True:
            found.append(item())
            if not self._accept(","):
                break
        if close:
            self._expect(close)
        return found

    # Names

    def _multi_reference(self, text):
        """``!name-`` counts the labels before it back, ``!name+`` those after it on, both
        through the enclosing scopes."""
        name = text[1:].rstrip("+-")
        count, back = len(text) - 1 - len(name), text[-1] == "-"
        seen, scope = [], self.scope
        while scope:
            seen.append((scope, scope.counts[name]))
            scope = scope.parent
        found = []

        def link():
            left = count
            for depth, (scope, before) in enumerate(seen):
                held = before if back else scope.counts[name] - before
                if left <= held:
                    index = before - left if back else before + left - 1
                    found.append((depth, (name, index)))
                    return
                left -= held
            raise KickError("Unknown symbol '%s'" % text)

        self.pending.append((self.where, link))
        return self._reference(found)

    def _reference(self, found):
        kick = self.kick

        def symbol():
            depth, name = found[0]
            scope = kick.scope
            while depth:
                scope, depth = scope.parent, depth - 1
            return scope.names[name]

        return Reference(kick, symbol)

    def _callable(self, kind, name, root, arity=None):
        """The function giving the macro, pseudo command or function ``name`` once all are
        declared."""
        found, space = [], self.root if root else self.space
        key = (kind, name) if arity is None else (kind, name, arity)

        def link():
            scope = space
            while scope and key not in scope.callables:
                scope = scope.parent
            if scope:
                found.append((scope, *scope.callables[key]))
            elif (name, arity) in FUNCTIONS:
                found.append((None, None, None, FUNCTIONS[name, arity]))
            else:
                unsupported = "Unsupported: " * (kind == "Function" and name in _UNSUPPORTED)
                raise KickError("%s%s '%s' not defined" % (unsupported, kind, name))

        self.pending.append((self.where, link))
        return lambda: found[0]

    # Expressions

    def expression(self):
        value = self._assignable()
        if self.ternary and self._accept("?"):
            yes = self.expression()
            self._expect(":")
            no = self.expression()
            return lambda: yes() if condition(value()) else no()
        return value

    def _assignable(self):
        value = self._binary(0)
        if not self._is(*_ASSIGN) or not isinstance(value, Reference):
            return value
        op, new, kick = _ASSIGN[self._next().text], self.expression(), self.kick
        if op is None:
            return lambda: kick.assign(value.symbol(), new())
        return lambda: kick.assign(value.symbol(), _changed(binary(op, value(), new())))

    def _nested(self):
        """An expression in parentheses."""
        ternary, self.ternary = self.ternary, True
        value = self.expression()
        self.ternary = ternary
        return value

    def _binary(self, level):
        left = self._unary()
        while self.token.kind == "op" and _LEVELS.get(self.token.text, -1) >= level:
            op = self._next().text
            left = _operation(op, left, self._binary(_LEVELS[op] + 1))
        return left

    def _unary(self):
        """A signed operand; ``<`` and ``>`` take all but a ``?`` after them."""
        op = self._accept("-", "~", "!", "<", ">")
        if op:
            value = self._assignable() if op in "<>" else self._unary()
            return lambda: unary(op, value())
        return self._postfix(self._primary())

    def _primary(self):
        kick = self.kick
        kind, text = self.token[:2]
        root = self._accept("@")
        if root or kind == "id" and text not in _WORDS:
            name = self._identifier()
            return self._call(name, root) if self._is("(") else self._name(name, root)
        self._next()
        if kind == "num":
            value = _literal(text)
        elif kind == "id":
            value = _WORDS[text]
        elif kind == "str":
            value = unescape(text[2:-1]) if text[0] == "@" else text[1:-1]
        elif kind == "char":
            char = unescape(text[1:-1])
            return lambda: Char(char, kick.encoding)
        elif kind == "multi":
            return self._multi_reference(text)
        elif text in ("(", "["):
            inner = self._nested()
            self._expect(")" if text == "(" else "]")
            return lambda: inner()  # pylint: disable=unnecessary-lambda
        elif text == "*":
            return kick.here
        else:
            raise KickError("Syntax error at %r" % (text,))
        return lambda: value

    def _name(self, name, root):
        found, scope, first = [], self.scope, self.root if root else self.scope
        before = [at for at in scope.outward() if name in at.names]

        def link():
            seen = called = False
            for up, at in enumerate(scope.outward()):
                seen = seen or at is first
                if seen and name in at.names:
                    early = at not in before and not called
                    if early and at.names[name].kind in ("var", "const"):
                        raise KickError("Reference to a not yet defined symbol")
                    found.append((up, name))
                    return
                called = called or at.body
            raise KickError("Unknown symbol '%s'" % name)

        self.pending.append((self.where, link))
        return self._reference(found)

    def _call(self, name, root):
        self._next()
        ternary, self.ternary = self.ternary, True
        arguments, kick = self._list(self.expression, ")"), self.kick
        self.ternary = ternary
        if name == "getNamespace" and not arguments:
            space = self.space.name or "<RootNS>"
            return lambda: space
        target = self._callable("Function", name, root, len(arguments))

        def user():
            space, names, scope, steps = target()
            given = [argument() for argument in arguments]
            if space is None:
                needed = given[:1] if name == "CmdArgument" else given
                unknown = any(isinstance(value, Unknown) for value in needed)
                return UNKNOWN if unknown else steps(*given)
            held = dict(zip(names, ((value, False) for value in given)))
            return kick.function(scope, steps, space, held)

        return user

    def _postfix(self, value):
        while True:
            if self._is("++", "--") and isinstance(value, Reference):
                value = self._step(value, self._next().text[0])
            elif self._accept("["):
                value = self._item(value, self.expression())
                self._expect("]")
            elif self._accept("."):
                name = self._identifier()
                value = self._method(value, name) if self._is("(") else self._field(value, name)
            else:
                return value

    def _step(self, value, op):
        kick = self.kick

        def step():
            old = value()
            kick.assign(value.symbol(), _changed(binary(op, old, 1.0)))
            return old

        return step

    def _method(self, value, name):
        self._next()
        arguments, kick = self._list(self.expression, ")"), self.kick
        if name == "shuffle":
            raise KickError("Unsupported: shuffle")
        return lambda: method(value(), name, [arg() for arg in arguments], kick.encoding)

    def _field(self, value, name):
        if not isinstance(value, Reference):
            raise KickError("Variable '%s' not present on this value" % name)
        kick = self.kick

        def symbol():
            owner = value.symbol()
            if owner is None or owner.scope is None and kick.passes == 0:
                return None
            field = owner.scope and owner.scope.names.get(name)
            if field is None or field.kind not in (*ADDRESSES, "namespace"):
                raise KickError("Variable '%s' not present on this value" % name)
            return field

        return Reference(kick, symbol)

    def _item(self, value, index):
        if not isinstance(value, Reference):
            raise KickError("[] operator not defined on value")
        kick = self.kick

        def symbol():
            owner, at = value.symbol(), index()
            if isinstance(at, Unknown) or owner is None or owner.items is None and not kick.passes:
                return None
            if owner.items is None or not 0 <= integer(at) < len(owner.items):
                raise KickError("Index out of range")
            item = Symbol("label", kick.read(owner))
            item.scope = owner.items[integer(at)]
            return item

        return Reference(kick, symbol)

    def _list_of(self, item):
        found = [item()]
        while self._accept(","):
            found.append(item())
        return found


def condition(value):
    if isinstance(value, Unknown):
        raise KickError("The condition must be able to evaluate in the first pass")
    return boolean(value)


def _changed(value):
    """The result of an operator that updates a variable."""
    if isinstance(value, Unknown):
        raise KickError("Unsupported: updating a variable by an unresolved value")
    return value


def _literal(text):
    if text.endswith("_"):
        raise KickError("Syntax error")
    digits = text.replace("_", "")
    if digits[0] not in "$%":
        return float(digits)
    value = int(digits[1:] or "g", 16 if digits[0] == "$" else 2)
    if value >> 64:
        raise KickError("Invalid number " + text)
    return float(value - (value >> 63 << 64))


def _operation(op, left, right):
    if op == "&&":
        return lambda: _both(left(), right)
    if op == "||":
        return lambda: _either(left(), right)
    return lambda: binary(op, left(), right())


def _both(left, right):
    if isinstance(left, Unknown):
        return left
    return boolean(left) and _truth(right())


def _either(left, right):
    if isinstance(left, Unknown):
        return left
    return boolean(left) or _truth(right())


def _truth(value):
    return value if isinstance(value, Unknown) else boolean(value)


def _command_size(op):
    return SIZES.get(integer(op), -1.0)


FUNCTIONS["asmCommandSize", 1] = _command_size
