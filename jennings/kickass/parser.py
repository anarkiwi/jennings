"""Compiles Kick Assembler tokens to steps, functions a :class:`~jennings.kickass.Kick` runs in
every pass."""

import itertools

from .expressions import Expressions, condition
from .runtime import CONSTANTS, CPUS, EXTENSIONS, Scope
from .values import (
    ABSOLUTE,
    ABSOLUTEX,
    ABSOLUTEY,
    IMMEDIATE,
    INDIRECT,
    IZEROPAGEX,
    IZEROPAGEY,
    NONE,
    UNKNOWN,
    UNKNOWN_ZP,
    Argument,
    KickError,
    Unknown,
    binary,
    unlocked,
)

_ALIASES = {"by": "byte", "wo": "word", "dw": "dword", "te": "text", "printnow": "print"}
_WIDTHS = {"byte": 1, "word": 2, "dword": 4}
_FUNCTION_MODE = "var const eval for while if return print error errorif".split()
_MULTILINE = "function macro pseudocommand namespace filenamespace define enum while".split()
_SCOPED = ("for", "while", "if", "lohifill")
_UNSUPPORTED = (
    "assert asserterror disk file filemodify modify plugin segment segmentdef segmentout struct"
).split()
SYSTEM = "<system>"
_PRELUDE = """
.macro BasicUpstart(address) {
        .word end, 10
        .byte $9e
        .text toIntString(address)
        .byte 0
end:    .word 0
}
.macro BasicUpstart2(address) {
        *=$0801 "Basic"
        BasicUpstart(address)
        *=$080e "Basic End"
}
"""
_INDEXED = {"x": ABSOLUTEX, "y": ABSOLUTEY}


class Parser(Expressions):
    def __init__(self, kick, preprocessor):
        self.preprocessor = preprocessor
        system = Scope(None, local=True)
        for name, value in {**CONSTANTS, "cmdLineVars": kick.variables}.items():
            system.declare(name, "label", value)
        super().__init__(kick, system)
        # The symbol whose scopes the next statement makes, unless a ``;`` comes first.
        self.owner, self.cpu = None, CPUS["_6502"]
        self.function = self.zero_page = self.embedded = self.top = False

    def program(self, tokens):
        """The steps of a whole program."""
        self._file(self.preprocessor.tokens(_PRELUDE, SYSTEM))
        self.root = Scope(self.root)
        steps = self._file(tokens)
        for where, link in self.pending:
            self.where = where
            link()
        return steps

    # Statements

    def _file(self, tokens):
        """The steps of a file, which declares into the root namespace wherever it is read."""
        if self.embedded or self.function:
            raise KickError("Unsupported: importing a source in a loop, macro or function")
        saved = self.tokens, self.at, self.token, self.space, self.scope, self.top
        self.tokens, self.space, self.scope, self.top = tokens, self.root, self.root, True
        self._load(0)
        steps = self._statements()
        self.tokens, self.at, self.token, self.space, self.scope, self.top = saved
        return steps

    def _statements(self, close=False):
        steps = []
        while not self._is("}") and self.token.kind != "end":
            if not self._is("\n", ";"):
                steps += self._ended_statement()
            elif self._next().text == ";":
                self.owner = None
        if self._is("}") != close:
            raise KickError("Missing end token" if close else "Missing start token")
        self._accept("}")
        self.owner = None
        return steps

    def _ended_statement(self):
        steps = self._statement()
        ended = self.tokens[self.at - 1].text in ("}", ":", ";") or self.token.kind == "end"
        if not ended and not self._is("\n", ";", "}"):
            raise KickError("Syntax error at %r" % (self.token.text,))
        return steps

    def _statement(self):
        """The steps of one statement; a declaration has none."""
        self.where = where = self.token.where
        self.kick.where = where
        kind, text = self.token[:2]
        owner, self.owner = self.owner, None
        if kind == "file":
            self._next()
            step = self._import(text)
        elif kind == "id":
            step = self._named(owner)
        elif text == ".":
            self._next()
            step = self._directive(self._identifier(), owner)
        elif self.function and text != "{":
            raise KickError("Invalid token in a function")
        elif text == "{":
            step = self._scoped(self._body(), owner)
        elif text in ("*=", "*"):
            step = self._origin()
        elif text == ":":
            self._next()
            called = self._adjacent("(")
            step = (self._macro if called else self._pseudo)(self._identifier(), owner)
        elif text == "!":
            self._next()
            step = self._multi(self._next().text if self.token.kind == "id" else "")
        elif text == "@":
            self._next()
            step = self._label(self._identifier(), self.root)
        else:
            raise KickError("Invalid token %r" % text)
        return [(where, step)] if step else []

    def _named(self, owner):
        if self._adjacent(":"):
            return self._label(self._identifier(), self.scope)
        if self.function:
            raise KickError("Invalid token in a function")
        if self._adjacent("("):
            return self._macro(self._identifier(), owner)
        name = self._identifier()
        return self._instruction(name) if name in self.cpu else self._pseudo(name, owner)

    def _body(self, scope=None):
        """``(scope, steps)`` of a block in braces or a single statement."""
        outer, top = self.scope, self.top
        self.scope = scope = scope or Scope(outer, local=self.function)
        self.top = False
        self._skip("\n")
        if self._accept("{"):
            steps = self._statements(True)
        else:
            steps = self._ended_statement()
        self.scope, self.top, self.owner = outer, top, None
        return scope, steps

    def _scoped(self, body, owner=None):
        """Run ``body`` in a scope of its own, whose labels are fields of the label ``owner``."""
        scope, steps = body
        enter = self._runner()

        def step():
            inner = enter(scope, steps)
            if owner:
                owner().scope = inner

        return step

    def _runner(self):
        return self.kick.call if self.function else self.kick.enter

    def _import(self, tokens):
        steps, kick, root = self._file(tokens), self.kick, self.root
        return lambda: kick.run_in(root, steps)

    # Labels

    def _declare(self, name, kind, scope=None):
        """Declare ``name``; returns the function that finds its symbol."""
        scope = scope or self.scope
        value = UNKNOWN_ZP if self.zero_page else UNKNOWN
        scope.declare(name, kind, value)
        kick = self.kick
        if scope is self.root:
            return lambda: scope.names[name]
        return lambda: kick.scope.names[name]

    def _at_name(self):
        """The scope, name of ``name`` or ``@name``."""
        scope = self.root if self._accept("@") else self.scope
        return self._identifier(), scope

    def _label(self, name, scope):
        self._expect(":")
        symbol, kick = self._declare(name, "label", scope), self.kick
        self.owner = symbol
        return lambda: kick.define(symbol(), kick.here())

    def _multi(self, name):
        self._expect(":")
        counts = self.scope.counts
        symbol, kick = self._declare((name, counts[name]), "label"), self.kick
        counts[name] += 1
        return lambda: kick.define(symbol(), kick.here())

    # Instructions, macros and pseudo commands

    def _instruction(self, mnemonic):
        extension = ""
        if self._accept("."):
            extension = self._identifier()
            if extension not in EXTENSIONS:
                raise KickError("Unknown extension: " + extension)
        kick, symbol = self.kick, None
        if self._word() and self._adjacent(":"):
            symbol = self._declare(self._identifier(), "label")
            self._next()
        operand, modes = self._operand(), self.cpu[mnemonic]

        def step():
            if symbol:
                kick.define(symbol(), binary("+", kick.here(), 1.0))
            kick.instruction(modes, mnemonic, extension, operand())

        return step

    def _operand(self):
        """The function giving the :class:`Argument` ahead."""
        if self._is("\n", ";", "}", ":"):
            return lambda: Argument(NONE, 0.0)
        kind = IMMEDIATE if self._accept("#") else ABSOLUTE
        if kind == ABSOLUTE and self._is("("):
            at, close = self.at, self._close()
            after, index = self.tokens[close + 1], self._peek(close + 2 - at)
            post = after.text == "," and index.text in ("y", "Y")
            if post or after.text in ("\n", ";", "}", ":"):
                self._next()
                value = self._nested()
                kind = IZEROPAGEY if post else INDIRECT
                if not post and self._accept(","):
                    kind = IZEROPAGEX
                    self._index("x")
                self._expect(")")
                if post:
                    self._load(self.at + 2)
                return lambda: Argument(kind, _plain(value()))
            self._load(at)
        value = self.expression()
        if kind == IMMEDIATE:
            return lambda: Argument(IMMEDIATE, _plain(value()))
        if self._accept(","):
            kind = self._index("x", "y")
            return lambda: Argument(kind, _plain(value()))

        def absolute():
            result = value()
            return result if isinstance(result, Argument) else Argument(ABSOLUTE, _plain(result))

        return absolute

    def _index(self, *names):
        name = self._identifier().lower()
        if name not in names:
            raise KickError("Syntax error")
        return _INDEXED[name]

    def _close(self):
        """The index of the parenthesis that closes the one ahead."""
        depth = 0
        for at in range(self.at, len(self.tokens)):
            depth += (self.tokens[at].text == "(") - (self.tokens[at].text == ")")
            if not depth:
                return at
        raise KickError("Syntax error, expected )")

    def _macro(self, name, owner, root=False):
        target = self._callable("Macro", name, root)
        self._expect("(")
        return self._expansion(target, self._list(self.expression, ")"), owner)

    def _pseudo(self, name, owner):
        target, arguments = self._callable("Pseudo command", name, False), []
        self.ternary = False
        while not arguments or self._accept(":"):
            arguments.append(self._operand())
        self.ternary = True
        return self._expansion(target, arguments, owner, Argument(NONE, 0.0))

    def _expansion(self, target, arguments, owner, default=None):
        kick = self.kick

        def step():
            space, names, scope, steps = target()
            given = kick.arguments(arguments)
            missing = len(names) - len(given)
            valid = not missing if default is None else missing >= 0 or not names and missing == -1
            if not valid:
                raise KickError("Invalid number of arguments")
            given += [(default, False)] * missing
            inner = kick.enter(scope, steps, space, dict(zip(names, given)))
            if owner:
                owner().scope = inner

        return step

    def _definition(self, kind):
        name, scope = self._at_name()
        space = self.root if scope is self.root else self.space
        if self.scope is not self.space:
            raise KickError("Can't define a %s here" % kind.lower())
        self._skip("\n")
        if kind == "Pseudo command":
            names = self._names(":")
        else:
            self._expect("(")
            names = self._list(self._identifier, ")")
        key = (kind, name, len(names)) if kind == "Function" else (kind, name)
        if key in space.callables:
            raise KickError("The %s '%s' is already defined" % (kind.lower(), name))
        outer, self.scope = self.scope, self.space
        saved = self.function, self.embedded
        self.function, self.embedded = kind == "Function", True
        scope = Scope(self.space, local=self.function)
        scope.body = True
        for each in names:
            scope.declare(each, "var")
        space.callables[key] = names, *self._body(scope)
        self.scope, (self.function, self.embedded) = outer, saved

    # Directives

    def _directive(self, name, owner):
        name = _ALIASES.get(name, name)
        if self.function and name not in _FUNCTION_MODE:
            raise KickError("Invalid directive in a function")
        if name in _WIDTHS:
            items, width, kick = self._list(self.expression), _WIDTHS[name], self.kick
            return lambda: kick.data([item() for item in items], width)
        if name in _UNSUPPORTED:
            raise KickError("Unsupported: .%s" % name)
        if name in _MULTILINE:
            self._skip("\n")
        if name in _SCOPED:
            return getattr(self, "_do_" + name)(owner)
        handler = getattr(self, "_do_" + name, None)
        if handler is None:
            raise KickError("Invalid directive")
        return handler()

    def _do_cpu(self):
        name = self._identifier()
        if name not in CPUS:
            raise KickError("Unsupported: .cpu " + name)
        self.cpu = CPUS[name]

    def _do_encoding(self):
        value, kick = self.expression(), self.kick
        return lambda: kick.encode_as(value())

    def _do_text(self):
        value, kick = self.expression(), self.kick
        return lambda: kick.text(value())

    def _do_label(self):
        return self._assignment("label")

    def _do_var(self):
        return self._assignment("var")

    def _do_const(self):
        return self._assignment("const")

    def _assignment(self, kind):
        name, scope = self._at_name()
        value = _null
        if kind != "var" or self._is("="):
            self._expect("=")
            value = self.expression()
        symbol, kick = self._declare(name, kind, scope), self.kick
        if kind != "label":
            return lambda: kick.define(symbol(), value())
        self._accept(";")
        self.owner = symbol
        return lambda: kick.define(
            symbol(), _plain(value(), "a label is expected to be a number value")
        )

    def _do_eval(self):
        return self._evaluated()

    def _evaluated(self):
        """An expression, or a declaration, evaluated for its effect."""
        if self._word() in ("var", "const"):
            return self._assignment(self._next().text)
        value = self.expression()
        return lambda: value() and None

    def _do_enum(self):
        count, kick = itertools.count(), self.kick

        def entry():
            name = self._identifier()
            value = self.expression() if self._accept("=") else _constant(float(next(count)))
            return self._declare(name, "const"), value

        self._join("}")
        self._expect("{")
        steps = self._list_of(entry)
        self._expect("}")
        return lambda: [kick.define(symbol(), value()) for symbol, value in steps] and None

    def _do_define(self):
        names = self._names(",")
        saved, self.function = self.function, True
        scope, steps = self._body()
        self.function = saved
        for name in names:
            if name not in scope.names:
                raise KickError("Define directive doesn't define '%s'" % name)
        symbols, kick = [(name, self._declare(name, "const")) for name in names], self.kick

        def step():
            inner = kick.call(scope, steps)
            for name, symbol in symbols:
                value = inner.names[name].value
                kick.define(symbol(), value.lock() if unlocked(value) else value)

        return step

    def _do_if(self, owner):
        self._expect("(")
        test = self.expression()
        self._expect(")")
        yes, no = self._scoped(self._body(), owner), None
        at = self.at
        self._skip("\n", ";")
        if self._word() == "else":
            self._next()
            no = self._scoped(self._body(), owner)
        else:
            self._load(at)

        def step():
            if condition(test()):
                yes()
            elif no:
                no()

        return step

    def _do_while(self, owner):
        self._expect("(")
        test = self.expression()
        self._expect(")")
        loop = self._loop(test, [])
        return lambda: loop(owner and owner())

    def _do_for(self, owner):
        self._expect("(")
        outer = self.scope
        self.scope = scope = Scope(outer, local=self.function)
        start = [] if self._is(";") else self._list_of(self._evaluated)
        self._expect(";")
        test = self.expression()
        self._expect(";")
        after = [] if self._is(")") else self._list_of(self.expression)
        self._expect(")")
        loop = self._loop(test, after)
        self.scope, enter, where = outer, self._runner(), self.where
        start = [(where, each) for each in start]

        def step():
            symbol = owner and owner()
            enter(scope, [*start, (where, lambda: loop(symbol))])

        return step

    def _loop(self, test, after):
        """The function running a loop for the symbol whose items its bodies are."""
        saved, self.embedded = self.embedded, True
        scope, steps = self._body()
        self.embedded = saved
        enter = self._runner()

        def loop(owner):
            items = []
            while condition(test()):
                items.append(enter(scope, steps))
                for each in after:
                    each()
            if owner:
                owner.items = items

        return loop

    def _do_return(self):
        if not self.function:
            raise KickError("Invalid directive outside a function")
        value, kick = self.expression(), self.kick
        return lambda: kick.leave(value())

    def _do_print(self):
        value, kick = self.expression(), self.kick
        return lambda: kick.print(value())

    def _do_error(self):
        value, kick = self.expression(), self.kick
        return lambda: kick.error(True, value)

    def _do_errorif(self):
        test, kick = self.expression(), self.kick
        self._expect(",")
        value = self.expression()
        return lambda: kick.error(test(), value)

    def _do_break(self):
        if not self._is("\n", ";", "}"):
            self.expression()

    def _do_watch(self):
        self.expression()
        for _ in range(2):
            if self._accept(",") and not self._is(","):
                self.expression()

    def _do_pc(self):
        return self._origin()

    def _origin(self):
        if not self._accept("*="):
            self._accept("*")
            self._expect("=")
        address, kick = self.expression(), self.kick
        name = self._next().text[1:-1] if self.token.kind == "str" else "Unnamed"
        virtual = self._word() == "virtual" and bool(self._next())
        return lambda: kick.start(address(), name, virtual)

    def _do_memblock(self):
        name, kick = self.expression(), self.kick
        return lambda: kick.start(kick.here(), name(), False)

    def _do_pseudopc(self):
        address, kick = self.expression(), self.kick
        self._open()
        top, self.top = self.top, False
        steps = self._statements(True)
        self.top = top
        return lambda: kick.relocated(address(), steps)

    def _do_zp(self):
        self._open()
        saved, self.zero_page, self.top = (self.zero_page, self.top), True, False
        steps, kick = self._statements(True), self.kick
        self.zero_page, self.top = saved
        return lambda: kick.execute(steps)

    def _do_align(self):
        value, kick = self.expression(), self.kick
        return lambda: kick.align(value())

    def _do_fill(self):
        return self._fill(1)

    def _do_fillword(self):
        return self._fill(2)

    def _filled(self, items):
        """``(count, scope, values)`` of a fill's arguments, the values over ``i``."""
        count = self.expression()
        self._expect(",")
        outer, self.scope = self.scope, Scope(self.scope, local=True)
        self.scope.declare("i", "const")
        listed = items and self._accept("[")
        values = self._list(self.expression, "]") if listed else [self.expression()]
        scope, self.scope = self.scope, outer
        return count, scope, values

    def _fill(self, width):
        (count, scope, values), kick = self._filled(True), self.kick

        def step():
            for row in kick.series(count(), scope, values):
                kick.data(row, width, 32)

        return step

    def _do_lohifill(self, owner):
        (count, scope, values), kick, where = self._filled(False), self.kick, self.where

        def parts(size):
            owner().scope = fields = owner().scope or Scope(None)
            for name, offset in (("lo", 0.0), ("hi", float(size))):
                if name not in fields.names:
                    fields.declare(name, "part")
                kick.define(fields.names[name], binary("+", kick.here(), offset))

        def step():
            rows = [value for (value,) in kick.series(count(), scope, values)]
            if owner:
                kick.execute([(where, lambda: parts(len(rows)))])
            for shift in (0.0, 8.0):
                kick.data([binary(">>", kick.clipped(value), shift) for value in rows], 1)

        return step

    def _do_import(self):
        kind = self._identifier()
        if kind == "source":
            if self.token.kind != "str" or self._peek().text not in ("\n", ";", "}"):
                raise KickError("Unsupported: .import source of an expression")
            name = self._next().text[1:-1]
            return self._import(self.preprocessor.file(name, self.where))
        if kind not in ("binary", "c64", "text"):
            raise KickError("Unsupported: .import " + kind)
        values, kick = self._list_of(self.expression), self.kick
        if len(values) > 3:
            raise KickError("Invalid argument")
        where, find = self.where, self.preprocessor.find
        return lambda: kick.load(kind, *(value() for value in values), find=find, where=where)

    def _do_importonce(self):
        raise KickError("Unsupported: .importonce, use #importonce")

    def _do_function(self):
        self._definition("Function")

    def _do_macro(self):
        self._definition("Macro")

    def _do_pseudocommand(self):
        self._definition("Pseudo command")

    def _enter_space(self, close):
        name = self._identifier()
        if self.scope is not self.space:
            raise KickError("Can't define a new namespace here")
        outer, top = self.space, self.top
        self.space = self.scope = space = outer.child(name)
        if close:
            self._open()
            self.top = False
        steps, kick = self._statements(close), self.kick
        self.space, self.scope, self.top = outer, outer, top
        return lambda: kick.run_in(space, steps)

    def _do_namespace(self):
        return self._enter_space(True)

    def _do_filenamespace(self):
        if not self.top:
            raise KickError("Unsupported: .filenamespace inside a block")
        return self._enter_space(False)


def _null():
    return None


def _constant(value):
    return lambda: value


def _plain(value, what="a Command Argument Value must be an integer"):
    if isinstance(value, (float, Unknown)):
        return value
    raise KickError("The value of " + what)
