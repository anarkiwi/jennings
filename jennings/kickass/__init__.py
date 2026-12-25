"""Kick Assembler 5 compatible cross-assembler for the 6502/6510 subset of its sources."""

from pathlib import Path

from tqdm import tqdm

from .lexer import Preprocessor
from .memory import ENCODING, Memory
from .parser import SYSTEM, Parser
from .runtime import ADDRESSES, Block, flatten
from .values import UNKNOWN, Hashtable, KickError, Unknown, boolean, integer, text, unlocked

__all__ = ["Kick", "KickError", "assemble"]

_UNLOCKED = "An unlocked list or hashtable can't be used with an unresolved value"


class _Return(Exception):
    """Carries a function's result out of its body."""


class Kick(Memory):
    """Assemble the Kick Assembler source ``source``, imports relative to the path ``name`` or
    in ``libdirs``. ``defines`` are preprocessor symbols, ``variables`` the ``cmdLineVars``."""

    def __init__(self, source, name="<source>", libdirs=(), defines=(), variables=None):
        super().__init__()
        self.variables = Hashtable({}).put(*(x for pair in (variables or {}).items() for x in pair))
        self.where, self.printed = (name, 1), []
        self.scopes, self.origins, self.late, self.initial = [], {}, set(), {}
        self.scope = self.unresolved = None
        self.mutable = self.learned = False
        self.entered = self.executed = self.running = 0
        try:
            preprocessor = Preprocessor(defines, (".", *libdirs))
            parser = Parser(self, preprocessor)
            self.steps, self.root = parser.program(preprocessor.tokens(source, name)), parser.root
        except (KickError, RecursionError) as error:
            raise self._located(error, parser.where) from None

    def _located(self, error, where=None):
        if isinstance(error, RecursionError):
            error = KickError("Too deeply nested")
        message, where = error.args if len(error.args) > 1 else (error.args[0], where or self.where)
        return KickError("%s:%d: %s" % (*where, message))

    def run(self, progress=False):
        """Pass until a pass has read only known values; the values a pass learns are those the
        next one reads."""
        with tqdm(unit="pass", disable=not progress) as progress_bar:
            while not self.passes or self.unresolved:
                if self.unresolved and not self.learned:
                    where, name = self.unresolved
                    raise KickError("%s:%d: %s can't be resolved" % (*where, name))
                try:
                    self._pass()
                except (KickError, RecursionError) as error:
                    raise self._located(error) from None
                progress_bar.update()
        return self

    def _pass(self):
        self.entered = self.instructions = self.executed = 0
        self.learned, self.unresolved, self.printed = False, None, []
        self.pc, before, self.encoded = 0x2000, self.encoding, False
        self.initial = {False: ENCODING, True: before}
        self.block = Block(self.pc, "Default", False)
        self.blocks = [self.block]
        self.run_in(self.root, self.steps)
        self.passes += 1

    def image(self):
        """``(start, bytes)`` of the memory blocks that are not virtual, gaps zero."""
        return flatten(self.blocks)

    def output(self):
        """The ``.prg`` file: the image after its load address."""
        start, data = self.image()
        return (start & 0xFFFF).to_bytes(2, "little") + data

    def symbols(self):
        """``{name: value}`` of the labels, those in scopes and namespaces as ``outer.inner``."""

        def walk(scope, prefix):
            for name, symbol in scope.labels():
                if symbol.kind == "label":
                    yield prefix + name, integer(symbol.value)
                if symbol.scope:
                    yield from walk(symbol.scope, prefix + name + ".")

        return dict(walk(self.root, ""))

    def symbol_file(self):
        """The ``-symbolfile`` text, a source that defines the labels."""

        def walk(scope, indent):
            for name, symbol in scope.labels():
                line = ".namespace " + name
                if symbol.kind == "label":
                    line = ".label %s=$%x" % (name, integer(symbol.value, 32) & 0xFFFFFFFF)
                yield indent + line + (" {" if symbol.scope else "")
                if symbol.scope:
                    if not symbol.scope.body:
                        yield from walk(symbol.scope, indent + "  ")
                    yield indent + "}"

        return "".join(line + "\n" for line in walk(self.root, ""))

    # Running steps

    def execute(self, steps):
        """Run ``steps`` where a list that can still change must not meet an unresolved value."""
        outer = self.pending, self.mutable, self.where, self.encoding
        for where, step in steps:
            if where[0] != SYSTEM:
                self.where = where
            self.evaluate(step)
            if self.pending and self.mutable:
                raise KickError(_UNLOCKED)
        self.pending, self.mutable, self.where, encoding = outer
        if not self.encoded:
            self.encoding = encoding

    def evaluate(self, step):
        """The result of ``step``, which may find values that need another pass. Up to the first
        ``.encoding`` that pass has the encoding the one before ended with, as in Kick Assembler,
        which evaluates again only what was not resolved."""
        index, self.pending, self.mutable = self.executed, None, False
        self.running = index
        self.executed += 1
        if not self.encoded:
            self.encoding = self.initial[index in self.late]
        result = step()
        if self.pending:
            self.late.add(index)
            self.unresolved = self.unresolved or (self.where, self.pending)
        return result

    def arguments(self, values):
        """``(value, whether it is a list a variable holds open)`` of a macro's arguments, each
        evaluated on its own."""
        given = []
        for each in values:
            value = self.evaluate(each)
            given.append((value, self.mutable and unlocked(value)))
        self.pending = None
        return given

    def run_in(self, scope, steps):
        outer, self.scope = self.scope, scope
        self.execute(steps)
        self.scope = outer

    def enter(self, template, steps, parent=None, given=None):
        """Run ``steps`` in the instance of ``template`` that this execution has in every pass."""
        parent = parent or self.scope
        if self.entered == len(self.scopes):
            self.scopes.append((template, template.instance(parent)))
        known, scope = self.scopes[self.entered]
        self.entered += 1
        if known is not template or scope.parent is not parent:
            raise KickError("Unsupported: passes that run different statements")
        self._give(scope, given)
        self.run_in(scope, steps)
        return scope

    def call(self, template, steps, parent=None, given=None):
        """Run the ``steps`` of a function's block in a new instance of ``template``."""
        outer, self.scope = self.scope, template.instance(parent or self.scope)
        scope = self.scope
        self._give(scope, given)
        for self.where, step in steps:
            step()
        self.scope = outer
        return scope

    def _give(self, scope, given):
        for name, (value, held) in (given or {}).items():
            symbol = scope.names[name]
            symbol.value, symbol.open, symbol.stamp = value, held, self.passes

    def function(self, template, steps, parent, given):
        where, scope = self.where, self.scope
        try:
            self.call(template, steps, parent, given)
            result = None
        except _Return as returned:
            result = returned.args[0]
        self.where, self.scope = where, scope
        return result

    def leave(self, value):
        raise _Return(value)

    def read(self, symbol):
        """The value of ``symbol``, ``None`` for a field of a scope that has not been run."""
        if symbol is None:
            return self._unknown()
        value = symbol.value
        if symbol.kind == "namespace":
            raise KickError("A namespace has no value")
        if symbol.kind not in ADDRESSES and symbol.stamp != self.passes:
            raise KickError("Reference to a not yet defined symbol")
        if isinstance(value, Unknown):
            self.pending = "Value"
        elif symbol.open:
            self.mutable = True
        return value

    def define(self, symbol, value):
        if symbol.kind in ADDRESSES:
            if symbol.stamp == self.passes:
                raise KickError("Unsupported: a label defined by each of several scopes")
            if isinstance(value, Unknown):
                return
            if isinstance(symbol.value, Unknown):
                self.learned = True
            elif symbol.value != value:
                raise KickError("Unsupported: a label that moves between passes")
        symbol.stamp = self.passes
        if symbol.kind == "var":
            symbol.store(value)
        else:
            symbol.value = value

    def assign(self, symbol, value):
        if symbol is None or symbol.kind != "var":
            raise KickError("Cannot write to a constant")
        symbol.stamp = self.passes
        symbol.store(value)
        return value

    def series(self, count, template, values):
        """The rows ``values`` make as their ``i`` counts to ``count``."""
        if isinstance(count, Unknown):
            raise KickError("You must be able to determine the size argument in the first pass")
        count = integer(count)
        if count < 0:
            raise KickError("The size of a fill directive can't be negative")
        outer, self.scope = self.scope, template.instance(self.scope)
        index, rows = self.scope.names["i"], []
        index.stamp = self.passes
        for k in range(count):
            index.value = float(k)
            rows.append([value() for value in values])
        self.scope = outer
        return rows

    def relocated(self, address, steps):
        """Run ``steps`` as if at ``address``. Every pass evaluates it, and
        what follows has an address if their size is known, whether or not they have one."""
        if self.relocating:
            raise KickError("You can't nest pseudo pc directives")
        outer, before = self.pc, len(self.block.data)
        self._move(address)
        if self.mutable and self.passes:
            raise KickError(_UNLOCKED)
        if self.origins.setdefault(self.running, address) != address:
            if not isinstance(self.origins[self.running], Unknown):
                raise KickError("Unsupported: a pseudo pc that moves between passes")
        self.relocating = self.measured = True
        self.late.add(self.running)
        self.execute(steps)
        self.relocating = False
        known = outer is not None and self.measured
        self.pc = outer + len(self.block.data) - before if known else None

    def print(self, value):
        self.printed.append(text(value))

    def error(self, test, message):
        if not isinstance(test, Unknown) and boolean(test):
            raise KickError(text(message()))


def assemble(source, name="<source>", libdirs=(), defines=(), variables=None):
    """``(.prg bytes, {label: value})`` of the Kick Assembler source text ``source``."""
    kick = Kick(source, name, libdirs, defines, variables).run()
    return kick.output(), kick.symbols()
