"""Kick Assembler's tokens and preprocessor."""

import re
from collections import namedtuple
from pathlib import Path

from .values import RAW, KickError

Token = namedtuple("Token", "kind text start where")
Token.__doc__ = """``where`` is ``(file name, line)``; ``text`` is a ``file``'s token list."""

_LEX = re.compile(
    r"""(?P<hash>^[ \t]*\#.*)|[ \t\r\f]+|//.*|(?P<comment>/\*[\s\S]*?\*/)|(?P<nl>\n)
    |(?P<str>@"(?:\\.|[^"\\\n])*"|"[^"\n]*")|(?P<open>@?"|/\*)
    |(?P<char>'(?:\\[\\'nrtbf]|[^\n])')
    |(?P<num>\$[0-9a-fA-F_]+|%[01_]+|[0-9][0-9_]*(?:\.[0-9]+)?)
    |(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<multi>!(?:[A-Za-z_][A-Za-z0-9_]*)?(?:\++|-+))
    |(?P<op>\+\+|--|[-+*/=!<>]=|<<|>>|&&|\|\||[-+*/<>=!~&|^?:;,.()\[\]{}\#@])|(?P<bad>.)""",
    re.MULTILINE | re.VERBOSE,
)
_HASH = re.compile(r"\s*#(\w*)\s*(.*?)\s*$")
_COMMENT = re.compile(r'("[^"]*")|/\*.*?\*/|//.*')
_IMPORT = re.compile(r'([^"]*?)\s*"([^"]*)"')
_CONDITION = re.compile(r"\s*(\w+|&&|\|\||[!()])")
_ESCAPE = re.compile(r"\\(\$[0-9a-fA-F]{2}|.)")
_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'"}
_ARITY = {"else": 0, "endif": 0, "importonce": 0, "define": 1, "undef": 1, "if": 1, "elif": 1}
_ARITY.update({"import": 1, "importif": 1})


def unescape(raw):
    def replace(match):
        code = match[1]
        if code[0] == "$":
            return chr(RAW + int(code[1:], 16))
        if code not in _ESCAPES:
            raise KickError("Unknown escape code")
        return _ESCAPES[code]

    return _ESCAPE.sub(replace, raw)


class Preprocessor:
    """Turns source files into tokens under one set of defined symbols."""

    def __init__(self, defines, directories):
        self.defines = set(defines)
        self.directories = list(map(Path, directories))
        self.once = set()

    def find(self, name, where):
        """The path of the file ``name`` read by the source at ``where``."""
        for directory in (Path(where[0]).parent, *self.directories):
            if (directory / name).is_file():
                return directory / name
        raise KickError("Can't open file: " + name)

    def file(self, name, where):
        """The tokens of the source file ``name``, none if it is to be imported once and was."""
        path = self.find(name, where)
        if path.resolve() in self.once:
            return [Token("end", "", 0, where)]
        try:
            return self.tokens(path.read_text(encoding="utf-8"), str(path))
        except UnicodeDecodeError:
            raise KickError("Unsupported: %s is not UTF-8" % name) from None

    def _condition(self, source):
        items = _CONDITION.findall(source)
        if "".join(items) != "".join(source.split()):
            raise KickError("Syntax error")
        items = iter(items + [""])
        token = next(items)

        def level(operators):
            nonlocal token
            if not operators:
                word, token = token, next(items, "")
                if word == "!":
                    return not level("")
                if word == "(":
                    value = level(["||", "&&"])
                    if token != ")":
                        raise KickError("Syntax error")
                    token = next(items, "")
                    return value
                if not word.isidentifier() or word in ("true", "false", "null"):
                    raise KickError("Syntax error")
                return word in self.defines
            value = level(operators[1:])
            while token == operators[0]:
                token = next(items)
                right = level(operators[1:])
                value = value or right if operators[0] == "||" else value and right
            return value

        value = level(["||", "&&"])
        if token:
            raise KickError("Syntax error")
        return value

    def tokens(self, source, name):
        """The tokens of ``source``, conditional text dropped and imports read in place."""
        tokens, line, depth, branches, active = [], 1, 0, [], True
        where = (name, line)
        try:
            for match in _LEX.finditer(source):
                kind = match.lastgroup
                if kind is None:
                    continue
                if kind == "nl":
                    if not depth:
                        tokens.append(Token(kind, "\n", match.start(), where))
                    line += 1
                    where = (name, line)
                elif kind == "comment":
                    line += match[0].count("\n")
                    where = (name, line)
                elif kind == "hash":
                    active = self._directive(match[0], where, branches, active, tokens)
                elif kind == "open":
                    raise KickError("Unterminated string or comment")
                elif active:
                    depth += (match[0] in "([") - (match[0] in ")]")
                    tokens.append(Token(kind, match[0], match.start(), where))
        except KickError as error:
            if error.args[1:]:
                raise
            raise KickError(error.args[0], where) from None
        end = len(source)
        return tokens + [Token("nl", "\n", end, where), Token("end", "", end, where)]

    def _directive(self, text, where, branches, active, tokens):
        """Run one ``#`` line; returns whether the text after it is assembled."""
        text = _COMMENT.sub(lambda match: match[1] or " ", text)
        directive, argument = _HASH.match(text).groups()
        if directive not in _ARITY:
            raise KickError("Unknown preprocessor directive #" + directive)
        if bool(argument) != bool(_ARITY[directive]):
            raise KickError("#%s takes %d argument" % (directive, _ARITY[directive]))
        if directive == "if":
            taken = self._condition(argument)
            branches.append([active, taken, False])
            return active and taken
        if directive in ("elif", "else", "endif"):
            if not branches or directive != "endif" and branches[-1][2]:
                raise KickError("#%s without #if" % directive)
            outer, taken, _ = branches[-1]
            if directive == "endif":
                branches.pop()
                return outer
            now = not taken and (directive == "else" or self._condition(argument))
            branches[-1][1:] = taken or now, directive == "else"
            return outer and now
        if not active:
            return False
        if directive in ("define", "undef"):
            if not argument.isidentifier():
                raise KickError("#%s takes one symbol" % directive)
            (self.defines.add if directive == "define" else self.defines.discard)(argument)
        elif directive == "importonce":
            self.once.add(Path(where[0]).resolve())
        else:
            parts = _IMPORT.fullmatch(argument)
            condition, name = parts.groups() if parts else ("", None)
            if name is None or condition and directive == "import":
                raise KickError("Syntax error")
            if not condition and directive == "importif":
                raise KickError("Unsupported: #importif without a condition")
            if not condition or self._condition(condition):
                tokens.append(Token("file", self.file(name, where), 0, where))
        return True
