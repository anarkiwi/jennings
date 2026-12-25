"""Differential test of ``jennings.kickass`` against the real ``KickAss.jar``.

Each source (files, the test cases, or ``--fuzz N`` random programs) is assembled by both; the
.prg, the labels and the printed lines must match, and Kick Assembler's rejections must be
matched. Needs a JDK: one JVM runs ``KickBatch.java`` over all sources of a batch.
"""

import argparse
import json
import os
import pathlib
import random
import re
import shlex
import subprocess
import sys
import tempfile
from functools import partial

from tqdm import tqdm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

# pylint: disable=wrong-import-position
from kickass_cases import FILES, SOURCES  # noqa: E402
from jennings.kickass import Kick, KickError  # noqa: E402
from jennings.kickass.runtime import CPUS  # noqa: E402

JAR = pathlib.Path(os.environ.get("KICKASS_JAR", ROOT / "build" / "KickAss.jar"))
JAVA = os.environ.get("KICKASS_JAVA", "java")
EXPECTED = ROOT / "tests" / "fixtures" / "kickass.json"
_SYMBOL = re.compile(r"\.(label|namespace) (\w+)(?:=\$([0-9a-f]+))?( \{)?|\}")
_LISTED = re.compile(r"\((\S+) (\d+):\d+\) Error: (.*)")
_SINGLE = re.compile(r"Error: (.*)\s+at line (\d+), column \d+ in (\S+)")
_NOT_LABELS = re.compile(r"\.?(?:var|const)\s+@?(\w+)|\.enum\s*\{([^}]*)\}")


def labels(symbol_file):
    """``{dotted name: value}`` of a ``-symbolfile``, namespaces with no value."""
    found, prefix = {}, []
    for kind, name, value, opened in _SYMBOL.findall(symbol_file):
        if not kind:
            prefix.pop()
            continue
        found[".".join(prefix + [name])] = int(value, 16) if value else None
        if opened:
            prefix.append(name)
    return found


def _printed(log):
    lines = log.split("Output pass\n")[-1].split("\n")
    end = next((k for k, line in enumerate(lines) if line.startswith("Writing prg")), len(lines))
    return [line.strip() for line in lines[:end]]


def recorded():
    """The results ``--record`` wrote for the test cases."""
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


def references(sources, jar=JAR, java=JAVA, work=None):
    """What Kick Assembler makes of each source: its .prg, labels and printed lines, or
    ``file:line: message`` if it rejects it. ``work`` is a directory ``java`` can see."""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        cases = [pathlib.Path(tmp) / str(k) for k in range(len(sources))]
        for case, source in zip(cases, sources):
            case.mkdir()
            for name, data in {**FILES, "src.asm": source.encode()}.items():
                (case / name).write_bytes(data)
        listing = pathlib.Path(tmp) / "list"
        listing.write_text("".join("%s\n" % case for case in cases), encoding="utf-8")
        runner = ROOT / "tools" / "KickBatch.java"
        command = [*shlex.split(java), str(runner), str(jar), str(listing), "-symbolfile"]
        subprocess.run(
            [*command, ":x=27", "-define", "GIVEN"], check=True, stdout=subprocess.DEVNULL
        )
        return [_result(case) for case in cases]


def _result(case):
    log = (case / "log").read_text(encoding="utf-8").replace("%s/" % case, "")
    if (case / "rc").read_text(encoding="utf-8") != "0":
        listed, single = _LISTED.search(log), _SINGLE.search(log)
        if listed:
            return "%s:%s: %s" % listed.groups()
        return "%s:%s: %s" % single.group(3, 2, 1) if single else log.strip().split("\n")[-1]
    prg = (case / "src.prg").read_bytes().hex()
    symbols = labels((case / "src.sym").read_text(encoding="utf-8"))
    return [prg, symbols, _printed(log)]


def candidate(source, directory):
    """The same from :class:`jennings.kickass.Kick`, or its error message."""
    name = str(pathlib.Path(directory) / "src.asm")
    try:
        kick = Kick(source, name, (), ["GIVEN"], {"x": "27"}).run()
        printed = [line.strip() for text in kick.printed for line in text.split("\n")]
        return [kick.output().hex(), labels(kick.symbol_file()), printed]
    except KickError as error:
        return str(error)


def difference(source, want, got):
    """How the two results differ, ``None`` if they agree. Kick Assembler's symbol file has the
    constants it could not resolve at once, which are no labels."""
    if isinstance(want, str) or isinstance(got, str):
        if isinstance(want, str) and isinstance(got, str):
            return None
        shown = (what if isinstance(what, str) else "assembles" for what in (want, got))
        return "kickass: %s, jennings: %s" % tuple(shown)
    others = {
        word
        for found in _NOT_LABELS.findall(source)
        for word in re.findall(r"\w+", " ".join(found))
    }
    for name in set(want[1]) - set(got[1]):
        if name.rpartition(".")[2] in others:
            del want[1][name]
    for part, a, b in zip(("prg", "labels", "printed"), want, got):
        if a != b:
            return "%s: %s, jennings %s" % (part, a, b)
    return None


def compare(sources, unsupported=False, **java):
    """``[(source, difference)]`` of the sources on which the two differ, those using something
    jennings says it does not support only on request."""
    with tempfile.TemporaryDirectory() as directory:
        for name, data in FILES.items():
            (pathlib.Path(directory) / name).write_bytes(data)
        found = []
        for source, want in zip(sources, references(sources, **java)):
            got = candidate(source, directory)
            what = difference(source, want, got)
            if what and (unsupported or "Unsupported" not in got):
                found.append((source, what))
        return found


class Program:
    """A random source: labels, scopes, namespaces, expressions of every type, instructions,
    data, macros, functions, pseudo commands, loops and conditions."""

    NUMERIC = ("+", "-", "*", "/", "&", "|", "^", "<<", ">>")
    COMPARE = ("==", "!=", "<", ">", "<=", ">=")

    def __init__(self, rng):
        self.rng = rng
        self.count = 0
        self.scopes = [{"var": [], "label": [], "list": []}]
        self.late = ["late%d" % k for k in range(3)]

    def name(self, kind):
        self.count += 1
        name = "%s%d" % (kind[0], self.count)
        self.scopes[-1][kind].append(name)
        return name

    def known(self, kind):
        return [name for scope in self.scopes for name in scope[kind]]

    def number(self, depth=2, late=True):
        rng, kind = self.rng, self.rng.randrange(18 if depth else 6)
        names = self.known("var") + (self.known("label") + self.late + ["*"] if late else [])
        inner = partial(self.number, depth - 1, late)
        if kind == 0 and names:
            return rng.choice(names)
        if kind == 1:
            return "'%s'" % rng.choice("az@[~ 09Z\\")
        if kind == 2:
            return "%d.%d" % (rng.randrange(100), rng.randrange(1000))
        if kind == 3:
            return "%" + format(rng.randrange(256), "b")
        if kind < 6:
            return rng.choice(["$%x", "%d"]) % rng.choice(
                [rng.randrange(256), rng.randrange(65536)]
            )
        if kind < 11:
            return "%s %s %s" % (inner(), rng.choice(self.NUMERIC), inner())
        if kind == 11:
            return rng.choice(["(%s)", "[%s]", "-%s", "~%s", "<%s", ">%s"]) % inner()
        if kind == 12:
            return "(%s ? %s : %s)" % (self.truth(depth - 1), inner(), inner())
        if kind == 13:
            name, arity = rng.choice(
                [("max", 2), ("min", 2), ("floor", 1), ("round", 1), ("abs", 1), ("sin", 1)]
                + [("twice", 1), ("fact", 1), ("mod", 2), ("sqrt", 1), ("pow", 2), ("cos", 1)]
            )
            arguments = ["mod(%s,7)" % inner() if name in ("fact", "pow") else inner()]
            arguments += ["5"] * (arity - 1)
            return "%s(%s)" % (name, ", ".join(arguments))
        if kind == 14 and self.known("list"):
            return "%s.%s" % (rng.choice(self.known("list")), rng.choice(["size()", "get(0)"]))
        if kind == 15:
            return "%s.size()" % self.string(depth - 1)
        if kind == 16:
            return '"%s".charAt(%d)' % (rng.choice(["abc", "Q#"]), rng.randrange(2))
        return "(%s).number()" % inner()

    def truth(self, depth=1):
        rng = self.rng
        if depth <= 0 or rng.random() < 0.3:
            return rng.choice(["true", "false"])
        kind = rng.randrange(4)
        if kind == 0:
            return "!%s" % self.truth(0)
        if kind == 1:
            return "%s %s %s" % (self.truth(depth - 1), rng.choice(["&&", "||"]), self.truth(0))
        left, right = self.number(depth - 1, False), self.number(depth - 1, False)
        return "%s %s %s" % (left, rng.choice(self.COMPARE), right)

    def string(self, depth=1):
        rng, kind = self.rng, self.rng.randrange(7)
        if kind == 0 and depth > 0:
            return "(%s + %s)" % (self.string(0), self.number(0, False))
        if kind == 1:
            return "to%sString(%s)" % (
                rng.choice(["Hex", "Int", "Binary", "Octal"]),
                rng.choice(["%s", "%s, 6"]) % self.number(0, False),
            )
        if kind == 2:
            return '"%s".substring(1, 3)' % rng.choice(["abcd", "[Z]"])
        if kind == 3:
            return r'@"x\$%02x\"\n"' % rng.randrange(256)
        return '"%s"' % rng.choice(["", "Hello", "az[]@", "// no", "a\\b", "{;}"])

    def operand(self, kinds="#avxyij"):
        value = self.number(self.rng.randrange(3))
        forms = {"#": "#%s", "a": "$%s", "v": "%s", "x": "%s,x", "y": "%s,y", "i": "(%s,x)"}
        forms["j"] = "(%s),y"
        kind = self.rng.choice(kinds)
        if kind == "a":
            return "$%x" % self.rng.randrange(0x10000)
        if kind == "i":
            value = "$%x" % self.rng.randrange(256)
        return forms[kind] % value

    def instruction(self):
        rng, table = self.rng, CPUS["_6502"]
        mnemonic = rng.choice(sorted(table))
        mode = rng.choice(sorted(table[mnemonic]))
        if mode == "rel":
            return "%s *%+d" % (mnemonic, rng.randrange(-120, 120))
        kinds = {"imm": "#", "inx": "i", "iny": "j", "zpx": "x", "abx": "x"}
        kinds.update(zpy="y", aby="y", ind="p")
        kind = kinds.get(mode, "v")
        operand = "" if mode == "imp" else "(%s)" % self.number() if kind == "p" else None
        operand = self.operand(kind) if operand is None else operand
        size = {"z": ".zp", "a": ".abs"}.get(mode[0], "") if rng.random() < 0.3 else ""
        if operand and kind != "p" and rng.random() < 0.1:
            operand = "%s:%s" % (self.name("label"), operand)
        return "%s%s %s" % (mnemonic, size if mode in "zpg zpx zpy abs abx aby" else "", operand)

    def block(self, size, extra=()):
        self.scopes.append({"var": list(extra), "label": [], "list": []})
        lines = ["  " + line for _ in range(size) for line in self.statement()]
        self.scopes.pop()
        return ["{", *lines, "}"]

    def scoped(self, head, size=2, extra=()):
        block = self.block(self.rng.randrange(1, size + 1), extra)
        return [head + " " + block[0], *block[1:]]

    def statement(self):
        rng, kind = self.rng, self.rng.randrange(44)
        deep = len(self.scopes) > 3
        if kind < 3:
            return [self.name("label") + ":"]
        if kind == 3:
            value = self.number()
            return [".label %s = %s" % (self.name("label"), value)]
        if kind in (4, 5):
            value = self.number(2, False)
            return [".%s %s = %s" % (rng.choice(["var", "const"]), self.name("var"), value)]
        if kind == 6:
            value = ", ".join(self.number(1, False) for _ in range(rng.randrange(1, 4)))
            made = rng.choice(["List().add(%s).lock()", "List().add(%s)", "Hashtable().put(0, %s)"])
            value = value.split(", ", maxsplit=1)[0] if "put" in made else value
            return [".const %s = %s" % (self.name("list"), made % value)]
        if kind == 7:
            return [rng.choice(["!:", "!a:", "!: nop", "!a: rts"])]
        if kind == 8:
            return ["bne " + rng.choice(["!-", "!+", "!a-", "!a+", "!--", "!++"])]
        if kind in (9, 10, 11):
            directive = rng.choice([".byte", ".word", ".dword", ".by", ".wo", ".dw"])
            return [
                "%s %s" % (directive, ", ".join(self.number() for _ in range(rng.randrange(1, 4))))
            ]
        if kind == 12:
            values = rng.choice(["i", "i*%s", "[i, %s]", "[%s]", "%s"])
            values = values % self.number(1) if "%" in values else values
            return [".%s %d, %s" % (rng.choice(["fill", "fillword"]), rng.randrange(5), values)]
        if kind in (13, 14):
            return [".text " + rng.choice([self.string(), self.number(1, False)])]
        if kind == 15:
            names = "ascii petscii_mixed petscii_upper screencode_mixed screencode_upper"
            return ['.encoding "%s"' % rng.choice(names.split())]
        if kind == 16:
            return [".print " + rng.choice([self.string(), self.number(), self.truth()])]
        if kind == 17:
            return [".align %d" % rng.choice([1, 2, 7, 16])]
        if kind == 18 and not deep:
            return self.scoped(".pseudopc %s" % self.number(0))
        if kind == 19:
            return ["load(%s, %s)" % (self.number(1), self.number(1))]
        if kind == 20:
            return ["mov %s : %s" % (self.operand(), self.operand("vxyj"))]
        if kind == 21:
            return [
                "%s: .lohifill %d, i*%s" % (self.name("label"), rng.randrange(4), self.number(0))
            ]
        if kind in (22, 23) and not deep:
            return self.scoped(rng.choice(["", "%s:" % self.name("label")]))
        if kind == 24 and not deep:
            return self.scoped(".namespace n%d" % self.count) if len(self.scopes) == 1 else ["nop"]
        if kind in (25, 26) and not deep:
            head = self.scoped(".if (%s)" % self.truth())
            return head[:-1] + self.scoped("} else") if rng.random() < 0.5 else head
        if kind in (27, 28) and not deep:
            head = ".for (var k = 0; k < %d; k++)" % rng.randrange(4)
            return self.scoped(head, extra=["k"])
        if kind == 29:
            name, value = self.name("var"), self.number(1, False)
            change = rng.choice(["%s++", "%s--", "%s += 3", "%s = 7", "%s *= 2", "%s /= 4"]) % name
            return [".var %s = %s" % (name, value), ".eval " + change]
        if kind == 30 and not deep:
            head = ".for (var k = 0, var j = %s; k < 2; k++)" % self.number(0)
            return self.scoped("%s: %s" % (self.name("label"), head), extra=["k", "j"])
        if kind == 31 and self.known("list"):
            name = rng.choice(self.known("list"))
            return [".eval %s.%s" % (name, rng.choice(["add(5)", "remove(0)", "put(0, 5)"]))]
        return [self.instruction()]

    def source(self):
        rng, body = self.rng, []
        while len(body) < 40 and rng.random() < 0.96:
            body += self.statement()
        head = ["*=$%x" % rng.randrange(0x200, 0x9000)] if rng.random() < 0.8 else []
        if rng.random() < 0.3:
            head = ["*=$20 virtual", ".zp { zero: .byte 0 }"] + (head or ["*=$1000"])
        values = [rng.choice(["$%x", "%d"]) % rng.choice([5, 200, 0x1234]) for _ in self.late]
        tail = [".label %s = %s" % pair for pair in zip(self.late, values)]
        return "\n".join(head + body + tail + [_LIBRARY])


_LIBRARY = """\
.function twice(a) { .return a * 2 }
.function fact(n) { .if (n > 1) .return n * fact(n - 1)
  .return 1 }
.macro load(value, target) {
  lda #value
  sta target
again: bne again
}
.pseudocommand mov source : target {
  lda source
  sta target
}
"""
# A loop's head is one piece, so that every program ends.
_PIECES = re.compile(r'\.for \(.*\+\+\)|@?"[^"\n]*"|\$\w+|\w+|\s+|[-+&|=<>!]+|.')
_JUNK = ["", " ", "\n", ";", ":", ",", "(", ")", "[", "]", "{", "}", "+", "-", "!", ".", "#", "@"]
_JUNK += [
    "*",
    "=",
    "x",
    "a",
    "5",
    "$",
    "%1",
    '"',
    "'a'",
    "true",
    ".var",
    "lda",
    ".abs",
    "else",
    "?",
]


def mutant(rng, source):
    """``source`` with one or two of its tokens dropped, doubled, swapped or replaced."""
    pieces = _PIECES.findall(source)
    for _ in range(rng.randrange(1, 3)):
        at = rng.randrange(len(pieces))
        pieces[at] = rng.choice([rng.choice(_JUNK), pieces[at] * 2, rng.choice(pieces)])
    return "".join(pieces)


def programs(seed, count):
    """``count`` random sources, a third of them damaged."""
    rng = random.Random(seed)
    for k in range(count):
        source = Program(rng).source()
        yield mutant(rng, source) if k % 3 == 2 else source


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("sources", nargs="*", type=pathlib.Path)
    ap.add_argument("--cases", action="store_true", help="compare the test cases")
    ap.add_argument("--record", action="store_true", help="write %s" % EXPECTED.name)
    ap.add_argument("--fuzz", type=int, default=0, help="random programs to compare")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=100, help="sources for one JVM")
    ap.add_argument("--keep", type=pathlib.Path, help="directory to save differing sources in")
    ap.add_argument("--unsupported", action="store_true", help="report unsupported sources too")
    ap.add_argument("--jar", type=pathlib.Path, default=JAR)
    ap.add_argument("--java", default=JAVA, help="command that runs a JDK's java")
    ap.add_argument("--work", type=pathlib.Path, help="directory for files java reads and writes")
    args = ap.parse_args(argv)
    java = {"jar": args.jar.resolve(), "java": args.java, "work": args.work}
    if args.record:
        results = references(list(SOURCES.values()), **java)
        EXPECTED.write_text(
            json.dumps(dict(zip(SOURCES, results)), indent=1) + "\n", encoding="utf-8"
        )
        return 0
    sources = [path.read_text(encoding="utf-8") for path in args.sources]
    sources += list(SOURCES.values()) if args.cases else []
    sources += programs(args.seed, args.fuzz)
    bad = []
    with tqdm(total=len(sources), desc="kickass oracle", unit="src") as progress:
        for start in range(0, len(sources), args.batch):
            batch = sources[start : start + args.batch]
            for source, what in compare(batch, args.unsupported, **java):
                tqdm.write("%d: %s" % (len(bad), what))
                if args.keep:
                    args.keep.mkdir(parents=True, exist_ok=True)
                    (args.keep / ("%d.asm" % len(bad))).write_text(source, encoding="utf-8")
                bad.append(source)
            progress.update(len(batch))
    print("%d/%d sources identical" % (len(sources) - len(bad), len(sources)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
