"""Differential test of ``jennings.kickass`` against the real ``KickAss.jar``.

Each source (files or the test cases) is assembled by both; the
.prg, the labels and the printed lines must match, and Kick Assembler's rejections must be
matched. Needs a JDK: one JVM runs ``KickBatch.java`` over all sources of a batch.
"""

import argparse
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

from tqdm import tqdm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

# pylint: disable=wrong-import-position
from kickass_cases import FILES, SOURCES  # noqa: E402
from jennings.kickass import Kick, KickError  # noqa: E402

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("sources", nargs="*", type=pathlib.Path)
    ap.add_argument("--cases", action="store_true", help="compare the test cases")
    ap.add_argument("--record", action="store_true", help="write %s" % EXPECTED.name)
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
