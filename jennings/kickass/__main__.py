"""Assemble a source using a Kick Assembler style command line."""

import argparse
import sys
from pathlib import Path

from . import Kick, KickError


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jennings-kickass", description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("variables", nargs="*", metavar=":name=value", help="cmdLineVars entries")
    parser.add_argument("-o", type=Path, help="output file, default SOURCE.prg")
    parser.add_argument("-libdir", action="append", default=[], help="directory to import from")
    parser.add_argument("-define", action="append", default=[], help="preprocessor symbol")
    parser.add_argument("-binfile", action="store_true", help="leave out the load address")
    parser.add_argument("-symbolfile", action="store_true", help="write the labels to SOURCE.sym")
    args = parser.parse_intermixed_args(argv)
    variables = dict(entry.removeprefix(":").partition("=")[::2] for entry in args.variables)
    if not all(entry.startswith(":") and "=" in entry for entry in args.variables):
        parser.error("expected :name=value")
    try:
        source = args.source.read_text(encoding="utf-8")
        kick = Kick(source, str(args.source), args.libdir, args.define, variables).run(True)
        output = kick.image()[1] if args.binfile else kick.output()
    except (KickError, OSError, UnicodeDecodeError) as error:
        print("Error: %s" % error, file=sys.stderr)
        return 1
    for line in kick.printed:
        print(line)
    (args.o or args.source.with_suffix(".bin" if args.binfile else ".prg")).write_bytes(output)
    if args.symbolfile:
        symbols = kick.symbol_file()
        args.source.with_suffix(".sym").write_text(symbols, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
