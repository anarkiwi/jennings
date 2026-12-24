"""Assemble sources and link a binary using a ca65-style command line."""

import argparse
from pathlib import Path
from . import assemble


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-D", action="append", default=[])
    parser.add_argument("-I", action="append", default=[])
    parser.add_argument("-C", type=Path)
    parser.add_argument("-S", type=lambda n: int(n.replace("$", "0x"), 0), default=0)
    parser.add_argument("-o", type=Path)
    parser.add_argument("--cpu", choices=("6502", "6502X"), default="6502X")
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args(argv)
    defines = {}
    for option in args.D:
        name, _, value = option.partition("=")
        defines[name] = int(value or "1", 0)
    config = args.C.read_text() if args.C else None
    outputs = assemble(args.sources, config, args.S, defines, args.I, args.cpu, progress=True)
    for filename, data in outputs.items():
        if filename == "%O":
            if not args.o:
                parser.error("missing -o")
            path = args.o
        else:
            path = Path(filename)
            if not path.resolve().is_relative_to(Path.cwd()):
                parser.error("output outside working directory")
        path.write_bytes(data)


if __name__ == "__main__":
    main()
