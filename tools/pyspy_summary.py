"""Summarise a ``py-spy record --native -f raw`` profile of jennings.

Prints the share of samples under each Python function (inclusive), under each ``--stage``
(``name`` or ``name@file``, the innermost on the stack), per leaf (self, Rust generics trimmed)
and with a native leaf. py-spy samples every running thread, so shares are of CPU time.
"""

import argparse
import collections
import re

_FRAME = re.compile(r"^(?P<name>.*) \((?P<file>[^():]+)(?::\d+)?\)$")


def frames(stack):
    """``(name, file)`` of each frame of a collapsed stack, outermost first."""
    out = []
    for f in stack.split(";"):
        m = _FRAME.match(f)
        out.append((m["name"], m["file"]) if m else (f, ""))
    return out


def trim(name):
    """A Rust or C++ name without its generic arguments."""
    depth, out = 0, []
    for ch in name:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def named(frame, spec):
    """Whether ``frame`` is the function ``spec``: ``name`` or ``name@file suffix``."""
    name, _, file = spec.partition("@")
    return frame[0] == name and frame[1].endswith(file)


def native(file):
    """Whether a frame's file is native code."""
    return not file.endswith(".py")


def summarise(lines, stages):
    """``(total, inclusive, stage, leaf, native)`` sample counts of collapsed ``lines``."""
    total, nat = 0, 0
    inc, stage, leaf = collections.Counter(), collections.Counter(), collections.Counter()
    for line in lines:
        stack, n = line.rstrip().rsplit(" ", 1)
        n, fr = int(n), frames(stack)
        total += n
        py = {f"{name} ({file})" for name, file in fr if file.endswith(".py")}
        for key in py:
            inc[key] += n
        at = [max((i for i, f in enumerate(fr) if named(f, s)), default=-1) for s in stages]
        best = max(range(len(stages)), key=at.__getitem__, default=None)
        stage[stages[best] if best is not None and at[best] >= 0 else "(other)"] += n
        name, file = fr[-1]
        leaf[f"{trim(name)} ({file})"] += n
        nat += n if native(file) else 0
    return total, inc, stage, leaf, nat


def main(argv=None):
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw")
    ap.add_argument("--stage", action="append", default=[])
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--rate", type=float, default=47.0)
    opts = ap.parse_args(argv)
    with open(opts.raw, encoding="utf-8") as f:
        total, inc, stage, leaf, nat = summarise(f, opts.stage)
    print(
        f"samples {total} ({total / opts.rate:.1f} s at {opts.rate:g} Hz), native leaf "
        f"{100 * nat / max(total, 1):.1f}%"
    )
    if opts.stage:
        print("-- stage (innermost named on the stack)")
        for k, v in stage.most_common():
            print(f"{100 * v / total:6.1f}% {k}")
    print("-- inclusive, Python")
    for k, v in inc.most_common(opts.top):
        print(f"{100 * v / total:6.1f}% {k}")
    print("-- self (leaf)")
    for k, v in leaf.most_common(opts.top):
        print(f"{100 * v / total:6.1f}% {k[:160]}")


if __name__ == "__main__":
    main()
