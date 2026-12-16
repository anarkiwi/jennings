"""jennings: dump, search, assemble and run 6502 images."""

import argparse
import re
import sys

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from jennings.image import Image, parse_address, read_labels
from jennings.memory import NativeMemory

__all__ = ["main"]

_PRINTABLE = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in range(256))


class CliError(Exception):
    pass


def _num(text, labels, top=0xFFFF):
    m = re.fullmatch(r"\s*([^+\-\s]+)\s*(?:([+-])\s*(\S+))?\s*", text)
    if m is None:
        raise CliError("bad address: %r" % text)
    try:
        v = labels[m[1]] if m[1] in labels else parse_address(m[1])
        if m[2]:
            v += parse_address(m[3]) * (1 if m[2] == "+" else -1)
    except ValueError:
        raise CliError("bad address or unknown label: %r" % text)
    if not 0 <= v <= top:
        raise CliError("address out of range: %r" % text)
    return v


def _range(text, labels, count):
    """``(lo, hi, count)``: ``LO:HI``/``LO-HI`` half-open, ``LO+N`` N units, bare ``LO``."""
    if ":" in text or "-" in text:
        lo, _, hi = text.partition(":") if ":" in text else text.rpartition("-")
        return _num(lo, labels), _num(hi, labels, 0x10000), None
    if "+" in text:
        lo, _, n = text.rpartition("+")
        if not n.isdigit():
            raise CliError("LO+N wants a decimal N: %r" % text)
        return _num(lo, labels), 0x10000, int(n)
    return _num(text, labels), 0x10000, count


def _span(text, labels, count):
    """``(lo, hi)`` of a byte ``RANGE``: ``LO+N`` and a bare ``LO`` span ``N``/``count`` bytes."""
    lo, hi, n = _range(text, labels, count)
    return lo, hi if n is None else min(hi, lo + n)


def _ranges(args, img, labels, count):
    if args.ranges:
        return [_range(r, labels, count) for r in args.ranges]
    return [(lo, hi, None) for lo, hi in img.merged()]


def _load(args):
    img = Image()
    try:
        img.load(args.image, None if args.base is None else parse_address(args.base))
        for spec in args.overlay:
            img.load(spec)
        sources = []
        for path in args.labels:
            with open(path, encoding="latin-1") as f:
                sources.append(read_labels(f.read()))
    except (OSError, ValueError, IndexError) as e:
        raise CliError(str(e))
    labels = {k: v for src in sources for k, v in src.items()}
    for d in args.define:
        name, eq, value = d.partition("=")
        if not eq:
            raise CliError("-D wants NAME=ADDR: %r" % d)
        labels[name] = _num(value, labels)
    return img, labels, {a: name for name, a in labels.items()}


def cmd_hex(img, args, labels, names):
    chars = _PRINTABLE
    w = args.width
    for i, (lo, hi, n) in enumerate(_ranges(args, img, labels, args.count)):
        if i:
            print()
        hi = min(hi, lo + n) if n is not None else hi
        for a in range(lo, hi, w):
            row = img.mem[a : min(a + w, hi)]
            text = "".join(chars[b] for b in row)
            print("%04X  %-*s  %s" % (a, 3 * w - 1, " ".join("%02X" % b for b in row), text))


def cmd_find(img, args, labels, names):
    if args.text is not None:
        pattern = re.escape(args.text.encode("latin-1"))
    else:
        if not args.pattern:
            raise CliError("give a PATTERN or --text")
        digits = re.sub(r"\s+", "", " ".join(args.pattern))
        if len(digits) % 2 or not re.fullmatch(r"(?:[0-9a-fA-F]{2}|\?\?)*", digits):
            raise CliError("bad pattern: %r" % digits)
        pattern = b"".join(
            b"." if digits[i] == "?" else re.escape(bytes([int(digits[i : i + 2], 16)]))
            for i in range(0, len(digits), 2)
        )
    rx = re.compile(b"(?=" + pattern + b")", re.DOTALL)
    for lo, hi in img.merged():
        for m in rx.finditer(bytes(img.mem[lo:hi])):
            print("%04X" % (lo + m.start()))


def cmd_asm(args):
    try:
        org = parse_address(args.org)
        code, found = Assembler(MPU()).assemble_program(args.source, org)
    except (SyntaxError, KeyError, ValueError, OverflowError) as e:
        raise CliError("assembly failed: %s" % e)
    for i in range(0, len(code), 16):
        print("%04X  %s" % (org + i, " ".join("%02X" % b for b in code[i : i + 16])))
    for name, a in found.items():
        print("%s = $%04X" % (name, a))
    if args.output:
        with open(args.output, "wb") as f:
            f.write(code)


def _call(mpu, pc, regs, budget):
    """Call ``pc`` with ``regs`` (A, X, Y) to its RTS: ``(cycles, returned)``."""
    mpu.x, mpu.y = regs[1], regs[2]
    c0, sp0 = mpu.processorCycles, mpu.sp
    if mpu.native:
        mpu.run_to_rts(pc, regs[0], budget)
    else:
        for b in (0x00, 0x01):
            mpu.memory[0x100 | mpu.sp] = b
            mpu.sp -= 1
        mpu.a, mpu.pc, end = regs[0], pc, c0 + budget + 1
        while mpu.sp < sp0 and mpu.processorCycles < end:
            mpu.step()
    return mpu.processorCycles - c0, mpu.sp >= sp0


def _regs(mpu):
    return "A=%02X X=%02X Y=%02X SP=%02X P=%02X" % (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p)


def cmd_run(img, args, labels, names):
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    calls = []
    if args.init is not None:
        a = _num(args.init, labels) & 0xFF if args.init else 0
        calls.append(("INIT", _num("INIT", labels), (a, 0, 0)))
    for spec in args.call:
        addr, *regs = spec.split(":")
        regs = [_num(r, labels) & 0xFF for r in regs] + [0] * (3 - len(regs))
        calls.append((addr, _num(addr, labels), tuple(regs[:3])))
    if args.play:
        _num("PLAY", labels)
    if not calls and not args.play:
        raise CliError("nothing to run: give --call, --init or --play")
    mem = NativeMemory(bytes(img.mem))
    mpu = MPU(memory=mem)
    for name, pc, regs in calls:
        cycles, ok = _call(mpu, pc, regs, args.max_cycles)
        print(
            "%s $%04X  %d cycles%s  %s" % (name, pc, cycles, "" if ok else " (budget)", _regs(mpu))
        )
    if args.play:
        pc, spent, short = labels["PLAY"], [], 0
        for _ in tqdm(range(args.play), desc="PLAY", file=sys.stderr, disable=None):
            cycles, ok = _call(mpu, pc, (0, 0, 0), args.max_cycles)
            spent.append(cycles)
            short += not ok
        print(
            "PLAY $%04X x%d  %d cycles (min %d max %d)%s  %s"
            % (
                pc,
                args.play,
                sum(spent),
                min(spent),
                max(spent),
                " (%d over budget)" % short if short else "",
                _regs(mpu),
            )
        )
    final = bytes(mem[0:0x10000])
    changed = [a for a in range(0x10000) if final[a] != img.mem[a]]
    runs = []
    for a in changed:
        if runs and runs[-1][1] == a:
            runs[-1][1] = a + 1
        else:
            runs.append([a, a + 1])
    for lo, hi in runs:
        data = final[lo : min(hi, lo + 16)]
        print(
            "changed %04X:%04X  %s%s"
            % (lo, hi, data.hex(" ").upper(), " ..." if hi - lo > 16 else "")
        )
    for r in args.dump:
        lo, hi = _span(r, labels, 256)
        for a in range(lo, hi, 16):
            print("%04X  %s" % (a, final[a : min(a + 16, hi)].hex(" ").upper()))


def cmd_info(img, args, labels, names):
    for lo, hi in img.spans:
        print("span    %04X:%04X  (%d bytes)" % (lo, hi, hi - lo))
    if any(lo <= 0xFFFA and hi >= 0x10000 for lo, hi in img.spans):
        for name, at in (("NMI", 0xFFFA), ("RESET", 0xFFFC), ("IRQ", 0xFFFE)):
            print("%-8s$%04X" % (name, img.mem[at] | img.mem[at + 1] << 8))


def _arg(*flags, **kw):
    return flags, kw


_RANGES = _arg("ranges", nargs="*", metavar="RANGE", help="LO:HI, LO-HI, LO+N or LO")
_COMMANDS = {
    "hex": (
        cmd_hex,
        "hex dump",
        [
            _RANGES,
            _arg("-n", "--count", type=int, default=256, help="bytes for a bare LO"),
            _arg("-w", "--width", type=int, default=16),
        ],
    ),
    "find": (
        cmd_find,
        "search for a byte pattern (?? wildcards) or text",
        [
            _arg("pattern", nargs="*", metavar="PATTERN", help='e.g. "8d ?? d4"'),
            _arg("--text"),
        ],
    ),
    "run": (
        cmd_run,
        "call routines to their RTS and report registers and changed memory",
        [
            _arg("--call", action="append", default=[], metavar="ADDR[:A[:X[:Y]]]"),
            _arg("--init", nargs="?", const="", metavar="A", help="call INIT with A (default 0)"),
            _arg("--play", type=int, default=0, metavar="N", help="call PLAY N times"),
            _arg("--max-cycles", type=int, default=1_000_000, help="per call"),
            _arg("--dump", action="append", default=[], metavar="RANGE"),
        ],
    ),
    "info": (cmd_info, "image spans and vectors", []),
}


def _parser():
    image = argparse.ArgumentParser(add_help=False)
    image.add_argument("image", metavar="IMAGE", help="PATH[@ADDR]: raw bytes loaded at ADDR")
    image.add_argument("--base", metavar="ADDR", help="load address of IMAGE without @ADDR")
    image.add_argument("--overlay", action="append", default=[], metavar="PATH[@ADDR]")
    image.add_argument("--labels", action="append", default=[], metavar="FILE")
    image.add_argument("-D", dest="define", action="append", default=[], metavar="NAME=ADDR")
    ap = argparse.ArgumentParser(prog="jennings", description=__doc__.split("\n", maxsplit=1)[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, (fn, text, spec) in _COMMANDS.items():
        p = sub.add_parser(name, parents=[image], help=text, description=text)
        for flags, kw in spec:
            p.add_argument(*flags, **kw)
        p.set_defaults(fn=fn)
    p = sub.add_parser("asm", help="assemble statements (full sources: jennings-acme)")
    p.add_argument("source", help='e.g. "LDA #$01; STA $0300"')
    p.add_argument("--org", default="0")
    p.add_argument("-o", "--output", help="write the raw bytes to OUT")
    p.set_defaults(fn=None)
    return ap


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.fn is None:
            cmd_asm(args)
        else:
            img, labels, names = _load(args)
            args.fn(img, args, labels, names)
    except CliError as e:
        print("jennings: error: %s" % e, file=sys.stderr)
        return 1
    return 0
