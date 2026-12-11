"""64 KiB memory images loaded from raw binaries at a load address, with the spans they
occupy and label files in ACME, ld65 ``-Ln`` or plain ``name = $hex`` form."""

import re

from jennings.acme import read_symbol_list

__all__ = ["Image", "parse_address", "read_labels"]

_HEX = re.compile(r"(?:\$|0[xX])?([0-9a-fA-F]+)")
_LD65 = re.compile(r"^\s*al\s+(?:[A-Za-z]:)?([0-9A-Fa-f]+)\s+\.?(\S+)")
_PLAIN = re.compile(r"^\s*([A-Za-z_.@][\w.@]*)\s*=\s*(?:\$|0[xX])?([0-9A-Fa-f]+)\b")


def parse_address(text):
    """Integer of hex ``text`` (``c000``, ``$c000`` or ``0xc000``), ``ValueError`` if not."""
    m = _HEX.fullmatch(text.strip())
    if m is None:
        raise ValueError("not a hex address: %r" % text)
    return int(m[1], 16)


def read_labels(text):
    """``{name: address}`` of a label file; each line an ACME symbol list entry, an ld65
    ``-Ln`` ``al C:1234 .name`` (or ``al 1234 name``) or a plain ``name = $1234``/``name=0x1234``.
    """
    out = {}
    for line in text.splitlines():
        found = read_symbol_list(line)
        if not found:
            m = _LD65.match(line) or _PLAIN.match(line)
            if m:
                found = {m[2]: int(m[1], 16)} if m.re is _LD65 else {m[1]: int(m[2], 16)}
        out.update((k, v & 0xFFFF) for k, v in found.items())
    return out


class Image:
    """``mem`` (64 KiB ``bytearray``) holding the loaded files; ``spans`` the half-open
    ``[lo, hi)`` each occupies."""

    def __init__(self):
        self.mem = bytearray(0x10000)
        self.spans = []

    @property
    def lo(self):
        return self.spans[0][0]

    @property
    def hi(self):
        return self.spans[0][1]

    def merged(self):
        """The union of ``spans`` as sorted disjoint ``[lo, hi)`` pairs."""
        out = []
        for lo, hi in sorted(self.spans):
            if out and lo <= out[-1][1]:
                out[-1][1] = max(out[-1][1], hi)
            else:
                out.append([lo, hi])
        return [tuple(s) for s in out]

    def inside(self, address):
        return any(lo <= address < hi for lo, hi in self.spans)

    def load(self, spec, base=None):
        """Load the raw bytes of ``PATH[@ADDR]`` at ``ADDR`` (``base``, else 0, without one) on
        top of what is loaded."""
        path, _, at = spec.rpartition("@")
        try:
            addr = parse_address(at) if path else base
        except ValueError:
            path, addr = spec, base
        path = path or spec
        with open(path, "rb") as f:
            data = f.read()
        lo = addr or 0
        if lo + len(data) > 0x10000:
            raise ValueError("%s at $%04X runs past $FFFF" % (path, lo))
        self.mem[lo : lo + len(data)] = data
        self.spans.append((lo, lo + len(data)))
        return self
