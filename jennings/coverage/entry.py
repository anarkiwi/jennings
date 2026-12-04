"""The stub a routine is entered through with given registers (docs/facts.md#entry-registers)."""

#: Opcodes of :func:`stub`.
_LDX, _LDY, _LDA, _PHA, _PLP, _JMP = 0xA2, 0xA0, 0xA9, 0x48, 0x28, 0x4C


def stub(pc, regs):
    """The code that jumps to `pc` with `regs` ``(A, X, Y, P)``: X and Y loaded, P pushed and
    pulled once A holds its value, so that its calls are those of `pc` entered with them."""
    a, x, y, p = (int(r) & 0xFF for r in regs)
    return bytes([_LDX, x, _LDY, y, _LDA, p, _PHA, _LDA, a, _PLP, _JMP, pc & 0xFF, pc >> 8 & 0xFF])


def entered(image, at, code):
    """The flat `image` with `code` (:func:`stub`) at `at`."""
    out = bytearray(bytes(image)[:0x10000])
    if not 0 <= at <= len(out) - len(code):
        raise ValueError("the stub lies within the image")
    out[at : at + len(code)] = code
    return bytes(out)
