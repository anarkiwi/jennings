"""The memory a pass assembles into."""

from .runtime import WIDTH, Block, select
from .values import ENCODINGS, UNKNOWN, KickError, Unknown, encode, integer, number, text

ENCODING = "screencode_mixed"


class Memory:
    """The memory blocks and the address, ``None`` while it is unknown, where the next byte
    goes. ``pending`` names the unresolved value that the step being run has met."""

    def __init__(self):
        self.pc, self.pending, self.passes = None, None, 0
        self.encoding, self.encoded = ENCODING, False
        self.relocating = self.measured = False
        self.instructions, self.modes = 0, {}
        self.block, self.blocks = None, []

    def _unknown(self, name="Value"):
        self.pending = name
        return UNKNOWN

    def here(self):
        if self.pc is None:
            return self._unknown("The address")
        if self.pc >> 31:
            raise KickError("The address is too large")
        return float(self.pc)

    def clipped(self, value):
        return value if isinstance(value, Unknown) else float(integer(value, 32))

    def emit(self, data):
        self.block.data += data
        if self.pc is not None:
            self.pc += len(data)

    def _move(self, address):
        self.pc = None if isinstance(address, Unknown) else integer(address, 32)
        if self.pc is not None and self.pc < 0:
            raise KickError("Memory address may not be negative!")

    def start(self, address, name, virtual):
        """Begin a memory block."""
        if self.relocating:
            raise KickError("You can't start a new memoryblock in pseudo pc mode")
        self._move(address)
        if isinstance(name, Unknown):
            raise KickError("The name must be known in the first pass")
        self.block = Block(self.pc, text(name), virtual)
        self.blocks.append(self.block)

    def align(self, page):
        if isinstance(page, Unknown) or self.pc is None:
            self._unknown("The address")
            self.pc, self.measured = None, False
            return
        page = integer(page)
        if page < 1:
            raise KickError("Page size must be positive.")
        self.emit(bytes(-self.pc % page))

    def data(self, values, width, bits=64):
        """Emit numbers, cast to integers of ``bits``."""
        for value in values:
            if isinstance(value, Unknown):
                self._unknown()
                value = 0.0
            self.emit((integer(value, bits) & (1 << 8 * width) - 1).to_bytes(width, "little"))

    def text(self, value):
        if isinstance(value, Unknown):
            self._unknown()
            self.pc, self.measured = None, False
        else:
            self.emit(encode(text(value), self.encoding))

    def encode_as(self, name):
        if name not in ENCODINGS:
            raise KickError("Invalid encoding: " + text(name))
        self.encoding, self.encoded = name, True

    def load(self, kind, name, offset=0.0, length=None, *, find, where):
        """Import a ``binary``, ``c64`` or ``text`` file."""
        offset = integer(number(offset))
        try:
            data = find(text(name), where).read_bytes()[2 if kind == "c64" else 0 :]
            if kind == "text":
                data = data.decode("utf-8")
        except UnicodeDecodeError:
            raise KickError("Unsupported: %s is not UTF-8" % text(name)) from None
        if offset < 0:
            raise KickError("Offset can't be negative")
        end = len(data) if length is None else offset + integer(length)
        if length is not None and not offset <= end <= len(data):
            raise KickError("File is too short for the desired length")
        data = data[offset:end]
        self.emit(encode(data, self.encoding) if kind == "text" else data)

    def instruction(self, modes, mnemonic, extension, argument):
        """Assemble one instruction; a size chosen for an unknown value holds in later passes."""
        value, index = argument.value, self.instructions
        self.instructions += 1
        mode = select(modes, mnemonic, extension, argument, self.modes.get(index))
        width = WIDTH[mode]
        if isinstance(value, Unknown):
            self._unknown()
            self.modes[index], value = mode, 0.0
        elif mode == "rel":
            value = 0.0 if self.pc is None else value - self.pc - 2
            if not -128 <= integer(value) <= 127:
                raise KickError("relative address is illegal (jump distance is too far)")
        operand = integer(value, 32) & (1 << 8 * width) - 1
        self.emit(bytes([modes[mode]]) + operand.to_bytes(width, "little"))
