"""Map named segments to ld65-style memory regions."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
import re

from .expressions import expression, resolve, tokens


def align(offset, boundary):
    if boundary <= 0 or boundary & (boundary - 1):
        raise ValueError("alignment must be a power of two")
    return (offset + boundary - 1) & -boundary


@dataclass
class Segment:
    data: bytearray = field(default_factory=bytearray)
    address: int | None = None
    patches: list = field(default_factory=list)
    checks: list = field(default_factory=list)

    def location(self, offset):
        if self.address is None:
            raise ValueError("segment not placed")
        return self.address + offset

    def pc(self):
        return partial(self.location, len(self.data))

    def emit(self, width, value, where, order="little", relative=None):
        if callable(value) or relative is not None:
            self.patches.append((len(self.data), width, value, where, order, relative))
            self.data.extend(bytes(width))
        else:
            self.data.extend(value.to_bytes(width, order))

    def relocate(self):
        for value, where, message in self.checks:
            if not resolve(value):
                raise ValueError(f"{where}: {message}")
        for offset, width, value, where, order, relative in self.patches:
            try:
                number = resolve(value)
                if relative is not None:
                    number -= resolve(relative) + 2
                self.data[offset : offset + width] = number.to_bytes(
                    width, order, signed=relative is not None
                )
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{where}: {exc}") from exc


_ATTRIBUTES = {
    "MEMORY": {"start", "size", "file", "fill", "fillval", "define"},
    "SEGMENTS": {"load", "run", "start", "type", "align", "align_load", "define", "optional"},
    "SYMBOLS": {"value", "type"},
}


def parse_config(text, start):
    result = defaultdict(dict)
    text = re.sub(r"#.*", "", text).replace("%S", str(start))
    for group in re.split(r"}", text):
        if not group.strip():
            continue
        name, contents = group.split("{", 1)
        if name.strip() not in _ATTRIBUTES:
            raise ValueError(f"unsupported section {name}")
        section = result[name.strip()]
        for line in contents.split(";"):
            if not line.strip():
                continue
            key, values = line.split(":", 1)
            if key.strip() in section:
                raise ValueError(f"duplicate {key}")
            attrs = {}
            for part in values.split(","):
                attr, value = (x.strip() for x in part.split("=", 1))
                if attr not in _ATTRIBUTES[name.strip()] or attr in attrs:
                    raise ValueError(f"invalid attribute {attr} for {key}")
                attrs[attr] = value.strip('"')
            section[key.strip()] = attrs
    return result


def link(segments, symbols, config):
    """Allocate first, then resolve all patches before returning any output."""

    def number(text):
        return resolve(expression(tokens(text), symbols))

    placements = defaultdict(list)
    for key, rule in config["SEGMENTS"].items():
        if rule.get("type", "rw") not in ("rw", "ro", "bss", "zp"):
            raise ValueError(f"unsupported segment type for {key}")
        for region in dict.fromkeys((rule["load"], rule.get("run", rule["load"]))):
            if region not in config["MEMORY"]:
                raise ValueError(f"unknown region {region}")
            placements[region].append((key, rule))
    blocks = []
    for name, attrs in config["SYMBOLS"].items():
        if attrs.get("type", "export") != "export" or name in symbols:
            raise ValueError(f"invalid symbol export {name}")
        symbols[name] = expression(tokens(attrs["value"]), symbols)
    for name, area in config["MEMORY"].items():
        base = number(area["start"])
        limit = number(area["size"])
        if not 0 <= base <= base + limit <= 65536:
            raise ValueError(f"invalid memory region {name}")
        pos = base
        symbols[f"__{name}_START__"] = base
        symbols[f"__{name}_SIZE__"] = limit
        members = []
        end = base
        for key, rule in placements[name]:
            seg = segments.get(key)
            if seg is None:
                continue
            run = rule.get("run", rule["load"]) == name
            if run and "start" in rule:
                address = number(rule["start"])
            else:
                address = align(pos, number(rule.get("align" if run else "align_load", "1")))
            if address < pos:
                raise ValueError(f"overlap in {key}")
            pos = address + len(seg.data)
            if pos > base + limit:
                raise ValueError(f"{key} exceeds {name}")
            if run:
                seg.address = address
                symbols[f"__{key}_RUN__"] = address
            if rule["load"] == name:
                symbols[f"__{key}_LOAD__"] = address
                symbols[f"__{key}_SIZE__"] = len(seg.data)
                if rule.get("type") not in ("bss", "zp"):
                    members.append((address - base, seg))
                    end = pos
        symbols[f"__{name}_LAST__"] = pos
        if area.get("file", "%O"):
            size = limit if area.get("fill") == "yes" else end - base
            blocks.append((area.get("file", "%O"), size, number(area.get("fillval", "0")), members))
    for name, segment in segments.items():
        if segment.data and segment.address is None:
            raise ValueError(f"unmapped segment {name}")
        segment.relocate()
    outputs = defaultdict(bytearray)
    for name, size, fill, members in blocks:
        data = bytearray([fill]) * size
        for offset, seg in members:
            data[offset : offset + len(seg.data)] = seg.data
        outputs[name].extend(data)
    return outputs
