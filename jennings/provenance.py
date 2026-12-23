"""Backward value slices over instruction fetches and physical CPU transfers."""

from functools import cache

import numpy as np
from cloudchaymber.flow.semantics import deps


@cache
def _definitions(register):
    """Register definitions, including control instructions with implicit stack effects."""
    implicit = {0x40} if register in ("C", "Z", "I", "D", "V", "N") else set()
    if register == "SP":
        implicit = {0, 0x20, 0x40, 0x60}
    if register == "I":
        implicit.add(0)
    return np.array([op in implicit or register in deps(op)[0] for op in range(256)])


class Values:
    """Index a complete ordered trace. See docs/api.md for the column contract."""

    def __init__(self, history, accesses, ram, *, external=()):
        self.history, self.accesses = history, accesses
        self.cycles = history["cycle"].astype(np.int64, copy=False)
        self.ops = history["bytes"][:, 0]
        self.ram = np.asarray(ram, dtype=bool)
        if self.ram.shape != accesses.shape or np.any(np.diff(self.cycles) <= 0):
            raise ValueError("expected aligned mappings and strictly increasing fetch cycles")
        if np.any(np.diff(accesses["cycle"].astype(np.int64)) < 0):
            raise ValueError("accesses out of order")
        self.registers = {}
        stores = np.flatnonzero(self.ram & accesses["write"])
        self.stores = stores[np.argsort(accesses["addr"][stores], kind="stable")]
        self.addresses = accesses["addr"][self.stores]
        self.external = external

    def _writer(self, index):
        event = self.accesses[index]
        addr = int(event["addr"])
        if not self.ram[index]:
            return None
        lo = self.addresses.searchsorted(addr)
        hi = self.addresses.searchsorted(addr, "right")
        stores = self.stores[lo:hi]
        pos = stores.searchsorted(index)
        if not pos:
            return None
        previous = int(stores[pos - 1])
        store = self.accesses[previous]
        if event["value"] != store["value"]:
            return None
        if len(self.external) > 0:
            cycles = self.external["cycle"]
            other = self.external[
                cycles.searchsorted(store["cycle"]) : cycles.searchsorted(event["cycle"])
            ]
            if np.any(other["addr"] == addr):
                return None
        return previous

    def _before(self, register, index):
        if register not in self.registers:
            self.registers[register] = np.flatnonzero(_definitions(register)[self.ops])
        writes = self.registers[register]
        pos = writes.searchsorted(index)
        return int(writes[pos - 1]) if pos else None

    def _slots(self, index):
        """Bind semantic load/store slots only when the complete bus shape matches."""
        events = self.accesses
        cycle = self.cycles[index]
        lo = events["cycle"].searchsorted(cycle)
        hi = (
            events["cycle"].searchsorted(self.cycles[index + 1])
            if index + 1 < len(self.cycles)
            else len(events)
        )
        rows = [
            k
            for k in range(int(lo), int(hi))
            if events["start"][k] == cycle and not events["dummy"][k]
        ]
        outputs, slots = deps(int(self.ops[index]))
        if len(rows) != len(slots) or any(events["write"][k] != s[0] for k, s in zip(rows, slots)):
            return outputs, {}
        return outputs, {s[1]: k for k, s in zip(rows, slots)}

    def _store(self, event):
        start = self.accesses["start"][event]
        i = int(self.cycles.searchsorted(start))
        if i == len(self.cycles) or self.cycles[i] != start:
            return None
        _, slots = self._slots(i)
        return next(((i, slot) for slot, k in slots.items() if k == event), None)

    def origin(self, event):
        """Return definitions reaching one store, keyed by (history index, output)."""
        row = self.accesses[event]
        if not row["write"] or row["dummy"]:
            raise ValueError("expected a non-dummy store")
        root = self._store(event)
        if root is None:
            return {}
        pending, result = [root], {}
        while pending:
            key = pending.pop()
            if key in result:
                continue
            i, output = key
            outputs, slots = self._slots(i)
            sources = result[key] = {}
            if output not in outputs:
                sources[output] = None
                continue
            for source in sorted(outputs[output], key=str):
                parent = None
                if isinstance(source, str):
                    prior = self._before(source, i)
                    if prior is not None:
                        parent = (prior, source)
                elif source in slots:
                    k = slots[source]
                    writer = self._writer(k)
                    source = ("read", k)
                    if writer is not None:
                        parent = self._store(writer)
                sources[source] = parent
                if parent is not None:
                    pending.append(parent)
        return result
