"""Backward value slices over instruction fetches and physical CPU transfers."""

from functools import cache, cached_property

import networkx as nx
import numpy as np
from deity_informant_6502 import isa
from deity_informant_analysis.flow.graph import branch_target
from deity_informant_analysis.flow.semantics import deps
from tqdm import tqdm


@cache
def _definitions(register):
    """Register definitions, including control instructions with implicit stack effects."""
    implicit = {0x40} if register in ("C", "Z", "I", "D", "V", "N") else set()
    if register == "SP":
        implicit = {0, 0x20, 0x40, 0x60}
    if register == "I":
        implicit.add(0)
    return np.array([op in implicit or register in deps(op)[0] for op in range(256)])


@cache
def _addressed(op, output):
    """Expand address dependencies transitively through indirect loads."""
    outputs, slots = deps(op)
    inputs = outputs[output]
    for _, slot, address in reversed(slots):
        if slot == output or slot in inputs:
            inputs = inputs | address
    return inputs


def _joins(history, starts, branches):
    """Immediate postdominators on observed PC edges with both conditional exits."""
    pc = history["pc"].astype(np.uint32)
    pairs = pc[:-1] << 16 | pc[1:]
    ends = np.unique(np.append(starts, len(pc))) - 1
    ends = ends[ends >= 0]
    pairs = np.delete(pairs, ends[:-1])
    reverse = nx.DiGraph()
    reverse.add_edges_from((edge & 65535, edge >> 16) for edge in np.unique(pairs).tolist())
    reverse.add_edges_from((-1, end) for end in np.unique(pc[ends]).tolist())
    offsets = history["bytes"][:, 1]
    for key in np.unique((pc[branches] << 8) | offsets[branches]).tolist():
        src, offset = divmod(key, 256)
        reverse.add_edge(branch_target(src, offset), src)
        reverse.add_edge((src + 2) & 65535, src)
    reverse.add_edges_from((-1, n) for n in list(reverse) if n != -1 and not reverse.in_degree(n))
    return nx.immediate_dominators(reverse, -1)


def _controllers(history, starts):
    """Active branch at each branch, join or hosted entry."""
    pc = history["pc"]
    branches = np.array([isa.is_branch(op) for op in range(256)])[history["bytes"][:, 0]]
    joins = _joins(history, starts, branches)
    interesting = np.zeros(65536, bool)
    for src in np.unique(pc[branches]).tolist():
        if joins[src] != -1:
            interesting[joins[src]] = True
    changes = interesting[pc]
    changes[1:] |= branches[:-1]
    changes[0] = True
    entries = set(starts.tolist())
    changes[starts[starts < len(pc)]] = True
    indices = np.flatnonzero(changes)
    current = np.empty_like(indices)
    stack = []
    for k, index in enumerate(tqdm(indices, desc="branch scopes", disable=None)):
        if index in entries:
            stack.clear()
        elif index and branches[index - 1]:
            join = joins[pc[index - 1]]
            if stack and stack[-1][0] == join:
                stack.pop()
            stack.append((join, index - 1))
        while stack and stack[-1][0] == pc[index]:
            stack.pop()
        current[k] = stack[-1][1] if stack else -1
    return indices, current


class Values:
    """Index a complete ordered trace. See docs/api.md for the column contract."""

    def __init__(self, history, accesses, ram, *, external=(), boundaries=()):
        self.history, self.accesses = history, accesses
        self.cycles = history["cycle"].astype(np.int64, copy=False)
        self.ops = history["bytes"][:, 0]
        self.ram = np.asarray(ram, dtype=bool)
        if self.ram.shape != accesses.shape or np.any(np.diff(self.cycles) <= 0):
            raise ValueError("expected aligned mappings and strictly increasing fetch cycles")
        if np.any(np.diff(accesses["cycle"].astype(np.int64)) < 0):
            raise ValueError("accesses out of order")
        self.starts = self.cycles.searchsorted(np.asarray(boundaries, dtype=np.int64))
        if np.any(np.diff(self.starts) < 0):
            raise ValueError("host boundaries out of order")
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
        entry = self.starts.searchsorted(index, "right")
        if pos and (not entry or writes[pos - 1] >= self.starts[entry - 1]):
            return int(writes[pos - 1])
        return None

    @cached_property
    def _control(self):
        return _controllers(self.history, self.starts)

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

    def origin(self, event, *, addressed=False, control=False):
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
            if control:
                changes, active = self._control
                branch = int(active[changes.searchsorted(i, "right") - 1])
                if branch >= 0:
                    sources["control"] = (branch, "PC")
                    pending.append((branch, "PC"))
            inputs = _addressed(int(self.ops[i]), output) if addressed else outputs[output]
            for source in sorted(inputs, key=str):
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
