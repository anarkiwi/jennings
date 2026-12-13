"""Observable memory: a store of the address space with per-address read/write callbacks.

py65-compatible ``ObservableMemory``: wrap a subject (list/bytearray/MPU memory)
and register callbacks fired on access to specific addresses, e.g. to trap
writes to a device's registers or synthesise its reads. ``NativeMemory`` is the native
core's banked equivalent, the memory every ``MPU`` runs on.
"""

from collections import defaultdict

# pylint: disable-next=import-error,no-name-in-module
from jennings._core import NativeMemory

__all__ = ["ObservableMemory", "NativeMemory"]


class ObservableMemory:
    def __init__(self, subject=None, addrWidth=16):
        self.physMask = 0x3FFFF if addrWidth > 16 else 0xFFFF
        if subject is None:
            subject = (self.physMask + 1) * [0x00]
        self._subject = subject
        self._read_subscribers = defaultdict(list)
        self._write_subscribers = defaultdict(list)
        self._native = None

    def __setitem__(self, address, value):
        if isinstance(address, slice):
            for n, v in zip(range(*address.indices(self.physMask + 1)), value):
                self[n] = v
            return
        address &= self.physMask
        for callback in self._write_subscribers[address]:
            result = callback(address, value)
            if result is not None:
                value = result
        self._subject[address] = value

    def __getitem__(self, address):
        if isinstance(address, slice):
            return [self[n] for n in range(*address.indices(self.physMask + 1))]
        address &= self.physMask
        final = None
        for callback in self._read_subscribers[address]:
            result = callback(address)
            if result is not None:
                final = result
        return self._subject[address] if final is None else final

    def __getattr__(self, attribute):
        return getattr(self._subject, attribute)

    def _subscribe(self, subscribers, address_range, callback, native):
        address_range = list(address_range)
        for address in address_range:
            callbacks = subscribers[address & self.physMask]
            if callback not in callbacks:
                callbacks.append(callback)
        if self._native is not None:
            getattr(self._native, native)(address_range, callback)

    def subscribe_to_write(self, address_range, callback):
        self._subscribe(self._write_subscribers, address_range, callback, "subscribe_to_write")

    def subscribe_to_read(self, address_range, callback):
        self._subscribe(self._read_subscribers, address_range, callback, "subscribe_to_read")

    def native(self):
        """The :class:`NativeMemory` an ``MPU`` runs this memory on: sharing a writable subject
        of the whole address space, else holding a copy of it, with these observers and any
        subscribed later."""
        if self._native is None:
            try:
                mem = NativeMemory(self._subject, share=True)
            except (TypeError, ValueError, BufferError):
                mem = NativeMemory(bytes(self._subject[:0x10000]))
            for addr, callbacks in self._read_subscribers.items():
                for callback in callbacks:
                    mem.subscribe_to_read([addr], callback)
            for addr, callbacks in self._write_subscribers.items():
                for callback in callbacks:
                    mem.subscribe_to_write([addr], callback)
            self._native = mem
        return self._native

    def write(self, start_address, bytes):
        start_address &= self.physMask
        self._subject[start_address : start_address + len(bytes)] = bytes
