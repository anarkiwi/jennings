"""Bit-level feed: a feed location's bits no address, control transfer or such bit depends on
take no part in a certificate's repeat, and verify checks that they do not."""

import dataclasses

import numpy as np
import pytest

import test_components as T
from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.memory import NATIVE

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

PLAY = T.PLAY

#: A byte counted up every call whose two low bits alone choose a table entry.
MASKED = """
    inc n
    lda n
    and #3
    tax
    lda tab,x
    sta $0400
    rts
n   !byte 0
tab !byte 1, 2, 3, 4
"""

#: A byte rotated right every call whose low bit chooses a branch: every bit reaches it.
ROTATED = """
    lda r
    lsr
    bcc skip
    ora #$80
    ldx #1
    stx $0400
skip
    sta r
    rts
r   !byte $01
"""

#: A counter whose low bit alone chooses a branch, the rest stored as a value.
LOW = """
    inc n
    lda n
    lsr
    bcc skip
    lda #1
    sta $0400
skip
    lda n
    sta $0401
    rts
n   !byte 0
"""


def test_a_masked_counter_repeats_on_the_bits_read():
    ram, s = T.image(MASKED)
    comps = C.learn(ram, PLAY, 64)
    assert comps.masks == {s["n"]: 0x03}
    cert = V.certify(ram, PLAY, 5000, learn=64)
    assert cert.feed == (s["n"],) and cert.masks == ((s["n"], 0x03),)
    assert cert.calls == 4
    assert V.verify(ram, cert) == V.Verdict(True, calls=4)
    assert V.verify(ram, cert, taint="classes").ok
    acc, edges = T.seen(ram, 256)
    assert set(V._access_keys(cert.accesses).tolist()) == acc
    assert set(V._edge_keys(cert.edges).tolist()) == edges


def test_a_mask_leaving_out_a_bit_an_address_reads_is_rejected():
    ram, s = T.image(MASKED)
    cert = V.certify(ram, PLAY, 5000, learn=64)
    acc, edges = T.seen(ram, 2)
    narrow = dataclasses.replace(
        cert,
        masks=((s["n"], 0x01),),
        preperiod=0,
        period=2,
        accesses=V._accesses(np.array(sorted(acc))),
        edges=V._edges(np.array(sorted(edges))),
    )
    for taint in ("calls", "classes"):
        got = V.verify(ram, narrow, taint=taint)
        assert got.failed == "address", got
        assert "tainted by $%04X" % s["n"] in got.detail


def test_a_rotated_byte_keeps_every_bit():
    ram, s = T.image(ROTATED)
    comps = C.learn(ram, PLAY, 64)
    assert s["r"] in comps.feed and s["r"] not in comps.masks
    cert = V.certify(ram, PLAY, 5000, learn=64)
    assert cert.masks == () and cert.calls == 8
    assert V.verify(ram, cert).ok


def test_a_mask_on_a_rotated_byte_is_not_autonomous():
    ram, s = T.image(ROTATED)
    cert = V.certify(ram, PLAY, 5000, learn=64)
    acc, edges = T.seen(ram, 2)
    low = dataclasses.replace(
        cert,
        masks=((s["r"], 0x01),),
        preperiod=0,
        period=2,
        accesses=V._accesses(np.array(sorted(acc))),
        edges=V._edges(np.array(sorted(edges))),
    )
    got = V.verify(ram, low)
    assert got.failed in ("repeat", "autonomy"), got


def test_a_masked_feed_byte_holds_every_value_its_masked_bits_allow():
    ram, s = T.image(LOW)
    cert = V.certify(ram, PLAY, 5000, learn=64)
    assert cert.masks == ((s["n"], 0x01),) and cert.calls == 2
    facts = F.Facts(F.accesses(cert), frozenset({PLAY}))
    values, _ = F.data_values(ram, PLAY, cert, facts)
    assert values[s["n"]] == tuple(range(256))
    assert F.widened({1: (2, 5)}, ((1, 0x01),)) == {1: tuple(range(256))}
    assert F.widened({1: (2,)}, ((1, 0x03),)) == {1: tuple(v for v in range(256) if v & 3 == 2)}


def test_bit_masks_follow_dependences_to_a_fixed_point():
    site = (PLAY << 2 | 0) << 26 | 0x10 << 8 | 0x01
    rows = 0x02 << 0  # bit 0 of $10 depends on bit 1 of $11
    got = {
        "bit_sites": np.array([site], np.uint64).tobytes(),
        "bit_deps": np.array([0x10 << 32 | 0x11], np.uint64).tobytes(),
        "bit_rows": np.array([rows], np.uint64).tobytes(),
    }
    assert C.bit_masks(got, (0x10, 0x11, 0x12)) == {0x10: 0x01, 0x11: 0x02, 0x12: 0}
