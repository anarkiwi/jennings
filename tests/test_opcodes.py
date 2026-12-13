"""The canonical opcode and cycle tables: complete and well-formed."""

from jennings.opcodes import CYCLES, EXTRA, ILLEGAL_OPCODES, MODE_LEN, MODE_TOKEN, OPCODES


def test_table_is_complete_and_wellformed():
    assert len(OPCODES) == 256
    assert len(ILLEGAL_OPCODES) == 105
    for op, (mn, mode) in OPCODES.items():
        assert 0 <= op <= 255
        assert mode in MODE_LEN and mode in MODE_TOKEN
        assert isinstance(mn, str) and mn


def test_cycle_tables_are_complete():
    assert len(CYCLES) == len(EXTRA) == 256
    jams = {op for op, (mn, _) in OPCODES.items() if mn == "JAM"}
    assert len(jams) == 12 and {CYCLES[op] for op in jams} == {0}
    assert {EXTRA[op] for op, (_, mode) in OPCODES.items() if mode == "rel"} == {2}
