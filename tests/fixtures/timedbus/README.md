# TimedBus traces

Every `nybulah.simx.TimedBus` operation made by nybulah's timing tests, recorded by
`tools/timedbus_trace.py`, for replay against jennings' timed bus.

## Source

nybulah commit `7c580f6`, exported with `git archive` to `out/nybulah-src`; drive code built
from its Dockerfile (`--target drivecode-bin`) into `out/nybulah-drivecode`; Python 3.12 venv in
`out/nybulah-venv` with numpy, numba, tqdm, py65, pytest and pytest-xdist.

```sh
git -C ../nybulah archive --prefix=nybulah-src/ 7c580f6 | tar -x -C out
docker build --target drivecode-bin -o out/nybulah-drivecode out/nybulah-src
out/nybulah-venv/bin/python tools/timedbus_trace.py --nybulah out/nybulah-src \
    --drivecode out/nybulah-drivecode --clean --verify --query-every 16 --max-ops 2500 \
    --max-ops-for '*test_streams_every_byte_and_sync?300.0-0?=55000' \
    --max-ops-for '*test_lone_bytes_after_an_idle_arrive?True-6.5-15[78]1?=30000'
```

The tests run are those of `tools/timedbus_trace.py`'s `TESTS`: `test_proto_x`, `test_proto_xb`,
`test_proto_srq`, `test_stream`, `test_sdrgap` and `test_hwcheck`. Traces whose ops repeat an
earlier trace's (by file name) are removed; tests that touch no TimedBus have no trace.

## Format

One gzipped JSON lines file per test (`<file>__<test>_<params>.jsonl.gz`, unsafe characters as
`_`); a test's second and later buses go to `.bus<i>.jsonl.gz`. Times are integer ticks, 16 per
microsecond. The first line is the header, then one op per line in call order:

| line | meaning |
| --- | --- |
| `{"test": NODEID, "rise": R, "lines": [1, 2, 16]}` | header: release time in ticks, the lines with edge history |
| `{"op": "source", "src": S, "name": N}` | new source id S: `host`, a drive class name, or `<class>.cia` for a scheduled `(drive, "cia")` source |
| `{"op": "record", "src": S, "value": M, "t": T}` | `TimedBus.record` outside `schedule` (`drive_host` included) |
| `{"op": "schedule", "src": S, "changes": [[T, M], ...], "t": T}` | `TimedBus.schedule`; `t` null is `-inf` |
| `{"op": "level", "t": T, "result": M, "host": H, "peers": P}` | `TimedBus.level`; H the host's lines (ATN read from it), P the OR of untimed devices' lines |
| `{"op": "settles", "t": T, "result": T}` | `TimedBus.settles`; null result is `inf` |
| `{"op": "truncated"}` | the op cap was reached; later ops are absent |

Sources named `<class>.<tag>` keep 64 edges per line, others 16. Every `record` and `schedule`
op is kept until the cap; a `level` or `settles` op whose result equals the previous one of its
kind on that bus is kept once per `--query-every`. Queries do not change bus state, so a trace
replays exactly.

The adapter's poll phase is drawn on the tick grid and the drive's read jitter on multiples of a
tick. Tests whose times still fall off the grid (fractional adapter skew, ppm clock error,
non-integral stream timeouts) have no trace; `--verify` replays every trace on a reference model
and checks each `level` and `settles` result.
