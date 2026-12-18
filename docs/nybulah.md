# nybulah's drive simulator on jennings

`tools/nybulah_sim.py` runs [nybulah](https://github.com/anarkiwi/nybulah)'s drive-simulator
tests twice, once on py65's `MPU` and once with `nybulah.sim.MPU` replaced by jennings', and
reports the outcomes side by side. It never edits or writes into the nybulah checkout.

## Running it

From this repo's root, with the dev image's venv built (`tools/dev.sh build`) and nybulah's
dependencies installed in it:

```sh
DEV_MOUNTS=/scratch/path/to/nybulah tools/dev.sh pip install numpy numba tqdm py65 pytest-timeout
DEV_MOUNTS=/scratch/path/to/nybulah tools/dev.sh python tools/nybulah_sim.py \
    --nybulah /scratch/path/to/nybulah -n 32 --messages
```

Tests that load drive code nybulah does not ship need it built (cc65, nybulah's own
Dockerfile); the tool points `NYBULAH_DRIVECODE` at `out/nybulah-sim/drivecode` when it exists:

```sh
docker build --target drivecode-bin -o type=local,dest=out/nybulah-sim/drivecode \
    /scratch/path/to/nybulah
```

`DEV_MOUNTS` lists host paths `tools/dev.sh` mounts read-only at their own paths.

| Option | Meaning |
|---|---|
| `--nybulah PATH` | nybulah checkout (default `$NYBULAH`, else `../nybulah` beside this repo) |
| `--drivecode DIR` | built drive code for `NYBULAH_DRIVECODE` (default `out/nybulah-sim/drivecode`, used if present) |
| `--tests EXPR...` | pytest paths or node ids relative to the checkout (default: every `tests/test_*.py` that uses `nybulah.sim`, its hosts or the rigs built on them) |
| `--engine jennings\|py65\|both` | engines to run (default both) |
| `-n N` | pytest-xdist workers (default `auto`; `0` runs without xdist) |
| `--timeout S` | per-test limit through pytest-timeout (default 300; `0`: none) |
| `--slow` | include tests marked `slow` (whole-disk simulations), deselected by default |
| `--messages` | print each differing failure's first message line |
| `--compat OPT...` | py65 bridges in `DriveMPU` for diagnosis: `defer-p`, `vars`, `dec-abs-3` (see below) |
| `--out DIR` | where each engine's JUnit XML goes (default `out/nybulah-sim`) |
| `--no-run` | summarize the JUnit XML of the last runs only |

Both runs set `NYBULAH_SIM=py65`, so drives step their `MPU` rather than `nybulah.simfast`'s
compiled 6502, plus `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider` and a
`NUMBA_CACHE_DIR` under `out/nybulah-sim/`, where the JUnit XML goes too. The output is a
Markdown table of passed/failed/skipped per test file and engine, followed by the test ids
failing on one engine only.

## How the MPU is swapped

The jennings run loads the tool as a pytest plugin (`-p nybulah_sim`, `tools/` on
`PYTHONPATH`); its `pytest_configure` sets `nybulah.sim.MPU` to `DriveMPU`, a subclass of
`jennings.devices.mpu6502.MPU`.

nybulah builds `MPU(memory=_Memory(drive))`, a list whose subscripts call `drive.read` and
`drive.write`. `DriveMPU` runs on a `NativeMemory` with every address subscribed for reads
and writes, forwarding to the drive, so data, stack, vector and host accesses see the drive's
decoding (RAM mirrors, ROM, VIAs, CIA, FDC) and every change made to `drive.store` from
Python. Fetches read the core's RAM directly, so `step()` first copies the instruction at PC
(its length from the opcode) from `drive.read` into it.

`DriveMPU` also supplies py65's `stPush`/`stPop`/`stPushWord`/`stPopWord`, which jennings'
`MPU` does not have and `Drive1541.call` uses.

## Known differences

- Registers may not be assigned from inside a memory callback. nybulah's disk model raises SO
  by `mpu.p |= V_FLAG` from a VIA2 access, which raises `RuntimeError` on jennings.
  `--compat defer-p` applies the bits such a write changes after the instruction instead, which
  differs from py65 when the instruction itself then writes V (`BIT`, `ADC`, `SBC`, `PLP`).
- jennings keeps P's B and unused bits set; py65 stores P as assigned.
- `vars(mpu)` holds no registers on jennings (they are properties over the core), so
  `nybulah.simfast`'s state transfer (`vars(mpu).update`) and its tests' snapshots do not reach
  them. `--compat vars` mirrors the registers in `vars(mpu)` after each step and assignment and
  takes back any assigned there before the next access. `DriveMPU` keeps its core and memory in
  slots, so `vars(mpu)` compares equal between two drives in the same state.
- py65 1.2 counts `DEC abs` (`$CE`) as 3 cycles; jennings counts 6. `nybulah.simfast` takes its
  cycle table from py65, so it counts 3 too. `--compat dec-abs-3` counts it as py65 does.
- An exception raised by a memory callback (nybulah's `SimIOWrite`) ends a jennings instruction
  with PC and the cycle count advanced past it; py65 leaves PC one past the opcode and adds no
  cycles.
- Illegal opcodes execute; py65 skips them as two-byte no-ops of zero cycles.
