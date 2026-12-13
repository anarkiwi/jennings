# Coverage

`jennings.coverage` records which bytes a 6502 program executed, which way each branch
went, and which data bytes it read or wrote. Recording lives in the engine VM
(`CoverageVM`), so deity-informant's drivers (`run_sub`, `run_irq`, `run_irq_driven`)
are covered as well as `CoverageMPU.step`. On top of the recording sit coverage.py
reporting (listings or ELF/DWARF sources), a static self-modifying-code and interrupt-vector
analysis with test obligations, `explain` for branches that only went one way, and a pytest
plugin.

```bash
pip install jennings[coverage]   # numpy, coverage.py, pyelftools, tqdm
```

## Walkthrough: the sequencer fixture

[`tests/fixtures/sequencer`](#fixture) is a three-voice tone sequencer built with llvm-mos.
Build it (or use the committed `sequencer.bin.elf`), run song 0, and report:

```bash
docker build --target artifacts --output type=local,dest=tests/fixtures/sequencer \
    tests/fixtures/sequencer
```

```python
from jennings.coverage import CoverageMPU, call
from jennings.coverage.elf import load_elf, write_sidecars
from jennings.coverage.explain import explain
from jennings.coverage.report import write_data
from jennings.coverage.smc import analyze, check, write_obligations

mem, syms = load_elf("sequencer.bin.elf")

def song0(mpu):                                  # deterministic driver, reused by explain
    mpu.memory = mem.tolist()
    call(mpu, syms["init"], a=0)
    for _ in range(300):
        call(mpu, syms["play"])

mpu = CoverageMPU()
song0(mpu)
cov = mpu.cov

fx = ("fx_off", "fx_vibrato", "fx_slide", "fx_pulse")   # reached only by RTS dispatch
entries = {syms["init"]: {"a": {0, 1}}, syms["play"]: {}} | {syms[h]: {} for h in fx}
smc = analyze(mem, entries, cov=cov)             # code-byte writers, values, vectors
assert not check(smc, cov)                       # every dynamic code write was predicted

sources = write_sidecars("sequencer.bin.elf", ["init", "play"])   # sequencer.s, freq.c
write_data(cov, sources + [write_obligations(smc, "smc.txt")])
print(explain(song0, cov, smcmap=smc, symbols=syms))
```

```bash
coverage report -m      # with the .coveragerc below: sequencer.s, freq.c and smc.txt
```

`sequencer.s` shows the portamento code as missing and `voice+9` (`lda slide,x; beq vibrato`)
as a partial branch; `smc.txt` lists the self-modified operand obligations. `explain`
says why the branch never fell through:

```
voice+9: only taken (record 50432)
  constant A at init_voice+12
  constant X at voices
  slide set by init_voice+20
  slide also written by fx_slide ...
```

`slide` only ever held init's `lda #0`, and the never-executed `fx_slide` handler is the
other writer, so a test that plays song 1 (whose patterns use effect `$92`) covers the
branch. Interrupt-driven code adds vector obligations ([Interrupts](#interrupts)); the
[pytest plugin](#pytest-plugin) records each test's coverage under its node id.

```python
from jennings.coverage import CoverageMPU, CoverageMap, EXEC, call, one_way

mpu = CoverageMPU(pc=0x0800)          # drop-in MPU; mpu.cov survives reset()
...                                   # load code, mpu.step() / mpu.irq() / mpu.nmi()
call(mpu, 0x1000, a=0, counter=(0x0300, 64))  # run to RTS; $0300 = instructions // 64 & $FF before each
cov = mpu.cov
executed = (cov.flags & EXEC).nonzero()[0]
one_way(cov, mpu.memory)              # {(branch pc, target never taken)}
cov.save("run.npz")
total = CoverageMap.load("a.npz")
total |= CoverageMap.load("b.npz")    # OR flags, add hits, union the sets

from deity_informant import lift
from deity_informant.vm import run_sub
from jennings.coverage import CoverageVM
vm = CoverageVM(mem)                  # any PcodeVM driver
run_sub(vm, 0x1000, {}, lift)
vm.cov
```

## CoverageMap

| field | meaning |
|---|---|
| `flags` | `uint8[65536]`, OR of the flags below per address |
| `hits` | `uint32[65536]`, executions of the instruction starting at each address |
| `edges` | `{(src, dst)}` dynamic control transfers: `JMP (ind)`, `RTS`, `RTI`, `BRK` |
| `entries` | `{(vector, target)}` interrupts taken through `CoverageMPU.irq`/`nmi` |
| `variants` | `{(pc, bytes)}` instructions run with a written byte (bytes little-endian) |
| `defuse` | `{(writer, cell, pc)}` code or pointer bytes used at `pc` whose last store was at `writer` |
| `image` | `uint8[65536]`, 1 where an instruction ran with none of its bytes written |
| `chains` | `{(pointer, previous target or -1, target)}` every vector consumption (IRQ, NMI, BRK, `JMP (ind)`) |

| flag | value | set on |
|---|---|---|
| `EXEC` | 1 | an executed opcode byte (JAM included) |
| `OPERAND` | 2 | the operand bytes of an executed instruction |
| `TAKEN` | 4 | a conditional branch that branched |
| `FALLTHRU` | 8 | a conditional branch that did not branch |
| `READ` | 16 | a data byte loaded by an instruction |
| `WRITE` | 32 | a data byte stored by an instruction |

Branch direction comes from the opcode's tested flag, so a zero-offset branch is still
classified. `READ`/`WRITE` cover the instruction's own data accesses (including `PHA`/`PHP`
pushes and `PLA`/`PLP` pulls) and the pointer bytes read by `JMP (ind)` (with the NMOS
page wrap), `BRK`, and taken IRQ/NMI entries; opcode fetch and the return-address/status
stack traffic of `JSR`/`RTS`/`RTI`/`BRK` and interrupt entry are not flagged.
`CoverageVM.last_writer` (`int32[65536]`, -1 for the image) tracks the last instruction to
store each byte (the `JSR` or `BRK` for the return address and status it pushes, and the
vector address, e.g. `$FFFE`, for an IRQ/NMI frame), which `variants`, `defuse` and `image` are built from; a consumed pointer
byte that was written adds a `defuse` record whose `pc` is the `JMP (ind)` or `BRK`, or the
handler for IRQ/NMI. `CoverageVM.vector_target` holds the last target taken through each
pointer, the previous target of the next `chains` record. `save` writes one `.npz`;
`CoverageMap.load` reads it back (files without the newer keys load with them empty).

`call(mpu, addr, a=0, x=0, y=0, max_steps=1_000_000, counter=None)` pushes the sentinel
`RETURN` and steps until it returns there; with `counter=(address, steps)`, the byte at
`address` holds `n // steps & $FF` before the `n`-th instruction, so code polling a
hardware counter there terminates. There is no default address: the caller names it.

`jennings.coverage.cfg` holds the static flow helpers: `successors(mem, pc)`,
`instruction_bytes(mem, starts)` (`bool[65536]` of every byte of the instructions starting
in the mask `starts`, wrapping at `$FFFF`), `control_operands(mem, starts)` (the operand
bytes of the branches, `JMP`s and `JSR`s among them, wrapping likewise), `STOPS` (the opcodes
after which control never reaches the next instruction: `BRK`, `RTI`, `RTS`, the JAMs and
both `JMP`s), `return_edges(mem, succ, calls)` (`{rts: {return
sites}}` from `succ` `{pc: [pcs]}` and `calls` `{callee: {return sites}}`, nested `JSR`s
skipped to their return site), `control_dependence(edges, exit_=-1)` (`{node: {branch}}` by
postdominators with a virtual exit after every sink) and `one_way(cov, mem)`.

## Reporting

`coverage report/html/xml/lcov` (with `--fail-under`) work on 6502 code through the
`jennings.coverage.plugin` coverage.py plugin. A reported source `prog.s` needs a sidecar
`prog.s.jcov`; `Listing` produces both from memory, entry points and a `CoverageMap`, and
`write_data` turns a `CoverageMap` into coverage.py branch data.

```python
from jennings.coverage.listing import Listing
from jennings.coverage.report import write_data

listing = Listing.disassemble(mpu.memory, [0x0800], mpu.cov, ranges=[(0x0800, 0x0FFF)])
listing.write("prog.s")                       # prog.s + prog.s.jcov
write_data(mpu.cov, "prog.s")                 # .coverage-6502
write_data(mpu.cov, "prog.s", suffix=True, context="test_a")   # per-process, for combine
```

`write_data` erases a new data file on its first write; to add several contexts to one file
pass the same open `coverage.CoverageData` as `data=`.

```ini
# .coveragerc
[run]
plugins = jennings.coverage.plugin
data_file = .coverage-6502
branch = True
```

```bash
coverage combine                  # merge suffixed .coverage-6502.* files
coverage report -m --fail-under=90
coverage html; coverage lcov
```

`Listing.disassemble` decodes by recursive descent from the entry points, every executed
address, and the targets of `cov.edges` and `cov.entries`, so code reached only through
`JMP (ind)` or RTS dispatch is listed. Branches continue to both successors, `JMP abs` to its
target, `JSR` to the next instruction with the callee as a new entry; `RTS`, `RTI`,
`JMP (ind)`, `BRK` and `JAM` exit. Executed instruction starts are always listed, even when
they overlap; statically found starts that overlap listed bytes are dropped. Bytes inside
`ranges` that no instruction covers become non-executable `.byte` rows. `names={address: name}`
override the `L%04X` labels; `inside=[(lo, hi)]` limits static descent to instructions wholly
inside those inclusive spans (targets elsewhere are left undecoded).

### Computed transfers

`Listing.disassemble(..., resolve=True)` also decodes code reached only through table entries
a run never took (`jennings.coverage.resolve`). It is opt-in because even when a run executed
every table target, an unbounded index can find a valid-looking target in data the run never
touched.

```python
listing = Listing.disassemble(mem, entries, cov, ranges=[(0x1000, 0x1FFF)], resolve=True)
listing.resolved                  # [[transfer, target]], statically resolved edges
```

| step | rule |
|---|---|
| transfers | `JMP (ind)`, `RTS`, `RTI`, and `JMP`/`JSR`/branches with an operand byte that `cov` saw written or a decoded unexecuted store may write (`abs,X`/`abs,Y` stores: base..base+255) |
| paths | every backward path of at most 16 instructions over the static predecessors, stopping at entries, callees, dynamic-edge targets and `JSR` returns; RTS/RTI paths must push |
| constants | image bytes inside `ranges` (all memory without `ranges`) not written, outside the stack page |
| forward run | `vsa.step` from unknown A/X/Y/flags with a fixed SP; stores go to a path overlay, loads read the overlay, else constants, else any value; a branch narrows its flag-origin register to the path's direction (`CMP #n`/`BCS`, `BEQ`, ...) |
| splits | an indexed load whose value reaches the transfer (backward slice over registers and the addresses each step accessed; the index registers of such loads are followed separately, so a load that only computes an index stays a set) splits the state per index value unless its least byte is written data, so a target's low and high bytes come from one entry |
| table extent | splits in index order: leading splits reading code or non-constant bytes are skipped; the first other one starts the table (none if it reads another load's base or first byte), the next one not overlapping it sets the stride (2 for an interleaved word table); the table ends at the first split on the stride reading code, a non-constant byte, a byte the table took, or another load's base or first byte (a split table's low column ends at its high column) |
| targets | each split ending in a single target; it is decoded only if its whole descent stays inside the image with documented opcodes other than `BRK`, overlaps no listed instruction at another alignment, and covers no table byte, byte the run read but never wrote or executed, written opcode byte or referenced object start |

Resolution repeats on the transfers of newly decoded code. A target that is not otherwise
listed gets a label and the trailing comment `; resolved from $XXXX` naming its transfers;
lines it reaches carry no mark, and all resolved edges, including those to listed code, are
in `resolved`. Bounds come only from the path (masks, shifts, compares, the image values of
constant bytes it reads); an index read from a variable is unbounded, so a dispatch indexed
by a command byte lists every entry up to the table's end.

Tables the resolver cannot bound or find are given by hand: `Listing.disassemble(...,
tables=[(lo, hi, n, stride, high)])` decodes from the words of each split table and keeps its
bytes as data. `resolve.split_table(mem, lo, hi, n, stride=1, high=None)` gives a table's
`(words, cells)`: word `k` has its low byte at `lo + stride * k` and its high byte at
`hi + stride * k`, or `high` for every word.

The sidecar is JSON and independent of how the source was produced:

| key | rows | meaning |
|---|---|---|
| `lines` | `[line, address]` | instruction start addresses of each executable line |
| `arcs` | `[from, to]` | static arcs; `(-L, L)` enters at line `L`, `(L, -L)` leaves from it (a branch to its own line also uses `(L, -L)`) |
| `transitions` | `[address, mask, from, to]` | arc `(from, to)` ran when `flags[address] & mask` and line `to` executed |

`write_data` also adds each dynamic edge whose ends both map to lines. A branch line has two
exits, so a branch seen going one way is a partial branch, and the missing arc message names
both lines with their addresses.

## Sources from ELF/DWARF

`jennings.coverage.elf` reports the original assembly and C of a program built with debug
line tables (e.g. llvm-mos `-g`, whose `.elf` sits beside the binary).

```python
from jennings.coverage import CoverageMPU, call
from jennings.coverage.elf import load_elf, write_sidecars
from jennings.coverage.report import write_data

mem, syms = load_elf("prog.elf")              # 64K image of PT_LOAD segments, {symbol: address}
mpu = CoverageMPU(memory=mem.tolist())
call(mpu, syms["init"], a=0)                  # run a subroutine to its RTS
for _ in range(300):
    call(mpu, syms["play"])
sources = write_sidecars("prog.elf", ["init", "play"])       # <source>.jcov per source file
write_data(mpu.cov, sources)
```

Every instruction start inside a DWARF row's range `[address, next row address)` maps to the
row's line (line-0 rows continue the previous line), so a C line usually owns several
addresses. Arcs come from each instruction's static successors (`jennings.coverage.cfg`):
flow within a line adds no arc, a branch or jump back into its own line is `(L, -L)`, flow
with no successor in the same source exits `(L, -L)`, and the given entries, `JSR` callees
and starts with no static predecessor (e.g. RTS-dispatch targets) enter `(-L, L)`. DWARF
paths under the compilation directory (`/work` in the llvm-mos SDK container) resolve against
`root` (default: the ELF's directory); `write_sidecars` skips sources that do not exist.

`call` pushes the return address `RETURN - 1` and steps until the subroutine returns to
`RETURN` at the caller's stack depth, raising `RuntimeError` after `max_steps`.

### Fixture

`tests/fixtures/sequencer` is an original three-voice tone sequencer (`sequencer.s`, with the
note-to-frequency helper in `freq.c`) writing each voice's registers to an output device at
`$B400`: `init` (A = song) at `$1000`, `play` at `$1003`.
It uses self-modifying pattern/sequence pointers and voice register offsets, a PHA/PHA/RTS
effect dispatch, vibrato only in song 0 and portamento only in song 1. It is built for
llvm-mos' platform-neutral `mos-common` target; the committed raw `sequencer.bin` (loaded at
`$1000`) and `sequencer.bin.elf` are rebuilt reproducibly with the llvm-mos SDK image, and CI
fails if they differ:

```bash
docker build --target artifacts --output type=local,dest=tests/fixtures/sequencer \
    tests/fixtures/sequencer
```

## Static SMC analysis

`jennings.coverage.smc.analyze` finds, without running the program, every instruction that can
write each code byte and the values the byte can hold.

```python
from jennings.coverage.smc import analyze

smc = analyze(mem, {syms["init"]: {"a": {0, 1}}, syms["play"]: {}}, cov=mpu.cov)
smc.cells[syms["seq_rd"] + 1]     # Cell(writers={pc: exact}, values, classes, insns, data_dependent)
smc.unresolved_transfers          # {pc: candidate targets} not followed (e.g. PHA/PHA/RTS tables)
smc.handlers, smc.chain, smc.hazards   # interrupt vectors, see Interrupts
```

Entries are addresses or `{addr: {"a": values, ..., "irq": bool}}`; unlisted registers and
flags may hold anything. Each entry runs with SP `sp` (default `$FD`, as `call` leaves a fresh
MPU) under a `call` frame (or an interrupt frame), and its return to `RETURN` is an exit.
`cov` resolves transfers from a `CoverageMap`: each observed edge `(src, dst)` in `cov.edges`
whose `dst` is a candidate of the unresolved transfer at `src` is followed with the state
propagated from `src` (for RTS the state at `src` with SP+2 and its return addresses popped,
likewise for RTI and `JMP (ind)`), and each interrupt in `cov.entries` enters its target in
interrupt context with the frame attributed to the vector. This runs inside the fixpoint, so
transfers in newly reached code resolve too. Only executed addresses and edge/interrupt
targets that remain unreached afterwards are entered in an unknown context (any registers, SP
and stack); their stores and loads are correspondingly imprecise.

**Domain** (`jennings.coverage.vsa`). A value of `w` bytes is the exact set of integers it may
hold (a `256**w`-bit mask); each pcode op is evaluated over the product of its input sets with
the semantics of `PcodeVM`, and `step` adds the JSR/RTS/RTI/BRK stack traffic, so on singleton
sets it is the concrete machine. Operand bytes enter through the `prov` bindings of
`deity_informant.lifter.template`, so a self-modified operand contributes every value its bytes
may hold.

**Fixpoint.** One joined state per instruction address and innermost pending return address,
so a subroutine's states stay apart per call site: register sets, the bytes written along the
paths since entry (others read the global set `VS(m)` = image byte ∪ every value any store may
put at `m`), the return addresses pushed by JSR/BRK/entry, tracked by offset above SP through
pushes and pulls, and flag origins. A flag origin records, for a branch flag set as a function
of one A/X/Y register value with scalar operands (`CPX #3`, `DEX`, `LDA mem`, ...), the
register values that give 0 and 1; a branch on the flag narrows the register on each side, so
`X` stays `{0, 1, 2}` in a `DEX`/`BPL` voice loop. A key absent on either side of a join is
dropped. Growth of `VS` re-evaluates the instructions that read it; flags are sets, so a branch
on a singleton flag has one feasible direction (`branches`).

**Control flow** never follows computed data. Successors are static targets, RTS/RTI returns to
addresses pushed by JSR/BRK/entry (the calling site of the state), the variants of code bytes
that the image or constant stores put there, and observed edges from `cov`. Any other target or
opcode is recorded in `unresolved_transfers`/`unresolved_opcodes` with its candidates (observed
targets stay listed there); a store whose address set is all of 64K is in `unresolved_stores`
and changes no value set.

**Stack pushes** are store sites: JSR and BRK push their return address (and status) at the SP
set, and an interrupt handler's frame is a store site of its vector address (any byte), the
writers `CoverageVM.last_writer` records, so code in the stack page stays consistent under
`check`.

**Cells.** For every written code byte: its writers (`exact` when the byte is the store's only
target), `values` = `VS`, `classes` (`var` opcode, `ctrl` operand of JMP/JSR/branch/JMP (ind),
`addr` operand of a memory-mode instruction, `imm` immediate) and the instructions it belongs
to. `values` is exact unless `data_dependent` (a writer stores a computed value), where it is a
sound superset.

### SMC obligations

`obligations(smc)` turns the cells into test obligations: for every cell and writer, the
writer's value was executed or, for a vector byte, consumed (`def`, a `defuse` record); for
code cells that are not `data_dependent`, every executable variant was executed (`value`:
`variants`, or for the image byte an `image` run of an instruction covering the cell); every
static interrupt handler was entered (`entry`) and every handler chain edge taken (`chain`,
see [Interrupts](#interrupts)). `write_obligations(smc, "smc.txt", labels)` writes one line per
obligation and a sidecar whose `obligations` table (`[line, kind, cell, a, b]`) `write_data`
evaluates against a `CoverageMap`, so `coverage report --fail-under` gates these obligations
alongside code. `check(smc, cov)` lists dynamic code and vector writes the analysis did not
predict (a writer outside W(cell), or an executed byte outside Var(cell)).

| row kind | holds when (`report.held`) |
|---|---|
| 0 | `(a, cell, *)` in `defuse`: writer `a`'s value at `cell` was used |
| 1 | `cell` was executed holding byte `a` after a code write (`variants`) |
| 2 | the instruction at `b` ran with none of its bytes written (`image`) |
| 3 | `(cell, *, a)` in `chains`: target `a` was taken through pointer `cell` |
| 4 | `(cell, a, b)` in `chains`: target `b` followed target `a` through `cell` |

```python
from jennings.coverage.smc import analyze, check, write_obligations
from jennings.coverage.report import write_data

smc = analyze(mem, entries, cov=mpu.cov)
assert not check(smc, mpu.cov)
write_data(mpu.cov, [write_obligations(smc, "smc.txt", {0x1064: "seq_rd+1"}), "sequencer.s"])
```

## Interrupts

`analyze(..., vectors=VECTORS)` treats the vector bytes (default the 6502's IRQ/BRK `$FFFE`
and NMI `$FFFA`; RAM vectors an OS handler jumps through, the caller adds, e.g.
`vectors=VECTORS + (0x0220,)`) like code bytes: they get cells
with writers, values and class `ctrl` (no `value` obligations). A store to a vector byte is
read against the flow-sensitive state: when its partner byte was written on the same path
the overlay holds the full new vector; a first byte stays pending until the partner write,
a point where an interrupt may be taken (I may be 0), or the entry's exit, and the vector as
then seen is installed. A constant pair (image or constant stores only) becomes an analysed
entry in interrupt context: I=1 and an interrupt frame whose RTI return exits. A
data-dependent vector lands in `unresolved_transfers` at its writers. A vector's image value
becomes a handler once it is analysed code, and a `JMP (ind)` through a vector (an OS
stub) enters its targets as their own handlers.

| `SmcMap` field | meaning |
|---|---|
| `vectors` | the analysed vector addresses |
| `handlers` | `{entry: vectors}` handlers installed by constant pairs or the image |
| `chain` | `{(source, vector, handler)}`: a vector writer reachable from `source` (a handler before its RTI, including callees, or a non-interrupt entry) installs `handler` |
| `hazards` | `[(first_pc, vector, partner_pc or None)]` torn vectors |

A torn vector is a byte written while its partner is not yet written on that path, with an
interrupt possible before the partner write (the first write or a later point has I
possibly 0): the interrupt could take a half-new vector, which is installed as a handler
too. `partner_pc` is None when no path writes the partner. Hazards are reported, not
obligations.

The `entry` obligation of a handler holds once it was taken through its vector; a `chain`
edge from a handler on the same vector holds when that handler's target was followed by the
new one (`chains` record `(vector, source, handler)`), and from any other source when the
handler followed no target or one of that vector's handlers. The writers of vector bytes
carry `def` obligations, held when an interrupt or `JMP (ind)` consumed their value.

```python
from jennings.coverage import CoverageMPU
from jennings.coverage.report import held
from jennings.coverage.smc import analyze, check, obligation_rows

smc = analyze(mem, [init])         # init installs h1 with SEI; h1 -> h2 -> h3 -> h1
mpu = CoverageMPU(memory=mem.tolist(), pc=init)
for _ in range(5):                 # h3's vector write is only consumed by the fifth IRQ
    while mpu.pc != idle:
        mpu.step()
    mpu.irq()
missing = [ob for ob, rows in obligation_rows(smc) if not held(rows, mpu.cov).any()]
assert not missing and not check(smc, mpu.cov) and not smc.hazards
```

`CoverageMPU.irq()`/`nmi()` always enter through the current vector. To make
deity-informant's `run_irq`/`run_irq_driven` follow a rewritten vector, pass
`handler=vector(0xFFFE)` (`from deity_informant import vector`, deity-informant >= 0.6.1),
which reads the vector from `vm.mem` at each entry.

## Explaining partial branches

`jennings.coverage.explain.explain(run, cov, smcmap=None, symbols=None, progress=False)`
answers why a branch only went one way. `run(mpu)` is the deterministic driver that produced
`cov`; it is called again on a fresh `TraceMPU` (a `CoverageMPU` recording each
instruction's loads and stores from `_rd`/`_wr`, its stack pointer and which operand bytes
were written during the run). For every branch with exactly one of `TAKEN`/`FALLTHRU`, the
dynamic backward slice of its condition (`"PC"` in `jennings.dataflow.flow`) is taken at its
last executed instance: walking the trace backward, each record that sets a needed location
replaces it with that output's inputs. Flow templates are cached per instruction bytes and
records that cannot set a needed location are skipped.

The slice follows registers, flags, memory, address dependencies (an indexed load depends on
its index; a pull on SP), self-modified operands (`flow(..., operands=)` ties an operand-built
constant to its bytes, kept only when the run wrote them), the stack traffic of
JSR/RTS/RTI/BRK and interrupt entries (RTI restores the flags from the status byte the
entry pushed), and registers a driver sets between steps (constants at `None`, "driver").

| `Explanation` field | meaning |
|---|---|
| `branch`, `direction`, `index` | branch address, the direction seen, trace record sliced |
| `inputs` | `{location: value}` never set before the branch: bytes read but not written by the run (tune data, initial image) and registers at the first step |
| `constants` | `Constant(pc, loc)`: `loc` set by `pc` from no data input, e.g. `lda #0` |
| `pcs`, `writers` | instructions in the slice; `{address: pcs}` that set its bytes |
| `alternatives` | with `smcmap`: `{address: static writers never executed}`, from `SmcMap.writers` target sets |

`explain` returns an `Explanations` list whose `str` is the compact text
(`format_explanations`, addresses as `label+offset` from `symbols`, e.g. `load_elf`'s).
`slice_of(trace, index, roots=("PC",), initial=None)` slices any record of a `TraceMPU.trace`.
Bytes the driver writes directly into memory between steps count as inputs with the value
read. Alternatives are as precise as the `SmcMap`: code reached through observed transfers
keeps its register values (on the fixture only `fx_slide` is listed for `slide`), while
executed code that `analyze` still had to seed runs in an unknown context, so indexed stores
reachable only from such seeds list every address their index can
reach.

## pytest plugin

`jennings.coverage.pytest_plugin` is registered as a `pytest11` entry point and is inert
unless `pytest --cov6502[=DATAFILE]` (default `.coverage-6502`) is given; importing it does
not load numpy or the engine. The `cov6502` fixture creates or adopts the MPUs a test runs
and names the sources to report:

```python
def test_song1(cov6502):
    mpu = cov6502.mpu(memory=mem.tolist())     # or cov6502.adopt(mpu | vm | cov)
    call(mpu, syms["init"], a=1)
    for _ in range(300):
        call(mpu, syms["play"])
    cov6502.sources(*sources, "smc.txt")        # sidecar-backed sources
```

At teardown the merged maps of the test are written with `write_data` under
`context=<nodeid>` to `DATAFILE.<worker>` (`gwN` under xdist, `main` otherwise); the
controller removes earlier `DATAFILE.*` files at session start. Combine and report with the
plugin's `.coveragerc`:

```bash
pytest -n auto --cov6502
coverage combine && coverage report -m && coverage html --show-contexts
```

## Components and cover calls

`jennings.coverage.components` splits a repeatedly called, input-free routine (a
playroutine) into autonomous components and says how many calls cover everything it can do:
every data access `(pc, read/write, address)` and every control edge. It runs on the native
core.

```python
from jennings.coverage import components as C

comps = C.learn(mpu, play, 12_000)          # NativeMPU, or 64 KiB of RAM
cyc = C.cycles(mpu, play, comps, 1_000_000)  # (preperiod, period) per closure
calls, comps = C.cover_calls(mpu, play, comps, 1_000_000)
```

Each function runs from a flat copy of the state (`machine`: RAM, plus the registers of an
MPU), calling `pc` as `run_to_rts` does (`acc`, `max_cycles`, `remap` as there); a call
that does not return raises.

**census** runs the calls once natively and sorts them into classes by what a `Learner` sees
of each (see [Learning once per class](#learning-once-per-class)), recording the edges, the
instructions that ended a call and the memory written, each with the call it was first seen
in, and optionally `cells` at each call's entry. **learn** takes `cfg.control_dependence` of
the edges over its calls with each call's last instruction leading to the exit (`control`),
then has a `Learner` taint each class's first call, which taints every location (64 KiB of
memory and the registers, `REG + index`) with the entry locations its value came from:

- data, per instruction, from deity-informant's `di-sem` table (`flow.rs`): each opcode's
  dependences on symbolic registers, operand bytes and accesses, from the same lifter
  templates the core is generated from. A load depends on its address and the byte it reads,
  a store's byte on the value stored; `PHA`/`PLA` flow through the stack page, `JSR`/`RTS`/
  `RTI`/`BRK` through their frames;
- control: every output of an instruction also takes the conditions of the branches it is
  directly control dependent on (and its own opcode byte), and a location's store sites
  pass their controlling conditions on at the end of a call, so a store that did not happen
  still makes the location depend on why;
- at entry, a location written by no call is a constant and taints nothing; operand bytes
  are read at fetch, so a self-modified operand or opcode is state. `Remap` applies: a
  redirected read is of the location it reads from, a `ZERO` read is a constant and a
  redirected write writes nothing.

`Components` holds `persistent` (locations some call reads before writing and some call
writes, the stack page and I/O excluded by `exclude`; of the registers only X, Y and the
flags but B), `deps` (each location's end-of-call dependence), `closures` (each sink SCC of
`deps` over the persistent locations with its ancestors: autonomous by construction),
`sites` (`(pc, kind)` to the locations tainting a load's (`LOAD`) or store's (`STORE`)
address, where control goes from `pc` (`CONTROL`): a branch's condition and offset, a
jump's target, an `RTS`/`RTI` frame, an opcode byte, or the byte a data store at `pc` stores
(`VALUE`), as the stored location gets it), `feed` (the persistent locations in any load,
store or control site's taint with their ancestors) and `feeding` (the closures containing
one). A location's dependence on itself is left out of `deps`.

**explicit** gives the explicit flows alone, as `Flows(deps, sites, stored, addressed, gated,
calls)`: it runs `control` for the control dependence and the memory the calls write, then an
explicit `Learner`, in which

- each output takes only its data inputs, from the table's `vals` (`dataflow.flow(...,
  addressed=False)`): a load's value is the byte it reads, not its address. No opcode byte, no
  branch conditions, no store-site conditions at the end of a call: control enters `gated`
  alone;
- a data load (not a stack pull or an operand fetch) of a location no call writes at `pc` is
  the constant `CONST + pc` (`CONST = 0x20000`; `location` names it `#$hhhh`), so a song-table
  read shows where it happened. A constant operand byte still taints nothing, and a `Remap`
  `ZERO` read is the constant 0, tainting nothing.

`Flows.deps` maps each location written to the entry locations and constants its end-of-call
value depends on by data, itself included (`INC c` gives `c` in `deps[c]`); `Flows.sites` is
keyed as `Components.sites`. The `LOAD`/`STORE` taints are the addresses' (an index, not the
table it reads), `CONTROL` keeps the opcode byte, condition, operands and frames, and `VALUE`
is the explicit taint of the stored byte. Pointer bytes or other data loads of constants
feeding an address or a condition appear there as `CONST + pc` too.

Sites are per `pc`, so one store serving three voices (`STA $B400,X`, X = 0, 7, 14) unions
their taints. `stored`, `addressed` and `gated` are per memory location a data store (not a
push, not a `Remap`-suppressed write) reaches, each unioned over every such store of every
call:

- `stored[loc]`: the explicit taint of each byte stored to `loc` (every store, not only the
  call's last, as `deps` has);
- `addressed[loc]`: the taint of each such store's address, what its `STORE` site gets;
- `gated[loc]`: the conditions each store was made under: the union of `cond[br]` over the
  branches `br` it is directly control dependent on that ran in the call, `cond[br]` being
  `br`'s `CONTROL` taint with its own conditions, so nesting is transitive; and, at the end of
  each call, `cond[br]` of each branch `br` a store site of `loc` is control dependent on that
  ran in the call, the implicit flow `learn` puts in `deps` (the branch's last condition in
  the call, so per `pc`).

```python
f = C.explicit(mpu, play, 2_000)
f.sites[(sta_pc, C.VALUE)]   # e.g. {C.CONST + lda_pc}: a table byte, read at lda_pc
f.sites[(lda_pc, C.LOAD)]    # {pos}: the index
f.stored[0xB400]             # {pos}: voice 0's, where f.sites[(sta_pc, C.VALUE)] has all three
f.gated[0xB404]              # {flag}: the condition voice 0's gate register was stored under
```

**trajectory** records the persistent locations at each call's entry natively, one uint8
row per call (`NativeMPU.trajectory`). **cycles** finds each closure's and the feed set's
first repeat `(preperiod, period)` on it (`orbit` is the max preperiod and lcm period of all
the closures) and checks autonomy: equal projections must have equal successors. A conflict
`(t1, t2, cells)` means a dependence learning did not see; `widen` adds the cells that told
the two entries apart, with their ancestors.
Closures are held in `closure_order` (size, then members ascending), a total order on
distinct sets, so their indices never depend on set iteration or the graph library's order,
and `widen` returns its input exactly when it adds nothing: a conflict no persistent cell
explains then ends the widening, and `cover` learns over more calls.

**cycles** runs natively on the columns of the rows (`periods_of`): per column set, a 64-bit
hash per row finds the first repeat (rows equal on the set, checked byte by byte, so a hash
collision is never a repeat), then each column is compared with itself `period` rows on, a
block at a time. Column sets measured once are not measured again while widening.

**cover_calls** widens until there is no conflict and returns the feed set's preperiod plus
period: the state the addresses and control of a call are a function of has then taken every
value it ever takes, so every reachable access and edge has been seen. The taints vouch only
for the paths learning saw, so while that bound exceeds the calls learned from, it learns
again over the bound and repeats. One census of the `limit + 1` calls gives the trajectory
and every relearning (a `Calls`, given as `ran`, is that census run on as far as it needs:
`Calls.repeat` runs one on, doubling, to a cell set's first repeat, `Calls.seen` gives what a
prefix of its calls first saw, the accesses and edges among it, and `Calls.fork` takes its
first calls on under another remap; one recording more cells than the components' persistent
ones serves their rows and those of every relearning's cells it records); a relearning takes the last learner on where the calls between saw no
new edge, exit or written address (so its control dependence and written memory are those of
the longer run), and starts a learner afresh where they did. None means the feed set does not repeat within `limit`. A feed set's period can exceed the calls after which coverage
stops growing when a branch condition reads a long-period component whose both outcomes come
early (a sweep reversing at its bounds): the bound is the one the components prove.

### Learning once per class

A call's class is its sequence of events as the learner's bus sees them: each instruction's PC
and opcode, each followed by its accesses in order, each with its kind (load, store, stack
pull or push, other read or write) and the location it reaches after `remap` (an address, a
`ZERO` read or a suppressed write). Two calls of one class are learned alike:

- everything a `Learner` computes for an instruction is a function of its opcode (the flow
  table), the locations its accesses reach, the taints those locations hold, the control
  dependence of its PC and the memory any call writes. A location's taint at a call's entry is
  its own (or nothing, for memory no call writes), and within the call it is set only by the
  call's own instructions, so by induction over the events every taint, site, condition and
  end-of-call value is the same;
- what is added to the learned state is unioned in (`deps`, sites, `stored`, `addressed`,
  `gated`, edges, exits, locations read first and written), so the second call adds nothing,
  except one thing that is not a function of the call: the implicit flows. A store site's
  controlling branches enter `deps` at the end of every call that ran the branch, from the
  first call that reached the store site on. A repeat therefore adds, for each implicit pair
  `(loc, branch)` learned since its class last ran and each branch the class ran, that
  branch's condition as the class's first call left it. The learner keeps those conditions per
  class and adds exactly these.

So a `Learner` fed a census (`NativeMPU.learn(..., census=...)`) taints each class's first
call, from its entry state (the registers and the memory any earlier call modified, kept by
the census with an undo log of first writes), and for each later call adds only the implicit
flows it would. Its result equals running every call (`test_learning_each_class_once_is_learning_every_call`).
Class identity is exact: calls are hashed, and equal hashes compared event by event.

A read of memory no call writes taints nothing whatever its address (and in explicit mode is
the constant of its PC), and that memory is never persistent, so the learner coarsens the
census classes: it makes each such read alike (one read of a constant, by its kind), the
written memory being its own `written` and the census' own, and taints the first call of each
coarse class. A song read at an advancing pointer then learns as one class
(`Learner.classes` counts them).

The control dependence and written memory are of all the calls learned from, so a learner
over `n` calls is taken on to `m` only when calls `n` to `m` see no new edge, exit or written
address. Edges and accesses alone do not decide what a call teaches: a call can take only
edges and accesses seen before and still combine them into a path no call took, making a
new dependence (`COMBO` in the tests: `z = y` happens only when bits 7 and 6 of a counter are
both set, after every edge and access has been seen). The class of that call is new, so it is
learned.

`NativeMPU.orbit(..., cells=locations)` hashes only those locations (addresses and
`REG + index`) for the state, e.g. `comps.feed`, where RAM holding stale scratch would not
repeat.

Each taint is an interned sorted set of locations, and every union of two is memoised by the
pair. A memo hit is one probe with an inline key; holding the sets as bitsets over a dense
index of the locations would still probe to intern each gathered set, after copying and
combining its words, so the sets stay as they are.
`python tools/learn_bench.py STATES.pkl... [--dump DIR] [--against DIR]` times both learners on
saved states and compares what they learn with another build's.

### Certificates and their verification

`jennings.coverage.certificate` puts a cover claim in a record that is checked without the
learner that made it.

```python
from jennings.coverage import certificate as V

cert = V.certify(ram, play, 2_000_000)       # a Certificate, a Segmented (below), or an Open
verdict = V.verify(ram, cert)                # Verdict: ok, failed, detail, ...
json.dumps(cert.to_dict()); V.from_dict(d)   # Certificate.from_dict or Segmented.from_dict
V.closure(ram, cert, 20_000_000).ok          # opt-in: run to the whole state's first repeat
```

**certify** learns the components over `learn` calls, follows the feed locations to their
first repeat (`Calls.repeat`) and runs `cover_calls` over twice as many calls, again until it
returns that repeat and those feed locations. The `Certificate` holds only the claim:

| field | |
|---|---|
| `state` | `state_digest`: SHA-256 of the RAM and X, Y, SP, P the calls start from |
| `pc`, `acc`, `max_cycles` | the entry, A at each call, the cycles a call may take |
| `exclude` | `(lo, hi)` address ranges taken to hold no state between calls |
| `remap` | `remap_digest` of the `Remap`'s tables and pointer opcodes, None without one |
| `feed` | the locations every address and control transfer is a function of |
| `masks` | `(location, mask)` of the feed locations of which only the bits of `mask` reach an address, a control transfer or a feed bit that does; the others are whole |
| `preperiod`, `period` | the feed locations at the entry of call `preperiod` are those at the entry of call `preperiod + period`; `calls` is their sum |
| `accesses` | `{(pc, LOAD or STORE): addresses}` of the data accesses of those calls, as each instruction names them (before any remap) |
| `edges` | `(pc, next)` of consecutive instructions within one of those calls |
| `inputs`, `reads` | [input](#inputs) ranges, and `(pc, address)` of the loads of them, kept out of `accesses` |

A `Remap` cannot be read back, so it is identified by the `remap_id` given with it.

**verify** replays the calls from the same state and returns a `Verdict` naming the first
condition that fails (`failed`, with `detail`):

| `failed` | condition |
|---|---|
| `input` | the state's digest and the remap's are the certificate's, the period at least 1 |
| `replay` | every call returns (`trajectory` stops at each RTS, `orbit` sees no jam) |
| `repeat` | the feed locations (each under its mask), SP and B at the entries of calls `preperiod` and `preperiod + period` are equal (`trajectory` rows), and `orbit` hashing those locations finds no repeat before |
| `accesses`, `edges` | every data access and edge `orbit` records over the calls is in the certificate |
| `address`, `control` | no state outside the feed set, nor a bit of a feed location outside its mask, taints the address of a data load or store, or a control transfer (a branch's condition and offset, a jump's target, a return's frame, an opcode byte) |
| `autonomy` | no state outside the feed set, nor a bit outside a mask, taints a feed location's (or SP's or B's) end-of-call value within its mask |
| `inputs` | every load of an input reaches only stores to volatile addresses ([inputs](#inputs)) |

The taint is a `Learner` with no control dependence over every one of the calls, started from
the certified state without a census: each location tainted by data and by its instruction's
opcode and operand bytes. Its memory may be written where the replay stored or in the stack
page; a tainting location is state where the learner's calls did write it (memory by its
`written`, X, Y and the flags by its `persistent`), and otherwise holds one value at every
entry. The learner's edges must be the replay's. `Verdict.accesses` and `Verdict.edges` list
what the certificate has that no replayed call does; `Verdict.assumed` lists the state in
`exclude` that taints an address, a control transfer or a feed location, and every address in
`exclude` outside the stack page that a call loads and that is not an input: the claim holds
where such a load reads what flat RAM holds. The `inputs` check runs where a call loads an
input or an input taints anything; it comes before `address`, `control` and `autonomy`.

Why these conditions give the claim. Take two calls whose feed locations, SP and B are equal
at entry, the first of them among the calls tainted. Memory no tainted call writes is the same
at both, and A is set at each. Instruction by instruction the second call is at the same PC
with the same opcode and operands (their taint is in the feed set or constant), accesses the
same addresses and holds the same value wherever the taint of that value is in the feed set
or constant: each output of an instruction is a function of its inputs, which the taint
unions. So it makes the same accesses, takes the same edges, writes the same addresses and
leaves the same feed locations, SP and B. No control dependence is needed: a location whose
update is skipped under a branch is covered by that branch's condition being in the feed
set. Call `preperiod + period` equals call `preperiod` at entry, so by induction every later
call repeats one of the `period` before it, and writes no address they did not.

**Masks.** The learner taints bits as well as bytes (`Learner(bits=True)`): each location's
bits carry the input bits they came from, by the bit rules of deity-informant's `di-sem`
(an `AND` with a constant keeps its bits, an addition carries only upward, a shift moves
bits, a comparison or flag reaches every bit of its inputs), and every address, control
transfer and end-of-call value names the bits of each location it depends on.
`components.bit_masks` takes the least fixed point of the bits addresses and control
transfers read, through those dependences; a feed location whose mask leaves bits out
repeats on its masked bits (`Calls.repeat` with `masks`). A counter incremented every call
but read as `AND #$07` repeats every 8 calls; a shift register whose low bit feeds the carry
keeps every bit, since each bit reaches the low bit in turn. The proof above holds with
"equal" read as equal under the masks: every address, transfer and masked feed bit is a
function of masked feed bits, which verify checks bit by bit (`_bits_outside`). The values
a masked location holds over the calls bound only its masked bits (`facts.widened`).

What is assumed, not checked:

- the routine has no input but those given as `inputs` ([inputs](#inputs)): a call is
  `run_to_rts` on flat RAM with `A = acc` (and `remap`), so other I/O registers read back what
  was stored and nothing changes between calls;
- the native core is the machine, and `flow.rs` (deity-informant's `di-sem`) names every
  input of each opcode's outputs and addresses, and every input bit of each output bit;
- locations in `exclude` (by default the stack page; the caller adds its I/O ranges) carry
  no state from call to call. `Verdict.assumed` is every such location the claim leans on; where it is empty the
  exclusion assumed nothing. The return frame `run_to_rts` pushes is rewritten at each call
  and is not state.

The calls are tainted in one run per processor, each from the entry a plain replay reaches
it at: a call's taint starts from its own entry, so the runs share nothing and what each
learns per call (sites, dependences, edges, the memory written, the registers read before
written and those written) is unioned. Persistence is not per call: a register one run reads
before writing and another writes is state, so it is taken from those unions.

`verify(..., taint="classes")` taints one call per class instead: a `Census` of the calls
(`census=`, of exactly the certified calls, or one it runs, `taints.classes_of`), each class's first
call restored (`NativeMPU.restore`) and tainted by the same plain learner. Without control
dependence there are no implicit flows, so a second call of a class adds nothing
([Learning once per class](#learning-once-per-class)). The census is checked against the
replay: its data accesses and edges must be the replay's, and each restored first call, run
again into a copy of the census, must fall in its own class, so a census of other calls or a
restore that does not reproduce its call fails the verdict (`"replay"`). What remains trusted
is the census' event-by-event class comparison, which learning trusts too; the default taints
every call and trusts neither.

**closure** is a separate, exact cross-check that does not use the taint: the calls from the
certified state until the whole state repeats or `limit` calls ran, the state being X, Y, SP,
the flags, the stack page and every address the calls store to (a run that stores to an
address outside that set is run again with it), and reports the accesses and edges beyond the
certificate. It runs in stages of four times the calls each, from the start, each stage
`jennings.memo.orbit` ([memo.md](memo.md)), which gives what `NativeMPU.orbit` gives without
emulating what it has seen; tests hold the two equal on the closure. `Closure.calls` counts
write-only memory too (the device registers a play routine stores to, say), so it can exceed a
closure of the feed locations by the calls that first write it, and exceed
`tools/memo_orbit.py`'s count, whose state is all RAM outside the volatile ranges and no
registers.

**Open** is what `certify` returns where the feed locations do not repeat within `limit`
and no [certificate by segments](#certificates-by-segments) is found (`segments` says why):
`calls` entries seen without a repeat, `unrepeated` the sets of mutually dependent feed
locations that did not repeat although everything they depend on did, and `period` the least
common multiple of the periods of the sets that did (with their dependences), which the feed
locations' period is a multiple of. Feed locations that each repeat but not yet together
give no `unrepeated` set and a `period` to set the limit by.

`tools/cover_verify.py --pc ADDR STATE...` certifies and verifies 64 KiB state dumps and
prints calls, seconds and verdicts (`--taint`, `--closure LIMIT`, `--save`; `--segments`
certifies by segments alone, `certificate.by_segments`).

### Certificates by segments

A routine that runs one piece of code once per voice has feed locations that repeat voice by
voice, each with its own period, and together only after the least common multiple of the
periods. `certify` then returns a `Segmented`: the claim that every part of a call has shown
all it can do, each part by a repeat of its own state. It rests on determinism alone: no taint
is used to make it or to check it.

```python
cert = V.certify(ram, play, 2_000_000)       # a Certificate, a Segmented, or an Open
V.verify(ram, cert)                          # checks either
cert.calls, cert.accesses, cert.edges        # as a Certificate has them
cert.cuts, cert.lead, cert.cycles            # where a call is cut, calls left whole, (preperiod, period) per segment
```

**Segments.** A call is cut where it arrives at a PC of `cuts` after its first instruction,
so it is a sequence of segments: from the entry to the first arrival, from each arrival to
the next, from the last to the return. The first `lead` calls are left whole (a routine may
start with calls unlike the rest); every later call must have the same number of segments,
each starting at the same PC, so segment `n` is the same code in every call.

A segment's *feed* is every location some run of it reads before writing: memory by any
access (opcode and operand fetches, data, stack, vectors, the source of a remapped read),
registers and flags as `flow.rs` names each opcode's reads, and what the driver reads to
tell that the call has returned: SP before each instruction, and `BASE`, the SP the call was
entered with (location `REG + 15`, stored by the first segment of each call, which also
pushes the return and sets A). A run is a function of the values its feed holds when it
starts: two runs of a segment that find the same values there execute the same instructions,
make the same accesses and stores and end alike.

`jennings.coverage.segments.cut` runs the calls natively (`jennings_core::cut_calls`) and
gives, per segment, each feed location with the one value every such read found (or that
they differ), each location it stores with the number of runs storing it and the one value
those runs left (or that they differ), and the most cycles a run took; with them the calls'
accesses and edges and every location's value at the entry of call `lead`. `classify` sorts
each feed location of a segment by who stores it:

| | |
|---|---|
| constant | no segment stores it |
| own | only this segment stores it |
| held | others store it, and it holds one value `c` whenever the segment starts |
| free | others store it, and it is given as free for the segment (below) |
| shared | the rest: the segment *depends on* every other segment that stores it |

A location is held at `c` where every read of it before a write found `c` and one of these
holds, both read off the stores alone: going back from the segment through the segments
before it in the call, then those after it in the call before, every segment that stores the
location leaves `c` there in every run that stores it, up to one that stores it in every
run; or every segment that stores it leaves `c` in every run that stores it, and it held `c`
at the entry of call `lead`.

A segment's *group* is the segment with every segment it depends on, directly or through
others, and its *state* is the own and shared locations of the group's segments. `examine`
records the state locations at the entry of every call (`trajectory`) and finds, per segment,
the first two entries from call `lead` on that are alike on its state: its `(preperiod,
period)`. `Found.calls` is the largest `preperiod + period`.

**Free locations.** A cell that several voices read and write (a filter routing byte each
voice sets its own bits of, a self-modified operand a table read runs into) would make every
voice depend on every other. Given as free for a segment, it is instead taken to hold any of
a set of `values`, and that is checked by running: a run that reads a free location of its
segment before writing it is made again from its entry state with each other value, and so
on for the free locations those runs read, so every run the segment can make from that entry
state, whatever its free locations hold, is made. The runs made again count as runs of the
segment (in what is fed, stored and left, and in the cycles), and `examine` requires that

- wherever a call's run or a run made again ends, each free location holds one of its
  `values`, as it does at the entry of call `lead`;
- no run made again leaves a state location otherwise than the call's own run did (a free
  location it was given and did not write is as it was given);
- each ends where the call's own run did, and makes no access and takes no edge that no call
  makes.

**What a `Segmented` holds.** `state`, `pc`, `acc`, `max_cycles`, `remap`, `accesses` and
`edges` as a `Certificate`; `volatile` (ranges no segment may feed on); `cuts`, `lead`,
`free` (`(segment, location)` pairs) and `values`; and the claims `starts` (the PC of each
segment), `cycles` (per segment), `feed` (the state locations) and `calls`. `preperiod` and
`period` are the largest preperiod and the least common multiple of the periods: what the
joint state would need.

**verify** takes nothing else from it. It runs `examine` on `calls` calls with the
certificate's `cuts`, `lead`, `free` and `values`, and returns the first condition that fails:

| `failed` | condition |
|---|---|
| `input` | the state's digest and the remap's are the certificate's; a cycle per segment, each from call `lead` on |
| `replay` | every call returns, and no more than `MAX_FORKS` runs are made again |
| `segments` | every call from `lead` on has the first one's segments, at most `MAX_SEGMENTS`; every run made again ends where the call's did; the segments start at `starts` |
| `cycles` | the segments' longest runs take at most `max_cycles` together |
| `volatile` | no segment's feed has an address of `volatile` |
| `values`, `accesses`, `edges`, `autonomy` | the requirements on runs made again, above |
| `autonomy` | each state, from its first repeat on, goes on with that period to the last call |
| `repeat` | each segment's state first repeats as `cycles` says, within `calls`; the state locations are `feed` |
| `accesses`, `edges` | every access and edge of the calls is in the certificate |
| `inputs` | every load of an input reaches only stores to volatile addresses ([inputs](#inputs)) |

`Verdict.assumed` lists the `volatile` addresses a segment loads after storing to them: the
claim holds where they read back what was stored, as flat RAM does. A segment that loads a
`volatile` address before writing it is refused (`volatile`) unless the address is an
[input](#inputs): an input is never a feed, and its loads are checked as `inputs` last.

**Why these conditions give the claim.** Say a run is *seen* if a call from `lead` to
`calls` made it, or it was made again. The claim is that every run of every segment in every
later call is a seen run of that segment, by induction over the runs in the order they
happen. Assume it of every run before run `R` of segment `j` in call `k`.

- *What has been stored.* Every earlier run stored where a seen run of its segment did and
  left what that run left. So memory no seen run stores still holds what it did; each
  segment has stored only locations it is counted as storing, and left them with a value
  counted for it; and each free location holds one of its `values`, since it did at the
  entry of call `lead` and every seen run left one.
- *Held locations.* If the location was held by the first rule, the last store to it before
  `R` was by a segment in the walk back, at or after the one that stores it in every run
  (that run exists: `k` is past the calls seen), and each of them leaves `c`. If by the
  second, it held `c` at the entry of call `lead` and every store since left `c`. A read of
  it in a call seen found `c` by the check on reads.
- *The group's state.* Let `G` be the group of `j` and `x(k)` its state at the entry of call
  `k`. Only segments of `G` store a location of that state: an own location is stored by its
  segment alone, and a shared one makes every segment storing it a dependence. Within a
  call, each run of a segment of `G` finds its own and shared locations as `x(k)` and the
  earlier runs of `G`'s segments in the call left them. Those runs leave state locations as
  the call's own run from the same entry does, whatever the free locations held, so `x(k+1)`
  is a function of `x(k)`. `verify` saw `x` repeat with its period up to call `calls`, so
  `x(k) = x(k')` for a call `k'` seen, with period `p` back from `k`.
- *The run.* `R` therefore starts with the own and shared locations the run `R'` of `j` in
  call `k'` started with, held locations at their values, constants as they were, and free
  locations at some of their `values`. The runs made again from the entry state of `R'`
  branch on every value of every free location read, so one of them (or `R'`) reads exactly
  what `R` finds, and `R` is that run.

So every later run is a seen run: its accesses and edges within the segment are among those
seen, which are those of the calls; an edge from one segment into the next is from the last
instruction of a seen run to the next segment's start; and the call returns within
`max_cycles`, each run taking at most its segment's longest. Nothing is stored anywhere new,
and the segments of every call are those of call `lead`.

What is assumed is what a `Certificate` assumes of the machine and of having no input, but
not of the stack page or of `exclude`: a stack byte a segment reads before writing is a feed
location like any other, and a feed on `volatile` is refused, not assumed.

**certify** learns the components and looks for a repeat of the feed locations in
`_PROBE` (4) times the calls learned over. Where it finds one, or where no `Segmented` is
found, it goes on as before, so a routine with a cover point gets the `Certificate` it got.
Otherwise `segments.propose` looks for cuts: among the instructions every call of the later
half of the calls arrives at the same number of times, more than once, by a backward edge or
a `JSR` (`candidates`), it takes those that set most states apart; it makes every shared
location free unless a run made again then leaves state otherwise, with the values seen where
runs end, running the calls again until neither grows; and it doubles the calls, half of them
left whole, until every state repeats, then tries fewer whole. That is a heuristic, checked
by `examine` as `verify` would. A `Segmented` is returned without the cover point being
looked for further only where it proves there is none within the limit
(`segments.never_repeats`): the feed locations that are of a segment's state are, at the
entry of call `k`, what they were at the matching entry of that state's cycle, and a hash of
them that differs at every two entries up to the limit shows no two alike. Otherwise the
cover point is looked for as before and its `Certificate` returned if found.

The two advance together, so that a routine whose cover point comes late does not wait on
segments that never close. `propose` counts every call it cuts and every run it makes again
until every state repeats (trying fewer whole calls after that is not counted), and may run
`_SPEND` (1) times the calls the repeat has been looked for in; to go past them, the repeat
is looked for in twice as many calls first. Where it is found there, `propose` stops
(`Refused("budget")`) and the `Certificate` is made as before, so segments cost at most
about the cover point's calls; a cut that would pass the budget is given only the runs made
again left under it (`cut(forks=)`), and run again under the larger one. Where segments
close first, the repeat has been looked for in about as many calls as they took. Where the
repeat is not found within the limit, `propose` runs on without a budget.

`python tools/break_check.py tools/breaks/segments.toml` breaks each of these checks, and the
bookkeeping of `cut_calls` under them, on purpose, one at a time, and checks that the tests
then fail. `tools/cover_compare.py STATE --pc ADDR --orbit CALLS` certifies a state both ways
and counts what a plain orbit to the whole state's first repeat adds to each certificate.

`tools/cover_segments.py --pc ADDR STATE...` prints the cuts found (or given with `--cut`) and
a row per segment: its start, what it depends on, what is held and free, its state and its
cycle. `tools/cover_sites.py STATE --pc ADDR CELL...` lists and disassembles the instructions
that load or store given cells.

### Driven groups

A sweep (a pulse width stepped up and down between two bounds, a frame counter) can be state
nothing else follows: what it holds decides only its own next value, bytes put out to volatile
registers, and branches inside its own update. Jointly with the rest it repeats only where
both line up again, which can be many passes of a song. A *driven group* sets such state
apart from every segment's state: it is free in every segment, its addresses together, and it
holds any of a set of tuples of values. As free locations do, it rests on determinism alone.

```python
cert = V.certify(ram, play, 2_000_000, driven=True)  # a Segmented with driven groups if shorter
cert.driven, cert.tuples  # groups of addresses, and per group its tuples
```

**The rule.** A `Segmented` may name `driven` groups (disjoint, of memory addresses, none
also free) with `tuples`, per group the tuples of values its addresses may hold, in the
group's order. `cut` and `examine` take them:

- a driven address is in no segment's state, whoever stores it: `classify` counts it free
  for every segment whose feed has it, before it asks who else stores it;
- a run that reads an address of a group before writing it is made again from its entry
  state with the group holding each of its tuples, every address of the group set at once,
  at the first read of the group in that run; with the free locations and the other groups
  those runs read, as for free locations;
- where a call's run or a run made again ends, and at the entry of call `lead`, each group
  holds one of its tuples (`values`);
- no run made again leaves a location of a segment's state otherwise than the call's own
  run did, ends elsewhere, or makes an access or takes an edge no call does (`autonomy`,
  `segments`, `accesses`, `edges`), as for free locations.

`verify` runs `examine` with the certificate's groups and tuples and nothing else of how they
were chosen; `_mismatch` refuses as `input` groups that overlap, are empty, are free too, or
whose tuples are not a byte per address. `Verdict` is as for any `Segmented`.

**Why it holds.** The argument of [certificates by segments](#certificates-by-segments) goes
through with one change: where it says a free location holds one of its `values`, a group
holds one of its tuples. Every seen run leaves each group at one of its tuples (the check at
run ends covers the call's runs and every run made again), and each group held one at the
entry of call `lead`, so by induction each holds one at the start of every later run. A
driven address is in no state, so `x(k + 1)` is a function of `x(k)` whatever the groups
hold: every run made again leaves state locations as the call's own run did. A later run `R`
of segment `j` starts with the state, held locations and constants the run `R'` of call `k'`
started with, and each group at one of its tuples; the runs made again from `R'`'s entry set
each group it reads to each of its tuples where it first reads it, so one of them reads what
`R` reads and is `R`. So `R` is a seen run and makes only seen accesses and edges.

The three things that make a sweep self-driven are the three checks:

1. *nothing else depends on it*: runs made again with every tuple leave every state
   location as the call's run did and make no access or edge the calls do not. Nothing about
   how the group's value is used is assumed: an address it indexes is accepted where every
   address the runs made again take is one some call takes (the accesses check), and refused
   otherwise; a value it gives another state cell is refused (`autonomy`);
2. *its next value is a function of itself and the rest*: determinism, not checked;
3. *every value it can hold has been run*: the tuples are closed under every run made again
   from every seen entry, which is more than the values it reaches in the song's order. It
   is what lets the calls stop after one cycle of the rest: no pass of the song is stepped
   through to see where the sweep goes next.

A repeat of the group's values at the starts of the rest's period would instead need the
calls to run until the whole state repeats: the joint route. Closure under runs made again
from any seen entry is an over-approximation of what the group reaches; a group whose closure
takes many values is sound but costs many runs made again, and the proposer gives it up.

**Jointly or per address.** A group's tuples are over its addresses jointly: a run made again
sets all of them at once, and the values check is on tuples, so a carry from a low byte into a
high one, or a direction flag beside the value it turns, is followed exactly. A group of one
address is the per-address form; several of them are explored in product (each read of each
branches on its values), which covers every combination and is equally sound, but makes more
runs again where the joint tuples are far fewer than the product.

**Runs made again.** A run reading `g` groups is made again up to `prod(|tuples|) - 1` times;
tuples that agree on every address of the group that the run, and every run made from it
later in the run, read before writing are one run and are made once. `Trace.forks` counts
them; `examine` refuses where they reach `MAX_FORKS` (`replay`). The calls are cut and run in
parts, one per CPU from where a plain replay gets, and the parts' results joined, as one run
of them gives (`tests/test_driven.py` holds the two equal).

**Choosing groups.** `driven.propose` (and `certificate.by_driven`) is a heuristic; `examine`
alone says what holds. From the components, the sinks of `deps` among persistent memory are
the candidate units (each set of mutually dependent addresses no other persistent location
depends on); set apart together, the rest of persistent memory must repeat sooner than all of
it, and then each unit whose setting apart does not shorten that is put back. Each unit is
tried alone over the first `learn` calls, as one group and as one group per address, its
tuples grown by the runs made again (`grow`: a tuple first seen where a run ends is taken
among the group's tuples from then on, and a run is made again until its runs find none new);
the cheaper is kept, a unit whose runs made again leave state otherwise is put back, and so is
one that alone would pass `MAX_FORKS` over the calls (each way is given that share of it,
`cut(forks=)`, and a group at most that many tuples per call), and then the costliest while
the groups together would. The tuples are
then grown over all the calls until a run of them finds none new, which is the run `examine`
checks; where runs made again make an access or edge the calls do not, the calls are doubled.

`certify(..., driven=True)` looks for driven groups after the routes before it, only where
those need `16 * CHUNK` calls or more, and returns the driven certificate only where it has
fewer calls. It is not the default: the runs made again cost more than the calls they save
(each call of a driven certificate is run again once per other tuple its groups read), so a
shorter certificate is had for more time than the joint route takes. `tools/cover_verify.py
--driven` certifies so and prints the groups a certificate drives; `tools/cover_compare.py`
certifies both ways and by segments alone and compares their claims.
`python tools/break_check.py tools/breaks/driven.toml` breaks each check above on purpose.

### Inputs

Some hardware gives a byte the program does not determine: a noise generator's readback,
say, at `$B41B` and `$B41C` and mirrored every `$20` through `$B7FF`. Such an address is an
*input*: every load of it may return any byte. It is neither memory nor a reason to refuse a
routine. The caller names the input ranges; there is no default.

```python
noise = tuple((a, a + 2) for a in range(0xB41B, 0xB800, 0x20))  # (lo, hi) ranges
cert = V.certify(ram, play, 2_000_000, inputs=noise)  # either route
cert.reads                      # (pc, address) of every load of an input, not in cert.accesses
got = V.verify(ram, cert)       # inputs=None: the certificate's; others fail as "input"
got.ok, got.reads, got.reached, got.forks
got.failed == "inputs" and got.dependent[0]  # Dependent(pc, address, change, at, location, ...)
```

`inputs` are `(lo, hi)` ranges as `exclude` takes them, given to `certify`, `verify` and
`closure` (default none: nothing changes). An input is never a feed location of either route,
and its loads are kept apart from `accesses` as `reads`. `verify` checks:

**Loads made again.** A load of an input is a *read*. Its *window* runs from its instruction to
the next instruction that reads an input, the next arrival at a cut PC (in a call that is cut:
from call `lead` on), or the call's return. For each of the 255 other bytes the read is made
again from its instruction's start (`jennings_core::Check`, `inputs.check`), stepped beside the
call's own run. The read is *dependent*, and named with what changed, where a run made again

- arrives at another instruction (`edge`); makes another access, step by step, data, stack or
  vector (`access`); returns, passes its cycles or jams otherwise (`ends`);
- reads an input otherwise than by one data load: as code, a vector, twice in one instruction
  (`read`);
- holds another value where the window ends, in a register or a byte of memory but those of
  inputs and volatile addresses (`state`): at the return A aside, at the next read the
  registers that instruction writes and does not read aside. A run made again that holds all
  the call's own run holds at some step is stopped there.

At the return, X, Y and each flag (N, V, Z, C, D, I, each its own location) held otherwise are
kept apart (`Check::returns`) and are `state` only where some *run* reads that register before
writing it: a whole call, or in a cut call each segment's run from its start (the check's own
runs, and every run of a segment's feed, runs made again with free values or tuples among
them). The registers each run reads are those `flow.rs` names for each opcode.

Where the runs made again leave a volatile address otherwise, the read *reaches* it
(`Verdict.reached`); a read that reaches an address some call loads is dependent (`reached`). Of
a `Segmented`, a read in a segment whose runs are made again with other free values or tuples is
dependent (`made again`): those runs are not made again with other bytes of the read. Every
dependent read is in `Verdict.dependent`, the first gives `detail`, and `ok` is false. More than
`MAX_FORKS` runs made again fail as `replay`.

**Why one read at a time is enough.** Take any bytes `w1, w2, ...` for the reads of a call, and
its own run `R` with the bytes flat RAM gave. Before the first read the call is `R`. At read `i`
it is at `R`'s state there but in bytes of inputs, of volatile addresses no load reads and of
registers the read's instruction overwrites, so it reads `w_i` and goes on as the run made again
with `w_i`: the same instructions and accesses, and at the window's end the state `R` has there
in all that a later step reads. By induction over the reads it makes `R`'s accesses and edges
and ends as `R` does. A register kept apart at the return is not read before written by any
run seen; every later call (or segment run) is a seen one on everything it reads before writing
([certificates](#certificates-and-their-verification), [segments](#certificates-by-segments)),
so it writes that register before any read of it, and the value the read left there is never
read: the next call is the call it would be with the bytes flat RAM gave. Each window must settle before the next read, so two reads that only
together change something (`lda $b41b / and $b41b`, each alone ANDed with the other's zero)
fail at the first, whose A has not settled where the second reads.

The claim then holds for every input sequence. *Segments*: a later run of a segment is a seen
run (as [above](#certificates-by-segments)), matched on a feed with no input; its reads were
made again within the segment, so with any bytes read it ends as that run did. *Joint*: a later
call has the feed of a seen call `k'`, and the taint shows every address, control transfer and
feed value a function of the feed and of constants (an input no call stores is a constant to
the taint). Whatever the bytes read, each such value is the function of the feed and those
bytes that `k'`'s runs made again computed, and they showed it the same for every byte. A
location outside the feed set may in a later call keep a read's value where the runs made again
did not see it do so; nothing the claim covers depends on it.

**Cost.** Each read is made again 255 times, each run stopped where it settles. A window alike
an earlier one of the same site in the registers it starts with and in the bytes the call's own
run read before writing them, over as many steps as that one's runs made again took (and in how
it ended, where they ran to its end), is not made again (`Checked::alike`): its runs would read
the same bytes. The calls are checked in parts, one per CPU, as the taint is. A routine that
loads no input runs no check.

**Loads of other volatile addresses.** No route takes a load of an excluded address outside the
stack page that is not an input as memory silently: the joint route lists it in `assumed`; a
`Segmented` refuses it where a segment reads it before writing (`volatile`) and lists it in
`assumed` otherwise.

`python tools/break_check.py tools/breaks/inputs.toml` breaks each check above on purpose;
`tools/cover_verify.py --inputs LO:HI` (repeatable, hex) certifies with those ranges as inputs.

### Counters and state nothing follows

`jennings.coverage.counters` reads two things off the flows of a routine's instructions, not off
the values its cells take.

```python
from jennings.coverage import counters as K

K.loose(ram, play)        # (0x1AFF, 0x1B17): state that taints no address and no control
K.recognise(ram, play)    # Counter(cell, steps, use, sites, period, indexed), ...
memo.orbit(mpu, play, 0, max_cycles, limit, fibre="auto")
```

**loose** learns the components over `calls` calls and gives the memory cells that are
persistent and outside the feed set: they carry state from call to call, and by the taint
nothing they hold reaches an address, a control transfer or a feed location, only themselves
and bytes stored. That is what a memoising orbit gains from setting apart: the rest of the
state repeats without them. `jennings.memo.orbit(..., fibre="auto")` takes them as its fibre
([memo.md](memo.md#fibre-and-tape)); the fibre changes how much is run, never what is found, so
nothing rests on the taint being complete.

**recognise** gives the cells every store steps by a constant. From `explicit` over the calls,
a counter's stored bytes depend by data on the cell alone, so a carry into an `ADC` is a
constant (the decimal flag may be read where it is clear at entry and no call writes it);
from the calls' accesses, no store site's bytes are stored to; and each site is seen to add a
constant: `INC` or `DEC` of the cell (zero page or absolute), or `STA` of it straight after an
`LDA`, `CLC` or `SEC` (in either order) and `ADC` or `SBC` of an immediate. A `Counter` has

| field | |
|---|---|
| `steps` | `(pc, step)` per store site, the step a signed byte |
| `use` | `unread` (its value taints nothing else), `read` (bytes stored only), `compared` (where control goes) or `index` (an address) |
| `sites` | `(pc, kind)` of the instructions its value taints, other than its own stores |
| `period` | `256 / gcd(steps per call, 256)` calls, where every call arrives at each store site the same number of times; None where the calls differ in that |
| `indexed` | `(pc, first, step, count)` per load or store it indexes whose addresses over the calls are that arithmetic progression |

`period` is arithmetic on the steps, with no call run for it; the tests hold it equal to the
period measured on a trajectory. What is not recognised is not a counter here: a cell reset by
a store of a constant, one stepped by another cell's value or with a carry that is state, one
stored through an index. Those are left to stepping, which every orbit does anyway: nothing
skips a call on the strength of a `Counter`.

