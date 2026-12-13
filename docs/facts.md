# Run facts

`jennings.coverage.facts` gives the facts a lifter takes about a routine called again and again
(a periodic driver's play) from each of its start states: every instruction's data accesses, the
instructions run and the edges between them, each proven by a verified
[certificate](coverage.md#certificates-and-their-verification) with every load of an input
range an [input](coverage.md#inputs); and, asked for, the values its self-modified instruction bytes
hold, the bytes dead at entry, and each access by its place in its instruction with the base
and index of indexed and indirect ones. The result is plain data: a frozen `Facts` of dicts,
frozensets and tuples, which a consumer copies field by field into its own type.

```python
from jennings.coverage import facts as F

io = ((0xB000, 0xC000),)   # the machine's I/O block
facts = F.certify([state0, state1], play, volatile=io, inputs=io, values=True)
facts.accesses             # {(pc, store): frozenset of addresses}, over every state
facts.states               # per state, in order, its own accesses
facts.cells                # {addr: tuple of values} of the self-modified bytes, or None
facts.scratch              # frozenset of the bytes dead at entry
facts.slots, facts.bases   # {(pc, store, i): frozenset}, and per state state_slots, state_bases
F.runs(F.song_data(facts, state0))   # [[lo, hi]] of the bytes read, never written or run
```

## Certificate

`certificate(image, pc, volatile=(), taint=None, *, limit, max_cycles, inputs)` certifies
entry `pc` called with `A = 0` from the flat 64 KiB `image` (`certificate.certify` within
`limit` calls, the stack page and `volatile` excluded, `inputs` (default none, the
caller's I/O ranges) loads of any byte) and verifies it. It gives `(certificate, verdict)`, or raises `Unproven`
where there is no cover point within `limit` calls, the certificate fails, or the verdict takes
an excluded location to hold what flat RAM holds; `Dependent` (an `Unproven`) where an input
steers more than hardware writes, with each read site's verdict entry in `sites`.

`certify(states, pc, volatile=(), values=False, *, limit=LIMIT, max_cycles=MAX_CYCLES,
inputs=(), assumed=ASSUMED, memo_limit=MEMO_LIMIT, workers=None)` proves each distinct state
once, on up to `workers` threads ([Parallel states](#parallel-states)), by its
[closure](#closure) where the whole state repeats within `memo_limit` calls, by its
[flow](#flow) where that closure is still open past `QUICK` of them, else by
`certificate` (each class of calls tainted, `TAINT`, [Once per class](#once-per-class)), and
gives `Facts`. `memo_limit=0` takes every state by `certificate`: the closure runs no call, so
it proves none.

| field | |
|---|---|
| `accesses` | `{(pc, store): frozenset}` of each instruction's data accesses, joined over every state |
| `executed` | the instructions named by `pc` and the edges |
| `edges` | `(pc, next)` of consecutive instructions within a call |
| `proven` | `{pc: how}`: `"closure"` where every state was proven by its closure, `"certificate"` where every state was certified, `"certificate+closure"` where both happened |
| `certificates` | per state, in order, its JSON-ready record ([records](#records)); with `values`, the entries below |
| `states` | per state, in order, its own `accesses` |
| `assumed` | what the facts rest on beside the check, `assumed` |
| `entry` | with a machine or `entry`, `{register: tuple of values}` the calls enter with, for `a`, `x`, `y` and the flags `c`, `z`, `i`, `d`, `v`, `n`, from the states' closures ([devices](devices.md#factscertify-and-certificatecertify)); None without one or where a state's orbit stays open |
| `driver` | with a machine whose device runs the host's code between calls, the `(addr, store)` it read or wrote, joined over the states' closures ([devices](devices.md#the-hosts-code-between-calls)); None as `entry` is |
| `cells` | `{addr: tuple of values}` joined over the states (`cell_sets`), None without `values` or where a state leaves a cell open |
| `scratch` | the bytes dead at entry from every state (`scratch_set`), None without `values` |
| `slots`, `bases` | `{(pc, store, i): frozenset}` of addresses and of `(base, index)` over every state (`slot_sets`), None without `values` |
| `state_slots`, `state_bases` | per state, its own `slots` and `bases`, None without `values` |

### Closure

`closure(image, pc, volatile=(), *, limit=MEMO_LIMIT, max_cycles, inputs)` runs
`jennings.memo.orbit` from the state over `memo.state_cells` (all memory but `volatile` and
`inputs`, and the registers a call hands the next), `volatile` and `inputs` volatile, and gives
`Closed(calls, accesses, edges)` where the whole state at a call's entry repeats an earlier
one within `limit` calls; None where it stays open, a call loads a volatile address (an input
load included), jams or does not return: within `max_cycles` (the orbit's `"cycles"`) or by
the RTS of its own frame (`"left"`). That is
exact by determinism alone: from the repeat on, every call is one of the first `calls` again,
and each of those returned, so they hold every access, edge, fetch and slot there will ever be
([memo.md](memo.md#closure)). A state whose closure is None for any of these reasons goes to
`certificate`, which refuses a call that does not return in its own census and replay
(`Unproven`). The closure takes no assumption of the flow tables,
and its limit is its own, apart from the certificate's `limit`. A state it proves takes its
`accesses` and `edges` from it, and with `values` its cells, scratch and slots are taken over
its calls (`cells_by` and `slots_by` `closure`); the others are certified as before.

### Flow

`certify` takes each state by the first of these that proves it: its closure within
`facts.QUICK` calls (`memo.QUICK`), its flow, its closure within `memo_limit` calls, its
certificate, and where the certificate is refused for any reason but a dependence on input,
its far flow (below). The far flow is tried at the point where the certificate would search
segments (`certificate(..., segments=False)` raises `Segmenting` there), and the certificate
goes on to segments only where the far flow fails. A `memo_limit` of `QUICK` calls or fewer, or a machine, leaves the flow out.
The closure to `memo_limit` runs on a thread of its own while the flow is tried, and is
stopped where the flow proves the state, at the end of the call it is in (a call ends within
`max_cycles`), so the order decides the route and not the timing.

`flowed(image, pc, volatile=(), *, learn=None, max_cycles, inputs)` gives `Flowed(calls,
accesses, edges, route)` by the fed or the kept route of
[`memo.flow`](memo.md#proven-orbit-from-the-flow-of-the-calls) over `learn` calls (`QUICK`),
`volatile` and `inputs` volatile, and None where neither completes, a call loads a volatile
address (an input load included), jams or does not return. On the fed route the fed cells
repeat within the calls and `calls` is the calls to that repeat. On the kept route the kept
cells repeat within them, each unit is followed through their cycle, and the route is taken
only where no unit meets a situation the stepped calls did not (`kept_orbit(..., runs=0)`);
`calls` is then the calls stepped. Nothing replays the result apart from the flow that gave
it: it rests on the taint tracker being complete, as `memo.flow` does, where a closure rests
on determinism alone and a certificate on its verification.

With `values`, a state's flow gives its record only where no proven store may write a byte of
a run instruction (it has no cells); a state with cells goes on to the later routes. Its slots
and pairs are those of the `calls` calls:

- On the fed route every later call is one of those calls again, access for access.
- On the kept route, every cell a site's execution depends on is in its taint or in that of the
  branches it is control dependent on (`kept.gates`), by data or by control: whether it runs,
  and the base, index and address of each access it makes. Those
  cells are kept cells or cells of one unit, since units share no site, so what a site does
  in a call is a function of the kept cells and of its unit's situation there. The kept cells
  of every call are those of a stepped call, and no unit met a situation the stepped calls
  did not, so each access a site ever makes, with its place, base and index, it makes in a
  stepped call.

A state whose certificate is refused is tried once more by `flowed(..., far=memo_limit)`,
which adds `memo.flow`'s `fed-far` and `kept-far` routes: the memo over the fed cells alone,
or over the kept cells alone, to their first repeat within `memo_limit` calls, and the fed or
kept route over the calls to it. The arguments above hold of them unchanged, over more calls:
a `fed-far` record's `calls` are calls learned from that reach past the fed cells' repeat, and
a `kept-far` record's are the calls stepped. Without `values` the kept routes may also run
situations their calls did not meet (`beyond=None`), which `memo.flow` proves exact for
accesses and edges. With `values` they may not: a situation run is a call from a state put
together from a stepped call and a unit's state, so the slots and pairs it would give are
those of real calls site by site, but nothing observes them there; a state that needs such
runs stays unproven with `values`.

The record is given only where each instruction's slots over those calls join to its proven
accesses (`differ`), as for a closure. Its scratch on the fed routes is `scratch` over the
calls. On the kept routes it is `stored_first(pc, facts, cand)`: a byte is dead where no path
of the proven edges from the entry reaches an instruction that loads it except through one
that stores that byte and no other without loading it. Every instruction a call runs follows
the one before by a proven edge, and an instruction whose proven stores are one address
stores it each time it runs, so no call loads such a byte before storing it. The rest are
`live`: a byte only some paths store first, or one stored by an indexed store that reaches
others, is not shown dead.

### Entry registers

Without a machine every call enters with `A = 0`, and with the X, Y and flags the call before
left (the first with the core's reset values). A host that enters each call with registers of
its own is given as `certify(..., entry=((A, X, Y, P), address))`. Each state's image then
holds `stub(pc, regs)` at `address` (`entered`): `LDX #X`, `LDY #Y`, `LDA #P`, `PHA`,
`LDA #A`, `PLP`, `JMP pc`. The facts are proven of the stub's calls, by whichever route
proves them, and a call of the stub is a call of `pc` entered with those registers: the stub
runs before `pc` in every call, writes nothing but one stack byte below the call's frame,
and `pc` returns by its own `RTS` as before. No route is changed, so nothing is assumed
beyond what the route already rests on.

The stub's own instructions, edges and slots are left out of the facts, `proven` is keyed by
`pc`, and `Facts.entry` holds the registers as it does with a machine. The stub must lie in
bytes the calls neither load nor store: where a proven access of another instruction reaches
one, `certify` raises `Unproven`. The registers are the same for every call of a state; a
host whose registers change from call to call needs a
[hosted machine](devices.md#factscertify-and-certificatecertify). A `machine` and `entry`
together are refused.

### Records

Each state's record in `certificates` is a dict with `how` and the fields of its proof:

| `how` | fields |
|---|---|
| `"certificate"` | `calls` (the certified calls), `feed` (the feed's size), `ok` (the verdict, always true), `reads` (`[pc, address]` of each input load, ascending) |
| `"closure"` | `calls` (the calls to the whole state's repeat), `ok` (true), `reads` (`[]`: a state loading an input is certified instead) |
| `"flow"` | `calls` (the calls its `Flowed` took), `route` (`"fed"`, `"kept"`, `"fed-far"` or `"kept-far"`), `ok` (true), `reads` (`[]`) |

With `values`, every kind also holds `slots`, `pairs`, `slots_by`, `slots_open`, `cells`,
`cells_by`, `cells_open`, `scratch` and `live`, as below.

`footprint(facts, image)` gives the bool [65536] masks `(loaded, stored, code)` of any facts
with `accesses` and `executed`; `song_data` is `loaded & ~stored & ~code`, and `runs(mask)`
its inclusive `[lo, hi]` runs.

## Cells

A *cell* is a byte of a run instruction that a proven store may write. `cell_values(image, pc,
cert, facts)` gives `(values, how, open)`: each cell's values as fetched, opcode or operand, its
start value included, over the certificate's calls (`fetches`, the native core's `fetch_calls`,
replays them in chunks of calls). Each fetch's value is the latest write to its cell by an
earlier instruction of the call, or the cell's value at the call's entry; the core keeps each
cell's value as the calls write it and reads it at each instruction's start, so the call's first
instruction does not see its pushed return address. `tests/facts_reference.py` keeps the numpy
path and the per-write loop before it as references, and `tools/facts_compare.py` checks
`certify` against a reference copy of the module on saved inputs (`--memo-limit 0` takes
every state by its certificate, as where the closure stays open). A cell is bound where every
fetch of it forms an address or a transfer (`ADDRESSING`) or it is in the certificate's feed;
where some cell is not, the values are taken over `certificate.closure`'s calls to the whole
state's repeat (`how` `closure`), and where that does not close within `limit` calls on the
certificate's accesses and edges, the cells left are `open`. Records hold `cells` (`{"addr":
values}`), `cells_by` and `cells_open`.

## Stored values

`stored_values(image, pc, calls, mask, *, max_cycles, ran=None)` gives `{addr: values}`
ascending for each byte of the bool [65536] `mask`: the value it holds in `image` and every
value a write of `calls` calls of `pc` (`A = 0`, each as `run_to_rts`, whatever ends it) stores
there: a store, a read-modify-write's store, a push, the return address a call pushes. A byte
holds no value but these, so they are every value it held over the calls. The native core's
`stored_calls` observes them in one pass, a 256-bit set per byte of the mask
(`jennings._core.Stored`); `ran`, a `components.Calls` yet to run, has its census run along, and
a call that does not return then ends the pass and fails the census, as in `valued`.

`data_values(image, pc, cert, facts, volatile=(), *, max_cycles, calls=None)` gives `(values,
open)` of the data bytes `facts` stores, the stack page, `volatile` and the bytes of its run
instructions (`footprint`'s `code`) no load reads aside: those in the certificate's feed with
their `stored_values` over its calls, and the others. The feed's values repeat from the
certificate's last call and nothing outside the feed steers it, so its calls give every value
a byte of it holds; a byte outside the feed is open. A store into a run instruction's bytes is
a cell's (`cell_values`, the values it holds when fetched); where a load also reads it, a data
byte's too, as its value when loaded may be one no fetch sees.

## Scratch

`scratch(image, pc, cert, facts, volatile)` gives `(dead, live)`: of the bytes `facts` both
loads and stores, the stack page and `volatile` aside, those no call of the certificate's loads
before storing it, and those some call does. The certificate's calls bound it: each call's
accesses and their order are a function of the feed at its entry, which repeats. Records hold
`scratch` and `live`; `scratch_set` is the union of the first less the union of the second.

## Slots

`slots(image, pc, calls, stored)` replays `calls` calls with the core's access log and its
bases, and places each access in its instruction: `i` counts the accesses the core logs for one
execution, a `(zp),Y` or `(zp,X)` pointer's two bytes, then its data access; a
read-modify-write's load, then its store. `pairs` gives `(base, index)` of the indexed and
indirect data accesses: `abs,X/Y` and `zp,X/Y` the operand and the index register (zero page
wrapping), `(zp),Y` the pointer word and Y, `(zp,X)` the pointer's address and the pointer. An
instruction whose run of accesses its per-execution count does not split, or whose opcode
`stored` may write, is open and left out. The native core's `slot_calls` replays the calls and
places the accesses, from per-opcode tables `facts` gives it.

`slot_values(image, pc, cert, facts)` takes them over the certificate's calls where each site's
slots join to its certified addresses (`differ`), else over the closure's calls (`closure`);
an instruction neither joins is open. Records hold `slots` (`{"pc:store:i": addresses}`),
`pairs` (`{"pc:store:i": [[base, index]]}`), `slots_by` and `slots_open`; `slot_sets` gives
the joined and per-state sets, an instruction any state leaves open left out of all. `i` is
stable per `(pc, store)` across states and replays.

## Once per class

`certify` runs one census of each state's certified calls (`components.Calls`, `A = 0`, the
certificate's `max_cycles`) and hands it to `verify`, `scratch` and `slots`; where the closure's
calls are needed, the same census runs on to them (`census(calls, n)` gives the classes the
first `n` calls make, numbered in order of first call). Those stages then run each class's
first call once, restored (`NativeMPU.restore`), instead of every call:

- A census class is an exact event sequence: a call's instructions and opcodes in order, each
  followed by the kind (load, store, stack, read, write) and location of every access it
  makes. Calls are hashed and equal hashes compared event by event, so two calls of a class
  have equal sequences, not merely equal hashes.
- The native access log `scratch` and `slots` read (`run_to_rts_accesses`, `slot_calls`) is the
  subsequence of the data loads and stores, each with its instruction's PC and address, in
  order: every such access is a `LOAD` or `STORE` event of the census with the same PC and
  address.
- `scratch` reads, per byte, whether a call's first access to it is a load: a function of that
  subsequence. A slot key is the access's PC, store bit, place `i` and address, `i` counting
  the accesses of a run of one instruction by the count its opcode logs; the opcode is read
  from the state's image, not from the call, so a key is a function of the subsequence too, as
  is the set of instructions no count splits.
- So every call of a class contributes what its first call contributes, and the union over
  the calls is the union over each class's first call. The restored entry is that call's own:
  registers as the census saw them and every byte any earlier call modified as it was then.

`pairs` are not a function of the class: a `(zp),Y` base is the pointer's value, an indexed
base an operand byte a store may change, neither an event. They are still gathered from every
call (`slot_calls(..., pairs_only=True)`), and the instructions no count splits with them.
`fetches` (cell values) read values too and stay per call.

`verify` taints per class (`TAINT` `"classes"`): data-only taint carries nothing from call to
call, so two calls of a class are tainted alike ([coverage.md](coverage.md#certificates-and-their-verification)).
Its trust in the census is checked against its own replay: the census' data accesses and edges
must be those the replay (`NativeMPU.orbit`) finds, and each restored first call, run into a copy
of the census, must be classed as its own class again, its whole event sequence compared, so a
restore that did not reproduce the call is a failed verdict, not a wrong taint. `taint="calls"`
stays as the census-free cross-check, and the tests verify every certificate both ways.

## Parallel states

`certify` proves its distinct states on a thread pool (`each`), as many threads as the CPUs
the process may run on (`os.sched_getaffinity`) or `workers`, and no more than the states.
That gives the facts the states give one after another, byte for byte:

- A state's proof is a function of that state and the arguments alone. Each runs on machines
  of its own (`components.machine` copies the state), with a census, closure and certificate
  of its own; nothing one state computes is read by another, and no stage keeps module state
  between calls.
- The results are assembled in the order the states are sorted in, as before, and then each
  input state takes its own; joins (`accesses`, `edges`, `cells`, `scratch`, `slots`) are
  unions, so neither depends on which state finished first.
- Where a state is refused, the refusal raised is that of the first refused state in sorted
  order, the one the states one after another would raise; states after it are not started
  where they can still be cancelled.
- The pools a state starts itself (`verify`'s taint of every call, the input check, the
  segments search) keep their sizes, one part per CPU: their fork budgets are per part, so a
  smaller pool could exhaust a budget a larger one does not, and the facts would depend on
  the number of states run beside them.

The native drives that replay calls run detached from the interpreter, so the threads of
different states run their replays at once; the Python between them (sets, records, numpy)
holds the interpreter lock.

## One pass

The value stages read the calls through three observers: the census (above), the fetches of
cells (`cell_values`) and the pairs of indexed and indirect accesses (`slots`). `certify` runs
them as one replay of the calls (the native core's `value_calls`, a `Valued` gathering them):
on a state its closure proves, the census, the fetches and the pairs of every call in one
pass over the closure's calls; on the certificate route, where `verify` has already run the
census, the fetches and the pairs in one pass over the certified calls, and where the cells
or the slots need the closure's calls, one closure (`certificate.closure`) shared by both and
one pass over its calls observing the pairs where the slots need them and the fetches where a
cell is open (`Passes`).

That observes the same calls as the separate replays, event for event:

- Each observer is a bus adapter that only records: the census notes each instruction and
  access (and the old value of each write, read with `peek`), the fetches note each
  instruction's start and each write of a cell, the access log notes each data load and store
  and the operand and pointer bytes it reads. None changes what a read returns or a write
  stores (no remap is given), and `peek` and `fetch` have no effect on the memory, so the
  calls run as the plain replay runs them, and each observer sees what it saw alone.
- The calls start from the same state in the same order, each with `A = 0` and the same
  `max_cycles`. Where the census runs along, a call that does not return ends the pass, as it
  ended the census before (the state is then refused); where it does not, every call runs
  whatever ends the one before, as each replay ran them.
- What the fetches give is used only as each cell's values and whether every fetch of it
  formed an address or transfer, so the pass keeps per cell exactly that: the set of values it
  held when fetched, whether it was fetched, and whether some fetch did not form an address
  or transfer. The cell's values and openness are the same functions of the fetches as before.
- The closure of the certified calls is a function of the state and the certificate alone,
  so `cell_values` and `slot_values` take the same one; the pass over its calls gives each
  what its own replay gave.

`tests/facts_reference.py` keeps the separate replays (`fetches`, the pairs pass of `slots`,
and the stages over them) as the reference the tests compare `Valued` with.

