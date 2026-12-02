# Run facts

`jennings.coverage.facts` gives the facts a lifter takes about a routine called again and again
(a music player's play) from each of its start states: every instruction's data accesses, the
instructions run and the edges between them, each proven by a verified
[certificate](coverage.md#certificates-and-their-verification) with every load of I/O an
[input](coverage.md#inputs); and, asked for, the values its self-modified instruction bytes
hold, the bytes dead at entry, and each access by its place in its instruction with the base
and index of indexed and indirect ones. The result is plain data: a frozen `Facts` of dicts,
frozensets and tuples, which a consumer copies field by field into its own type.

```python
from jennings.coverage import facts as F

facts = F.certify([state0, state1], play, volatile=((0xD000, 0xE000),), values=True)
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
`limit` calls, the stack page and `volatile` excluded, `inputs` (default `IO`, `$D000-$DFFF`)
loads of any byte) and verifies it. It gives `(certificate, verdict)`, or raises `Unproven`
where there is no cover point within `limit` calls, the certificate fails, or the verdict takes
an excluded location to hold what flat RAM holds; `Dependent` (an `Unproven`) where an input
steers more than hardware writes, with each read site's verdict entry in `sites`.

`certify(states, pc, volatile=(), values=False, *, limit=LIMIT, max_cycles=MAX_CYCLES,
inputs=IO, assumed=ASSUMED)` certifies each distinct state once, every call tainted
(`TAINT`), and gives `Facts`:

| field | |
|---|---|
| `accesses` | `{(pc, store): frozenset}` of each instruction's data accesses, joined over every state |
| `executed` | the instructions named by `pc` and the edges |
| `edges` | `(pc, next)` of consecutive instructions within a call |
| `proven` | `{pc: "certificate"}` |
| `certificates` | per state, in order, its JSON-ready record: `calls`, `feed` (its size), `ok`, `reads` (`[pc, address]` of each input load); with `values`, the entries below |
| `states` | per state, in order, its own `accesses` |
| `assumed` | what the facts rest on beside the check, `assumed` |
| `cells` | `{addr: tuple of values}` joined over the states (`cell_sets`), None without `values` or where a state leaves a cell open |
| `scratch` | the bytes dead at entry from every state (`scratch_set`), None without `values` |
| `slots`, `bases` | `{(pc, store, i): frozenset}` of addresses and of `(base, index)` over every state (`slot_sets`), None without `values` |
| `state_slots`, `state_bases` | per state, its own `slots` and `bases`, None without `values` |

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
`certify` against a reference copy of the module on saved inputs. A cell is bound where every
fetch of it forms an address or a transfer (`ADDRESSING`) or it is in the certificate's feed;
where some cell is not, the values are taken over `certificate.closure`'s calls to the whole
state's repeat (`how` `closure`), and where that does not close within `limit` calls on the
certificate's accesses and edges, the cells left are `open`. Records hold `cells` (`{"addr":
values}`), `cells_by` and `cells_open`.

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

## Measurements

`tools/facts_compare.py` on the same native core with the module of jennings 0.28.2 (one pass
over every write per fetch), then with the numpy path that batched calls' fetches, as
references against the native replays; two runs of 20 inputs at a time side by side on a
shared 72-CPU host (wall seconds of `certify` with values, native from the first run; every
input's facts equal in both):

| input | states | 0.28.2 s | numpy s | native s |
|---|---|---|---|---|
| GI emomyst `big_fx` variant | 1 | 2013.2 | 707.1 | 258.0 |
| GI eventlog `test_fuzz[13-smc-shadow_next]` | 1 | 1480.0 | 324.0 | 101.3 |
| GI commando `test_relocated[all]`, three calls | 1 each | 207, 262, 261 | 194, 213, 213 | 83, 88, 90 |
| GI Ghouls'n Ghosts, every song | 32 | 73.3 | 62.0 | 25.2 |
| Cybernoid (Tel) | 2 | 944.3 | 317.9 | 144.8 |
| Automatas | 1 | 240.8 | 79.9 | 31.7 |
| Emomyst | 1 | 20.8 | 10.6 | 2.8 |
| Commando (Hubbard) | 4 | 228.1 | 208.6 | 88.5 |
| Monty on the Run | 4 | 313.1 | 302.3 | 340.2 |
| Wizball | 4 | 247.8 | 233.9 | 84.8 |
| Ghouls'n Ghosts, first four songs | 4 | 12.0 | 11.7 | 2.8 |
| 41 other HVSC tunes, median | 1-4 | 6.4 | 6.0 | 2.2 |

Maenner, the 58th input, was unverified then: its certificate alone had not finished after more
than three hours of one CPU, in each of three runs. Its closures tied on size and smallest cell,
so `widen` reordered them each round and never returned its input. With closures in
`closure_order` its certificate takes 0.9 s and `certify` with values 2.0 s more (64,159 calls,
verified); the other 57 inputs' facts, certificates included, are equal to those of 0.28.3,
each input run in a container of its own on two CPUs.

Monty on the Run is refused, with no cover point within the limit: its time is that search, on
every side.
