# Memoising orbit: measurements

The memoising orbit ([memo.md](memo.md)) against the brute-force orbit on real play routines.

`tools/memo_orbit.py --brute` on five C64 play routines from their post-init states, `$D000-$DFFF`
volatile and the rest of RAM the state, `grain="split"`, one run each on a shared host at load
average 29 (wall seconds; the brute-force column is `NativeMPU.orbit` in the same process):

| routine | calls to closure | units stored | units held | instructions emulated | bytes | memo s | brute s |
|---|---|---|---|---|---|---|---|
| Emomyst | 8,084 | 21,000 | 675 | 1,307,907 | 3.8 M | 0.13 | 0.16 |
| Incoherent Nightmare 2 | 13,380 | 51,140 | 5,468 | 1,198,442 | 2.4 M | 0.14 | 0.21 |
| Automatas | 149,025 | 317,148 | 9,560 | 3,774,865 | 7.3 M | 0.81 | 2.20 |
| Ghouls'n Ghosts, 32 songs | 79,359 at most | 159,990 | 5,229 at most | 10,520,166 | 2.4 M at most | 1.00 | 2.4 |
| Commando | 10,580,744 | 113,767 | 7,167 | 3,154,328 | 272 M | 24.1 | 163.8 |

Every row's end, states, access set and edge set equalled the brute-force orbit's. Commando's
bytes are the set of state hashes (256 MiB at 10.6 million states); its memo is under 2 MiB.

The Automatas count of calls to closure is for the tool's state definition: all RAM outside
`$D000-$DFFF`, and no registers. Another choice of `keep` or `cells` closes after another count.

Commando's calls are almost all replayed: 228.7 million units, 21.6 per call, against 3.2
million instructions emulated of some 2.6 billion. The time is the replays themselves, about
100 ns each on that host. Its voices keep a note position, a vibrato phase, a pulse-width
sweep and several effect states that vary independently, so units small enough to recur are
only a handful of instructions long, and looking one up costs about what emulating it would.
Distinct read keys over its first 1.5 million calls, counted with nothing emulated unmemoised:
682,317 whole calls (`call` and `sub`: it has no subroutines) and 443,412 at `loop`; `split`
stored 113,763 units in all and held 7,163.

## With a fibre

`tools/memo_orbit.py --fibre 0x1b17,0x1aff` on the Commando state above: its two slowest
counters set apart by hand, three runs each on the same shared host (72 CPUs) at load averages
10.1, 7.9 and 5.8, wall seconds for `jennings.memo.orbit` and what it builds:

| | calls to closure | seconds | calls run by the tape | calls run to learn | bytes |
|---|---|---|---|---|---|
| no fibre | 10,580,744 | 15.97, 16.37, 15.74 | | | 272 M |
| `$1B17,$1AFF` | 10,580,744 | 6.66, 6.66, 6.63 | 9,243,681 | 9,188 | 319 M |

The base repeats every 661,248 calls and the tape is run from call 1,327,875: the calls before
are those in which the period is found and then recorded, at the plain engine's pace. A call run
by the tape has 1.09 segments, each looked up; 9,188 calls were run as ordinary calls to learn
them, and 6,305 more to reach their entry states from a frame. Every result (end, states, access
set, edge set, memory and registers) equalled the run without a fibre, which equalled the
brute-force orbit.

The tape is 46.5 MB: 20 bytes per call (13.2 MB), 16 per segment (11.6 MB), 8 per call for its
state's hash (5.3 MB) and the frames, within their 16 MiB. The set of state hashes is the other
256 MiB, as without a fibre.

`--fibre auto` on the same state, one run at load average 14: `counters.loose` gives
`$1AFF,$1B17` in 0.11 s, and the orbit takes 6.91 s against 6.70 s for the same fibre given by
hand and 15.65 s without one, with the same tape (661,248 calls of base period, 9,243,681
calls run by it) and the same result. `counters.recognise` finds no counter in Commando: its
two cells are stepped by another cell's value (`ADC $148A`), not by a constant.

With the state `certificate.closure` takes (the registers, the stack page and the memory the
calls store to, as `cells`) the same fibre is slower than none, 26.85 s against 16.32 s at load
average 9 to 18: the tape is given up four times and runs 30 calls. `closure` therefore sets no
fibre apart.

Other fibres on the same state, one run each (the tool's `--fibre`, each checked the same way):

| fibre | base period | tape run from | calls run by the tape | calls run to learn | tapes given up | seconds |
|---|---|---|---|---|---|---|
| `$1B17` | 2,644,992 | 5,295,364 | 5,281,885 | 3,495 | 0 | 15.31 |
| `$1B17,$1AFF,$1496` | 661,248 | 1,327,875 | 8,903,485 | 349,384 | 0 | 11.74 |
| `$1B17,$1AFF,$1479` | 94,464 | never | 0 | 0 | 7 | 17.29 |
| `$F0,$F1,$148B,$1499` | none found | never | 0 | 0 | 2 | 17.26 |
| `$148E,$149A` (fast cells) | none found | never | 0 | 0 | 2 | 18.03 |
| `$5000` (never written) | none found | never | 0 | 0 | 2 | 17.28 |

A fibre that does not fit costs up to an eighth over no fibre here: the search for a period and
the recordings that come to nothing. `$1479` is read by code that writes the base, so every tape
recorded with it fails to join; the wait before the next doubles each time.

On the other four routines of the table above (Ghouls'n Ghosts' 32 songs each), four fibres
each, among them their slowest cells, their fastest and cells never written: every result
equalled the run without a fibre. None of them is run by a tape: each closes before one period
of any base tried has been recorded twice over.

Without a fibre the engine is the one measured above. `perf stat` of the core's `memo` example
on the Commando state, this engine against the one before it, five runs each, interleaved, at
load averages 2.0 to 4.5: 81.45 to 81.51 against 81.43 to 81.45 billion instructions, 39.5 to
40.4 against 39.7 to 40.7 billion cycles, 14.11 to 14.42 against 14.18 to 14.55 seconds.

## Masked orbit

`cargo run --release -p jennings-core --example mask -- PC 100000000 {brute|memo} STATE` on
post-init states, `$D000-$DFFF` volatile and the rest of RAM the state, one run each on a shared
host, each run beside the engine it is checked against (wall seconds; `brute` is the core's
`orbit` with a digest of all 60 KiB of state per call, `memo` is `memo_orbit` at `split`):

| routine | play | load | mask s | against | its s | perturbed calls | stepped | table runs | situation runs | verified |
|---|---|---|---|---|---|---|---|---|---|---|
| Commando | `$1003` | 16 | 1.95 | brute | 410.7 | 166,656 | 131,073 | 10,608 | 10,608 | 2,048 |
| Monty on the Run | `$8012` | 16 | 2.74 | memo | 5.48 | 298,240 | 88,195 | 28,611 | 28,611 | 2,048 |
| Rock | `$110C` | 17 | 1.56 | memo | 21.02 | 95,232 | 131,073 | 2,007 | 1,941 | 2,048 |

In every row the access and edge sets equalled the other engine's. The calls to the first repeat
of the whole state are 10,580,744 (Commando), 3,034,242 (Monty) and 15,208,706 (Rock); the
masked orbit gives none of them, since each has masked groups that change nothing a call does
and so are not followed.

Kept cells and their repeat: Commando 23 of 70 cells, tail 1, period 11,808; Monty 33 of 82,
tail 1, period 70,144; Rock 10 of 70, tail 1, period 2,208. Stepping runs to a budget of 2^17
calls before the groups are masked again by what the calls show, which is Commando's and Rock's
count. The followed groups on Commando include a 63-state pulse sweep with period 82,656 (all
its table runs); on Monty a 778-state group of nine cells with period 70,144 from a tail of
88,194.

### Fewer setup runs, across cores

The same three states, the engine of the section above (`main`) and the one that perturbs only
cells some call reads before writing, runs the trials, the group counts and the situation runs
across cores, and steps 2^14 calls before the first mask, back to back on a shared host (72
CPUs) at load average 33, two runs each, wall seconds:

| routine | main s | now s | main trials | now trials | main stepped | now stepped |
|---|---|---|---|---|---|---|
| Commando | 4.70, 5.34 | 0.79, 0.81 | 355,328 | 204,807 | 131,073 | 16,385 |
| Monty on the Run | 5.31, 4.58 | 5.61, 6.43 | 315,392 | 434,796 | 88,195 | 158,339 |
| Rock | 3.59, 4.35 | 0.62, 0.69 | 124,672 | 51,968 | 131,073 | 16,385 |

The access and edge sets are unchanged, and equal the memo's. Monty's first mask, from 65,537
calls, leaves out dependences that only states further on show: five retries, the last of
which adds none, step it on to 131,074 calls and four rounds of perturbation there find them.
