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

## Proven orbit from the flow

`tools/flow_survey.py run` on HVSC: for each sampled PSID with a play address, the first song's
post-init state from gravity-inversion's `liftcheck.song_states`. `memo.flow` was run against
`memo.orbit` over the same whole state (`memo.state_cells`: RAM but `$D000-$DFFF`, and the
carried registers), with a limit of 4,000,000 calls and 2 threads per process, on a 32-CPU host.

| sample | same | wrong | reference open | reference volatile | memo-first | fed | kept | fallback |
|---|---|---|---|---|---|---|---|---|
| 10,000, seed 20261129 | 8,806 | 0 | 311 | 883 | 9,298 | 148 | 119 | 435 |
| 2,000, seed 7 | 1,744 | 0 | 76 | 179 (and 1 jam) | 1,836 | 36 | 17 | 111 |

Of the 311 tunes the memo leaves open on the 10,000-tune sample, 38 are proven by the fed
route and 42 by the kept route; of the 76 on the second sample, 7 and 9. Every kept result is
exact: the route has no upper-bound outcome.

These are seconds on the 10,000-tune sample, by route and by how the memo ends:

| route | memo ends | tunes | flow | memo |
|---|---|---|---|---|
| memo-first | closed | 8,415 | 365.3 | 366.3 |
| memo-first | volatile | 883 | 5.8 | 5.8 |
| fed | closed | 110 | 137.6 | 172.6 |
| fed | open | 38 | 46.9 | 184.8 |
| kept | closed | 77 | 292.8 | 97.9 |
| kept | open | 42 | 167.3 | 199.2 |
| fallback | closed | 204 | 817.5 | 333.2 |
| fallback | open | 231 | 2,279.0 | 1,410.7 |

A fallback pays for learning over 2^18 calls and for following units up to `kept.RUNS`
situations before the memo runs. A situation run costs a call from Python.

Named tunes, against the memo over the whole state with a limit of 4,000,000 calls:

| tune | memo | memo s | flow route | flow s | accesses | edges |
|---|---|---|---|---|---|---|
| Commando | open at 4,000,000 | 2.4 | kept: 21 of 38 fed cells kept, 6 units, period 11,808, no runs | 1.4 | 2,972 = 2,972 | 376 = 376 |
| Monty on the Run | closed at 3,034,242 | 1.9 | fallback | 5.3 | 5,343 = 5,343 | 374 = 374 |
| Y2K-Ending | closed at 2,946,432 | 1.7 | kept: 46 of 85 fed cells kept, 8 units, period 2, no runs | 1.7 | 2,048 = 2,048 | 565 = 565 |

Monty on the Run takes the kept route when following is unbounded, needing 1,621,841 situations
run, more than `kept.RUNS`.

### Units followed by the native core

The same gate with each unit followed natively on a thread of its own, and `kept.RUNS` at 2^22:

| sample | same | wrong | reference open | reference volatile | memo-first | fed | kept | fallback |
|---|---|---|---|---|---|---|---|---|
| 10,000, seed 20261129 | 8,806 | 0 | 311 | 883 | 9,298 | 148 | 188 | 366 |
| 2,000, seed 7 | 1,744 | 0 | 76 | 179 (and 1 jam) | 1,836 | 36 | 31 | 97 |

Of the 311 tunes the memo leaves open on the 10,000-tune sample, 38 are proven by the fed route
and 76 by the kept route; of the 76 on the second sample, 7 and 18.

| route | memo ends | tunes | flow | memo |
|---|---|---|---|---|
| memo-first | closed | 8,415 | 386.3 | 385.0 |
| memo-first | volatile | 883 | 6.1 | 6.1 |
| fed | closed | 110 | 150.0 | 179.7 |
| fed | open | 38 | 51.0 | 190.5 |
| kept | closed | 112 | 430.8 | 160.1 |
| kept | open | 76 | 374.1 | 426.4 |
| fallback | closed | 169 | 586.8 | 292.7 |
| fallback | open | 197 | 3,078.5 | 1,277.2 |

All three named tunes take the kept route: Commando in 0.9 s, Monty on the Run in 5.8 s
(1,621,841 situations run) and Y2K-Ending in 1.1 s. The sets of each equal the memo's.

### Situations run through the memo

The same gate with each unit's situations run through one memo (`memo_calls`) and its
transitions tabled by a mixed hash of their bytes, at load averages 120 to 155 on a 72-CPU host,
14 jobs of 2 CPUs:

| sample | same | wrong | reference open | reference volatile | memo-first | fed | kept | fallback |
|---|---|---|---|---|---|---|---|---|
| 10,000, seed 20261129 | 8,806 | 0 | 311 | 883 | 9,298 | 148 | 188 | 366 |
| 2,000, seed 7 | 1,744 | 0 | 76 | 179 (and 1 jam) | 1,836 | 36 | 31 | 97 |

Every tune of both samples took the route, verdict, counts (situations run and calls stepped
included) and numbers of accesses and edges it took above. The host's load made every route
slower, memo-first included (386.3 s against 803.2 s with nothing changed on that route), so
the gate's seconds are not compared with those above.

`memo.flow` before and after, back to back on each tune, 2 CPUs each, at load averages 20 to
60 (wall seconds); every result's end, route, counts, accesses and edges were equal:

| tune | route | before | after |
|---|---|---|---|
| Ingame | kept | 40.0 | 13.9 |
| Opium tune 2 | kept | 34.0 | 14.0 |
| Leci Ciurkiem | fallback, memo open | 78.5 | 33.6 |
| Waiting | kept | 49.0 | 23.4 |
| Monty on the Run | kept | 21.2 | 10.5 |
| Black Sabbath | kept | 34.1 | 18.2 |
| OftenHide Tour | kept | 50.2 | 33.7 |
| Cpremizx8two (2SID) | fallback, memo open | 96.1 | 76.6 |
| Sunny | kept | 41.1 | 32.6 |
| Commando | kept, no situations run | 3.1 | 3.2 |
| Peaceful Beauty | fed | 5.2 | 5.2 |
| Trinket | fallback, memo closed | 20.3 | 20.3 |

On Waiting the memo replays 22 units per situation: 4,128,127 situations emulate 956,632
instructions in all. The rest is setting each situation's cells and putting back what the one
before wrote. Trinket's time is the taint learning, which this does not change.

### Repeats past the calls learned

The same gate with the `fed-far` and `kept-far` routes ([memo.md](memo.md#proven-orbit-from-the-flow-of-the-calls))
taken where the fallback stays open, 16 jobs of 2 CPUs on a 72-CPU host shared with other work:

| sample | same | wrong | reference open | reference volatile | memo-first | fed | kept | fed-far | kept-far | fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000, seed 20261129 | 8,806 | 0 | 311 | 883 | 9,298 | 148 | 188 | 9 | 9 | 348 |
| 2,000, seed 7 | 1,744 | 0 | 76 | 179 (and 1 jam) | 1,836 | 36 | 31 | 3 | 2 | 92 |

Of the tunes the fallback left open, `fed-far` proves 9 and 3 and `kept-far` 9 and 2; every other
tune takes the route it took before. The 215 tunes the fallback closes (169 and 46) were also
gated with `fed-far` taken before the fallback: each took `fed-far` and had the reference's sets.

Seconds of the 463 tunes of both samples that reach the fallback, against the same tunes with
`fed-far` and `kept-far` taken before it, and the memo over the whole state:

| route | memo ends | tunes | flow | flow, far routes first | memo |
|---|---|---|---|---|---|
| fallback | closed | 215 | 1,235.1 | 4,498.5 | 577.0 |
| fallback | open | 225 | 8,719.8 | 8,927.0 | 2,268.2 |
| fed-far | open | 12 | 317.1 | 216.5 | 104.5 |
| kept-far | open | 11 | 701.6 | 596.9 | 111.6 |

A tune the far routes prove pays for the fallback's memo first; one left open pays for the
fallback and both routes' memos.

`tools/open_survey.py` on the 248 tunes the fallback left open on both samples before these
routes, the fed cells learned over 2^18 calls and the window 2^20:

| class | tunes |
|---|---|
| fed cells repeat within 4,000,000 calls (all now `fed-far`) | 12 |
| kept cells repeat past the calls learned | 23 (11 now `kept-far`) |
| a unit's following passes `kept.RUNS` | 65 |
| a unit's following passes `kept.CHAIN` or fails a check | 11 |
| a fed cell without a period of its own over the window | 82 |
| every fed cell periodic, their least common multiple past the limit | 55 |

The cells that keep the whole state of the first class from repeating are stored and never read
into an address or a branch: song clocks that a note's start steps, 16-bit timers and bytes of
the stack page. In the last two classes the cells without a period are mostly ones a branch reads
directly (704 of 776): filter and pulse-width sweeps whose carry or end value a branch tests,
counters a note's length resets, and the carry flag at entry. Their least common multiples run
from 4,173,312 to 399,188,173,824, median 18,144,504.

### Each learning used once

`memo.flow` keeps the last components it learned and what their census saw (`_Seen`), so `_far`
starts from the components `_fed` learned, the fed calls' accesses and edges (`_events`,
`kept_orbit`) come from the census learned on rather than a new one, and a relearning by the
`kept-far` route records the fed cells already known, its trajectory then taken from the census
where they still hold the new fed cells. The census itself is let go once learned. The 866 tunes
of both samples that take any route but `memo-first` (702 and 164), 0.28.4 against these
changes, each sample's two runs side by side, 16 jobs of 2 CPUs each on separate CPUs:

| route | tunes | 0.28.4 s | flow-repeats s |
|---|---|---|---|
| fed | 184 | 504.0 | 468.7 |
| kept | 219 | 1,413.1 | 1,182.2 |
| fed-far | 12 | 336.0 | 278.3 |
| kept-far | 11 | 756.3 | 617.0 |
| fallback | 440 | 10,749.0 | 10,428.9 |
| all | 866 | 13,758.4 | 12,975.1 |

Every tune took the same route, with the same counts and the same sets (equal digests of its
accesses and edges), and none was wrong against the memo over the whole state. Xonox end
(`kept-far`) went from 152.7 to 107.3 s, Hallax 2 Niobia test (fallback) from 207.2 to 187.2 s,
Peaceful Beauty (`fed`) from 5.3 to 3.8 s. The peak memory of Hallax 2 Niobia test's flow went
from 6.60 to 6.93 GiB, for the recorded cells.
