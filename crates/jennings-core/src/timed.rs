//! A source's drives of the wires in time: the lines it holds low from each tick on, with
//! each line's rise time after a release. docs/multicpu.md.

use crate::system::LINES;

const N: usize = LINES as usize;

/// What drives a source's lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A core's devices.
    Core,
    /// The embedder, between runs.
    Extra,
    /// `out` held low by `core` while `input` is low and the gate is not armed, or high
    /// and it is: `(tick, armed)` from each tick on.
    Gate {
        core: u32,
        out: u32,
        input: u32,
        armed: Vec<(u64, bool)>,
    },
}

/// One source's drives: `(tick, lines held low)` in time order, the first the state before
/// everything after it.
#[derive(Clone, Debug)]
pub(crate) struct Src {
    pub log: Vec<(u64, u32)>,
    /// Ticks a released line still reads low, per line, and where the source sets its own.
    pub rise: Box<[u64; N]>,
    pub own: Box<[Option<u64>; N]>,
    pub rise_mask: u32,
    pub max_rise: u64,
    pub kind: Kind,
}

impl Src {
    pub fn new(kind: Kind, line_rise: &[u64; N]) -> Self {
        let mut s = Src {
            log: vec![(0, 0)],
            rise: Box::new([0; N]),
            own: Box::new([None; N]),
            rise_mask: 0,
            max_rise: 0,
            kind,
        };
        s.refresh(line_rise);
        s
    }

    /// Take each line's rise from the source's own, else the line's.
    pub fn refresh(&mut self, line_rise: &[u64; N]) {
        self.rise_mask = 0;
        self.max_rise = 0;
        for l in 0..N {
            self.rise[l] = self.own[l].unwrap_or(line_rise[l]);
            if self.rise[l] > 0 {
                self.rise_mask |= 1 << l;
                self.max_rise = self.max_rise.max(self.rise[l]);
            }
        }
    }

    /// The entry in force at tick `at`: the last at or before it, else the first.
    #[inline(always)]
    fn idx(&self, at: u64) -> usize {
        let n = self.log.len();
        if self.log[n - 1].0 <= at {
            return n - 1;
        }
        self.log.partition_point(|e| e.0 <= at).saturating_sub(1)
    }

    /// The lines the source holds low at tick `at`, a release reading low until its rise
    /// time has passed.
    #[inline(always)]
    pub fn held(&self, at: u64) -> u32 {
        let last = self.log[self.log.len() - 1];
        if last.0 <= at && self.rise_mask & !last.1 == 0 {
            return last.1;
        }
        let i = self.idx(at);
        let m = self.log[i].1;
        let rm = self.rise_mask & !m;
        if rm == 0 {
            return m;
        }
        let mut extra = 0;
        let mut j = i;
        while j > 0 {
            let t = self.log[j].0;
            if t.saturating_add(self.max_rise) <= at {
                break;
            }
            let mut rel = self.log[j - 1].1 & !self.log[j].1 & rm & !extra;
            while rel != 0 {
                let l = rel.trailing_zeros();
                if at < t + self.rise[l as usize] {
                    extra |= 1 << l;
                }
                rel &= rel - 1;
            }
            j -= 1;
        }
        m | extra
    }

    /// The tick of the last change of `bit`, else the first entry's.
    fn last_change(&self, bit: u32) -> u64 {
        let log = &self.log;
        (1..log.len())
            .rev()
            .find(|&j| (log[j].1 ^ log[j - 1].1) & bit != 0)
            .map_or(log[0].0, |j| log[j].0)
    }

    /// Hold `bit` low (`low`) or release it from tick `at` on, not before its last change;
    /// whether anything changed.
    #[inline(always)]
    pub fn put(&mut self, bit: u32, low: bool, at: u64) -> bool {
        let n = self.log.len();
        let last = self.log[n - 1];
        if at >= last.0 {
            let held = if low { last.1 | bit } else { last.1 & !bit };
            if held == last.1 {
                return false;
            }
            let undoes = n > 1 && (last.1 ^ self.log[n - 2].1) & bit != 0;
            if last.0 == at && n > 1 && !undoes {
                self.log[n - 1].1 = held;
            } else {
                self.log.push((at, held));
            }
            return true;
        }
        self.put_before(bit, low, at)
    }

    /// [`Src::put`] before the last entry.
    #[cold]
    #[inline(never)]
    fn put_before(&mut self, bit: u32, low: bool, at: u64) -> bool {
        let last = self.log[self.log.len() - 1];
        if (last.1 & bit != 0) == low {
            return false;
        }
        let at = at.max(self.last_change(bit));
        let i = self.log.partition_point(|e| e.0 <= at);
        let prev = self.log[i.saturating_sub(1)];
        let undoes = i > 1 && (prev.1 ^ self.log[i - 2].1) & bit != 0;
        let mut k = i;
        if i > 1 && prev.0 == at && !undoes {
            self.log[i - 1].1 ^= bit;
        } else {
            self.log.insert(i, (at, prev.1 ^ bit));
            k += 1;
        }
        for e in &mut self.log[k..] {
            e.1 ^= bit;
        }
        true
    }

    /// Forget the changes of the lines in `mask` after tick `after` (all of them when
    /// `None`): those lines keep their state as of `after`, or are released.
    pub fn pop(&mut self, mask: u32, after: Option<u64>) {
        let keep = match after {
            Some(a) => self.log[self.idx(a)].1 & mask,
            None => 0,
        };
        for e in self.log.iter_mut() {
            if after.is_none_or(|a| e.0 > a) {
                e.1 = e.1 & !mask | keep;
            }
        }
        if after.is_none() {
            self.log[0].1 &= !mask;
        }
        let mut out: Vec<(u64, u32)> = Vec::with_capacity(self.log.len());
        for &e in &self.log {
            if out.last().is_none_or(|p| p.1 != e.1) {
                out.push(e);
            }
        }
        self.log = out;
    }

    /// Every tick on which a line of `mask` may change level by this source: an assertion's
    /// own, a release's plus its rise.
    pub fn events(&self, mask: u32, mut f: impl FnMut(u64)) {
        for j in 1..self.log.len() {
            let (t, m) = self.log[j];
            let p = self.log[j - 1].1;
            let mut ch = (m ^ p) & mask;
            while ch != 0 {
                let l = ch.trailing_zeros();
                if m >> l & 1 != 0 {
                    f(t);
                } else {
                    f(t + self.rise[l as usize]);
                }
                ch &= ch - 1;
            }
        }
    }

    /// The first tick after `after` on which a line of `mask` may change level by this
    /// source, as [`Src::events`] gives them; MAX when none.
    #[inline]
    pub fn next_event(&self, mask: u32, after: u64) -> u64 {
        let log = &self.log;
        let n = log.len();
        let last = log[n - 1].0;
        if last.saturating_add(self.max_rise) <= after {
            return u64::MAX;
        }
        let mut j = if n > 1 && log[n - 2].0.saturating_add(self.max_rise) <= after {
            n - 1
        } else {
            log.partition_point(|e| e.0.saturating_add(self.max_rise) <= after)
                .max(1)
        };
        let mut best = u64::MAX;
        while j < n {
            let (t, m) = log[j];
            if t >= best {
                break;
            }
            let mut ch = (m ^ log[j - 1].1) & mask;
            while ch != 0 {
                let l = ch.trailing_zeros();
                let e = if m >> l & 1 != 0 {
                    t
                } else {
                    t + self.rise[l as usize]
                };
                if e > after && e < best {
                    best = e;
                }
                ch &= ch - 1;
            }
            j += 1;
        }
        best
    }

    /// The changes of `bit` at or after tick `since`: `(tick, low)`.
    pub fn edges(&self, bit: u32, since: u64) -> Vec<(u64, bool)> {
        (1..self.log.len())
            .filter(|&j| (self.log[j].1 ^ self.log[j - 1].1) & bit != 0 && self.log[j].0 >= since)
            .map(|j| (self.log[j].0, self.log[j].1 & bit != 0))
            .collect()
    }

    /// Forget entries no read at or after tick `at` can reach.
    pub fn trim(&mut self, at: u64) {
        let keep = self.log.partition_point(|e| e.0 <= at).saturating_sub(1);
        self.log.drain(..keep);
        if let Kind::Gate { armed, .. } = &mut self.kind {
            let keep = armed.iter().rposition(|e| e.0 <= at).unwrap_or(0);
            armed.drain(..keep);
        }
    }

    /// This source as [`Src::trim`] at `cut` leaves it, its first entry moved up to `cut`:
    /// the same for every history that agrees from `cut` on.
    pub fn cut(&self, cut: u64) -> Src {
        let mut s = self.clone();
        s.trim(cut);
        s.log[0].0 = s.log[0].0.max(cut);
        if let Kind::Gate { armed, .. } = &mut s.kind {
            armed[0].0 = armed[0].0.max(cut);
        }
        s
    }

    pub fn save(&self, out: &mut Vec<u8>) {
        match &self.kind {
            Kind::Core => out.push(0),
            Kind::Extra => out.push(1),
            Kind::Gate {
                core,
                out: o,
                input,
                armed,
            } => {
                out.push(2);
                for v in [*core, *o, *input] {
                    out.extend(v.to_le_bytes());
                }
                out.extend((armed.len() as u64).to_le_bytes());
                for &(t, a) in armed {
                    out.extend(t.to_le_bytes());
                    out.push(a as u8);
                }
            }
        }
        for r in *self.own {
            out.extend(r.unwrap_or(u64::MAX).to_le_bytes());
        }
        out.extend((self.log.len() as u64).to_le_bytes());
        for &(at, held) in &self.log {
            out.extend(at.to_le_bytes());
            out.extend(held.to_le_bytes());
        }
    }

    pub fn load(s: &mut &[u8], line_rise: &[u64; N]) -> Result<Self, &'static str> {
        let kind = match take(s, 1)?[0] {
            0 => Kind::Core,
            1 => Kind::Extra,
            2 => {
                let core = take_u32(s)?;
                let out = take_u32(s)?;
                let input = take_u32(s)?;
                if out >= LINES || input >= LINES {
                    return Err("a gate on no line");
                }
                let n = take_u64(s)? as usize;
                if n > s.len() / 9 {
                    return Err("a gate log cut short");
                }
                let mut armed = Vec::with_capacity(n);
                for _ in 0..n {
                    let t = take_u64(s)?;
                    armed.push((t, take(s, 1)?[0] != 0));
                }
                Kind::Gate {
                    core,
                    out,
                    input,
                    armed,
                }
            }
            _ => return Err("a source of no kind"),
        };
        let mut src = Src::new(kind, line_rise);
        for own in src.own.iter_mut() {
            let r = take_u64(s)?;
            *own = (r != u64::MAX).then_some(r);
        }
        src.refresh(line_rise);
        let n = take_u64(s)? as usize;
        if n == 0 || n > s.len() / 12 {
            return Err("a wire log cut short");
        }
        src.log.clear();
        for _ in 0..n {
            let at = take_u64(s)?;
            src.log.push((at, take_u32(s)?));
        }
        Ok(src)
    }
}

fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
    if s.len() < n {
        return Err("a system state cut short");
    }
    let (v, rest) = s.split_at(n);
    *s = rest;
    Ok(v)
}

pub(crate) fn take_u64(s: &mut &[u8]) -> Result<u64, &'static str> {
    Ok(u64::from_le_bytes(take(s, 8)?.try_into().expect("8")))
}

pub(crate) fn take_u32(s: &mut &[u8]) -> Result<u32, &'static str> {
    Ok(u32::from_le_bytes(take(s, 4)?.try_into().expect("4")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(rise: u64) -> Src {
        let mut r = [0; N];
        r[0] = rise;
        Src::new(Kind::Extra, &r)
    }

    #[test]
    fn a_release_reads_low_until_its_rise_has_passed() {
        let mut s = src(4);
        assert!(s.put(1, true, 10) && s.put(1, false, 20));
        assert!(!s.put(1, false, 30));
        let held: Vec<u32> = [9, 10, 19, 20, 23, 24].iter().map(|&t| s.held(t)).collect();
        assert_eq!(held, [0, 1, 1, 1, 1, 0]);
        let mut ev = Vec::new();
        s.events(1, |t| ev.push(t));
        assert_eq!(ev, [10, 24]);
        assert_eq!(s.edges(1, 0), [(10, true), (20, false)]);
        assert_eq!(s.edges(1, 15), [(20, false)]);
    }

    #[test]
    fn a_pulse_of_no_width_still_holds_for_its_rise() {
        let mut s = src(3);
        s.put(1, true, 5);
        s.put(2, true, 5);
        s.put(1, false, 5);
        assert_eq!(s.log.len(), 3);
        assert_eq!((s.held(5), s.held(7), s.held(8)), (3, 3, 2));
    }

    #[test]
    fn a_change_before_scheduled_ones_lands_in_time_and_not_before_the_last_of_its_line() {
        let mut s = src(0);
        s.put(2, true, 50);
        s.put(2, false, 60);
        s.put(1, true, 20);
        assert_eq!(s.log, [(0, 0), (20, 1), (50, 3), (60, 1)]);
        s.put(2, true, 30);
        assert_eq!(s.log, [(0, 0), (20, 1), (50, 3), (60, 1), (60, 3)]);
        assert!(!s.put(2, true, 10));
        s.put(1, false, 55);
        assert_eq!((s.held(54), s.held(55), s.held(60)), (3, 2, 2));
    }

    #[test]
    fn popping_keeps_the_state_after_a_tick_or_releases_everything() {
        let mut s = src(0);
        s.put(1, true, 10);
        s.put(2, true, 15);
        s.put(1, false, 20);
        s.put(1, true, 30);
        s.pop(1, Some(20));
        assert_eq!(s.log, [(0, 0), (10, 1), (15, 3), (20, 2)]);
        s.pop(3, None);
        assert_eq!(s.log, [(0, 0)]);
    }

    #[test]
    fn trimming_keeps_the_entry_in_force() {
        let mut s = src(0);
        s.put(1, true, 10);
        s.put(1, false, 20);
        s.trim(15);
        assert_eq!(s.log, [(10, 1), (20, 0)]);
        assert_eq!(s.held(12), 1);
    }

    #[test]
    fn a_source_saves_and_loads() {
        let mut s = Src::new(
            Kind::Gate {
                core: 1,
                out: 2,
                input: 3,
                armed: vec![(0, false), (9, true)],
            },
            &[0; N],
        );
        s.own[2] = Some(7);
        s.refresh(&[0; N]);
        s.put(4, true, 11);
        let mut out = Vec::new();
        s.save(&mut out);
        let mut r = out.as_slice();
        let t = Src::load(&mut r, &[0; N]).expect("load");
        assert!(r.is_empty());
        assert_eq!((t.log, t.kind, t.rise[2]), (s.log, s.kind, 7));
        for cut in [0, 5, 40, out.len() - 1] {
            assert!(Src::load(&mut &out[..cut], &[0; N]).is_err());
        }
        let mut bad = out.clone();
        bad[0] = 9;
        assert!(Src::load(&mut bad.as_slice(), &[0; N]).is_err());
    }

    #[test]
    fn next_event_is_the_first_of_the_events_after_a_tick() {
        let mut seed = 7u64;
        let mut rand = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..200 {
            let mut lr = [0u64; N];
            for r in lr.iter_mut().take(4) {
                *r = rand(3) * rand(20);
            }
            let mut s = Src::new(Kind::Extra, &lr);
            let mut t = 0;
            for _ in 0..rand(30) {
                t += rand(10);
                s.put(1 << rand(4), rand(2) == 0, t);
            }
            for mask in [1, 2, 5, 15, u32::MAX] {
                for after in 0..t + 70 {
                    let mut want = u64::MAX;
                    s.events(mask, |e| {
                        if e > after && e < want {
                            want = e;
                        }
                    });
                    assert_eq!(s.next_event(mask, after), want, "{mask} {after}");
                }
            }
        }
    }
}
