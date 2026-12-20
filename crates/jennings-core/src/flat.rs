//! A flat 65536-byte memory: RAM, per-4096-byte read-only overlays, I/O blocks,
//! address watch sets and a raster model, with a hook trait for watch hits.

use std::cell::{Cell, OnceCell};

use crate::bus::Bus;
use crate::cpu::Cpu;

/// What a non-fetch access is, as the [`Hooks`] see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Data LOAD/STORE.
    Data,
    /// Stack-page push/pull.
    Stack,
    /// Interrupt vectors and the `JMP (ind)` pointer.
    Other,
    /// The embedder's own `peek`/`poke`.
    Host,
}

/// A 128-bit digest of 16-byte blocks, two multiply-fold lanes wide.
pub struct Digest(u64, u64);

impl Default for Digest {
    fn default() -> Self {
        Self::new()
    }
}

const DIGEST_K: [u64; 4] = [
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
];

#[inline(always)]
fn mum(a: u64, b: u64) -> u64 {
    let r = a as u128 * b as u128;
    r as u64 ^ (r >> 64) as u64
}

impl Digest {
    #[inline(always)]
    pub fn new() -> Self {
        Digest(DIGEST_K[0], DIGEST_K[1])
    }

    /// Fold in one block `(a, b)`.
    #[inline(always)]
    pub fn mix(&mut self, a: u64, b: u64) {
        let k = DIGEST_K;
        self.0 = mum(a ^ k[2] ^ self.0, b ^ k[3]);
        self.1 = mum(a ^ k[1] ^ self.1, b.rotate_left(29) ^ k[0]);
    }

    /// Fold in `bytes` 16 at a time, the last block zero-padded and marked with its length.
    #[inline(always)]
    pub fn bytes(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<16>();
        for c in chunks {
            self.block(c, 0);
        }
        let mut tail = [0u8; 16];
        tail[..rest.len()].copy_from_slice(rest);
        self.block(&tail, rest.len() as u64);
    }

    /// Fold in the block `c`, `mark` folded into its high word.
    #[inline(always)]
    pub fn block(&mut self, c: &[u8; 16], mark: u64) {
        let (lo, hi) = c.split_at(8);
        let word = |w: &[u8]| u64::from_le_bytes(w.try_into().unwrap());
        self.mix(word(lo), word(hi) ^ mark);
    }

    /// The digest after `n`, the count of bytes folded in.
    #[inline(always)]
    pub fn finish(mut self, n: u64) -> u128 {
        self.mix(n, n.rotate_left(32));
        (mum(self.0, DIGEST_K[1]) as u128) << 64 | mum(self.1, DIGEST_K[2]) as u128
    }
}

/// Embedder callbacks; [`FlatMemory`] calls them only for watched addresses.
pub trait Hooks {
    /// A read of a read-watched address; `Some(v)` substitutes `v`.
    fn read_hit(&mut self, _mem: &FlatMemory, _addr: u16, _access: Access) -> Option<u8> {
        None
    }

    /// A write to a write-watched address; returns the value to store.
    fn write_hit(&mut self, _mem: &FlatMemory, _addr: u16, v: u8, _access: Access) -> u8 {
        v
    }

    /// A data LOAD of a load-observed address, after it completed.
    fn observe_load(&mut self, _mem: &FlatMemory, _addr: u16) {}

    /// A data STORE of a store-observed address with the instruction's value.
    fn observe_store(&mut self, _mem: &FlatMemory, _addr: u16, _v: u8) {}

    /// A non-fetch read of an I/O block while it is mapped.
    fn io_read(&mut self, mem: &FlatMemory, addr: u16) -> u8 {
        mem.ram(addr)
    }

    /// A write to an I/O block while it is mapped.
    fn io_write(&mut self, mem: &FlatMemory, addr: u16, v: u8) {
        mem.set_ram(addr, v)
    }
}

/// [`Hooks`] that do nothing: watches are inert, I/O blocks are RAM.
pub struct NoHooks;

impl Hooks for NoHooks {}

/// A beam counter read from the cycle count: `line = cycles / cycles_per_line % lines`.
///
/// `counter` reads the line's low byte; bit `high_bit` of `control` reads the line's bit 8,
/// the rest of `control` its RAM. Both answer only while their 4096-byte block is mapped I/O.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster {
    pub counter: u16,
    pub control: u16,
    pub high_bit: u8,
    pub cycles_per_line: u32,
    pub lines: u32,
}

const R_SUB: u8 = 1;
const R_OBS: u8 = 2;
const R_RASTER: u8 = 4;
const R_MAPPED: u8 = 8;
const W_SUB: u8 = 1;
const W_OBS: u8 = 2;
const W_IO: u8 = 4;

/// Set every address in `lo..hi` (`lo < hi <= 0x10000`), a word at a time.
pub(crate) fn set_range(words: &[Cell<u64>], lo: u32, hi: u32) {
    let (first, last) = (lo as usize >> 6, (hi - 1) as usize >> 6);
    for (i, w) in words[first..=last].iter().enumerate() {
        let from = if i == 0 { lo & 63 } else { 0 };
        let to = if first + i == last {
            (hi - 1) % 64 + 1
        } else {
            64
        };
        w.set(w.get() | (!0u64 >> (64 - (to - from))) << from);
    }
}

/// Bitmap over the 16-bit address space.
struct Bits(OnceCell<Box<[Cell<u64>]>>);

impl Bits {
    fn new() -> Self {
        Bits(OnceCell::new())
    }

    fn words(&self) -> &[Cell<u64>] {
        self.0
            .get_or_init(|| vec![Cell::new(0); BITMAP / 8].into_boxed_slice())
    }

    #[inline(always)]
    fn get(&self, a: u16) -> bool {
        self.0.get().unwrap()[a as usize >> 6].get() >> (a & 63) & 1 != 0
    }

    fn set(&self, a: u16, on: bool) {
        if !on && self.0.get().is_none() {
            return;
        }
        let w = &self.words()[a as usize >> 6];
        let m = 1u64 << (a & 63);
        w.set(if on { w.get() | m } else { w.get() & !m });
    }

    fn clear_page(&self, page: usize) {
        self.words()[page * 4..page * 4 + 4]
            .iter()
            .for_each(|w| w.set(0));
    }

    fn page_any(&self, page: usize) -> bool {
        self.0
            .get()
            .is_some_and(|words| words[page * 4..page * 4 + 4].iter().any(|w| w.get() != 0))
    }

    fn save(&self, out: &mut Vec<u8>) {
        if let Some(words) = self.0.get() {
            out.extend(words.iter().flat_map(|w| w.get().to_le_bytes()));
        } else {
            out.resize(out.len() + BITMAP, 0);
        }
    }

    fn load(&self, words: &[u8]) {
        if self.0.get().is_none() && words.iter().all(|&b| b == 0) {
            return;
        }
        for (w, b) in self.words().iter().zip(words.as_chunks::<8>().0) {
            w.set(u64::from_le_bytes(*b));
        }
    }

    /// Replace the set with the union of half-open `ranges`, keeping `flag` in `pages`
    /// equal to [`Bits::page_any`]: only flagged pages are cleared.
    fn replace(
        &self,
        pages: &[Cell<u8>; 256],
        flag: u8,
        ranges: impl IntoIterator<Item = (u32, u32)>,
    ) {
        for (p, c) in pages.iter().enumerate() {
            if c.get() & flag != 0 {
                self.clear_page(p);
                c.set(c.get() & !flag);
            }
        }
        for (lo, hi) in ranges {
            let hi = hi.min(0x10000);
            if lo < hi {
                set_range(self.words(), lo, hi);
                pages[lo as usize >> 8..=(hi - 1) as usize >> 8]
                    .iter()
                    .for_each(|c| c.set(c.get() | flag));
            }
        }
    }
}

/// The bytes of one address bitmap in [`FlatMemory::save_watches`].
const BITMAP: usize = 0x10000 / 8;

/// The length of a [`FlatMemory::save_watches`].
pub const WATCHES: usize = 4 * BITMAP + 1;

/// The layout version [`FlatMemory::save_state`] writes first.
const STATE_VERSION: u8 = 1;

/// The version [`FlatMemory::save_state_with`] writes first for a state without RAM.
const LAYOUT_VERSION: u8 = 2;

/// A cursor over a saved state.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        if self.0.len() < n {
            return Err("a memory state cut short");
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u16(&mut self) -> Result<u16, &'static str> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("2 bytes"),
        ))
    }

    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

fn cells(n: usize) -> Box<[Cell<u8>]> {
    (0..n).map(|_| Cell::new(0)).collect()
}

/// A pointer to a live 65536-byte `Cell<u8>` array (RAM or the overlay shadow).
#[derive(Clone, Copy)]
struct Base(*const Cell<u8>);

// SAFETY: it points into memory owned by (or guaranteed to) the `FlatMemory` holding it,
// which the embedder already serialises.
unsafe impl Send for Base {}

/// The 65536-byte RAM: owned, or borrowed from an external writable buffer, read through one pointer.
struct Ram {
    ptr: *const Cell<u8>,
    _owned: Option<Box<[Cell<u8>]>>,
}

// SAFETY: `ptr` points into `_owned` or at memory the embedder guarantees
// ([`FlatMemory::with_shared_ram`]); `Cell` access is already the embedder's to serialise.
unsafe impl Send for Ram {}

impl Ram {
    fn owned() -> Self {
        let b = cells(0x10000);
        Ram {
            ptr: b.as_ptr(),
            _owned: Some(b),
        }
    }
}

impl std::ops::Deref for Ram {
    type Target = [Cell<u8>];

    #[inline(always)]
    fn deref(&self) -> &[Cell<u8>] {
        // SAFETY: `ptr` is valid for 0x10000 bytes while `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, 0x10000) }
    }
}

/// Exact division by a fixed `d > 0` through a precomputed reciprocal: the quotient
/// estimate `n * floor((2^64 - 1) / d) >> 64` is `n / d` or one less.
#[derive(Clone, Copy, Debug)]
struct Recip {
    d: u64,
    m: u64,
}

impl Recip {
    fn new(d: u64) -> Self {
        assert!(d > 0, "divisor must be positive");
        Recip { d, m: u64::MAX / d }
    }

    #[inline(always)]
    fn divrem(self, n: u64) -> (u64, u64) {
        let q = ((n as u128 * self.m as u128) >> 64) as u64;
        let r = n - q * self.d;
        if r >= self.d {
            (q + 1, r - self.d)
        } else {
            (q, r)
        }
    }
}

/// The cells written on every instruction or load, padded inline (no indirection)
/// so memories driven from parallel threads never share their cache lines.
#[derive(Default)]
#[repr(C)]
struct Hot {
    _before: [u64; 16],
    now: Cell<u64>,
    last_load: Cell<Option<u16>>,
    _after: [u64; 16],
}

/// 65536-byte RAM plus a page table of sixteen 4096-byte pages.
///
/// Reads of an overlaid page come from its image, writes always reach RAM
/// (ROM over RAM). Mutation goes through `&self`, so a hook may
/// rebank, poke or (un)watch from inside an access.
pub struct FlatMemory {
    ram: Ram,
    shadow: OnceCell<Box<[Cell<u8>]>>,
    /// Per 4096-byte block, the 65536-byte array fetches read: RAM, or `shadow` when overlaid.
    fetch_base: [Cell<Base>; 16],
    rpage: [Cell<u8>; 256],
    wpage: [Cell<u8>; 256],
    rsub: Bits,
    wsub: Bits,
    robs: Bits,
    wobs: Bits,
    overlay: Cell<u16>,
    /// Bit `b` set: 4096-byte block `b` is mapped I/O.
    io: Cell<u16>,
    raster: Cell<Option<Raster>>,
    /// For the raster: dividers by `cycles_per_line * lines` (a frame) and `cycles_per_line`.
    beam_div: Cell<(Recip, Recip)>,
    hot: Hot,
    stack_obs: Cell<bool>,
}

impl Default for FlatMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatMemory {
    pub fn new() -> Self {
        Self::with_ram(Ram::owned())
    }

    fn with_ram(ram: Ram) -> Self {
        let base = ram.ptr;
        FlatMemory {
            ram,
            shadow: OnceCell::new(),
            fetch_base: std::array::from_fn(|_| Cell::new(Base(base))),
            rpage: std::array::from_fn(|_| Cell::new(0)),
            wpage: std::array::from_fn(|_| Cell::new(0)),
            rsub: Bits::new(),
            wsub: Bits::new(),
            robs: Bits::new(),
            wobs: Bits::new(),
            overlay: Cell::new(0),
            io: Cell::new(0),
            raster: Cell::new(None),
            beam_div: Cell::new((Recip::new(1), Recip::new(1))),
            hot: Hot::default(),
            stack_obs: Cell::new(false),
        }
    }

    /// A memory whose RAM is the 0x10000 bytes at `ram`, not a copy.
    ///
    /// # Safety
    /// `ram` must be valid for reads and writes of 0x10000 bytes for the life of the
    /// returned value, and written by nothing else while a [`Cpu`] runs on it.
    pub unsafe fn with_shared_ram(ram: *mut u8) -> Self {
        Self::with_ram(Ram {
            ptr: ram as *const Cell<u8>,
            _owned: None,
        })
    }

    /// The RAM as cells (`Cell<u8>` is `u8`-layout: `as_ptr` is a byte buffer).
    pub fn ram_cells(&self) -> &[Cell<u8>] {
        &self.ram
    }

    #[inline(always)]
    pub fn ram(&self, addr: u16) -> u8 {
        self.ram[addr as usize].get()
    }

    #[inline(always)]
    pub fn set_ram(&self, addr: u16, v: u8) {
        self.ram[addr as usize].set(v)
    }

    /// Map 4096-byte page `page` to read from `image` (exactly 4096 bytes), or back to RAM.
    pub fn set_page(&self, page: u8, image: Option<&[u8]>) {
        let base = (page as usize & 15) << 12;
        let bit = 1u16 << (page & 15);
        let ptr = match image {
            Some(img) => {
                assert_eq!(img.len(), 0x1000, "page image must be 4096 bytes");
                let shadow = self.shadow.get_or_init(|| cells(0x10000));
                for (c, &b) in shadow[base..base + 0x1000].iter().zip(img) {
                    c.set(b);
                }
                self.overlay.set(self.overlay.get() | bit);
                shadow.as_ptr()
            }
            None => {
                self.overlay.set(self.overlay.get() & !bit);
                self.ram.ptr
            }
        };
        self.fetch_base[page as usize & 15].set(Base(ptr));
        self.refresh_block(page & 15);
    }

    /// Whether page `page` reads from an overlay image.
    pub fn page_mapped(&self, page: u8) -> bool {
        self.overlay.get() >> (page & 15) & 1 != 0
    }

    /// Map the 4096-byte blocks whose bits are set in `blocks` as I/O: reads/writes there route
    /// to the hooks and the raster answers there.
    pub fn set_io(&self, blocks: u16) {
        let changed = self.io.replace(blocks) ^ blocks;
        for b in 0..16u8 {
            if changed >> b & 1 != 0 {
                self.refresh_block(b);
            }
        }
    }

    /// The 4096-byte blocks mapped as I/O, one bit each.
    pub fn io(&self) -> u16 {
        self.io.get()
    }

    /// Follow the beam at the cycle count with `model`; None disables. Panics on a zero
    /// `cycles_per_line` or `lines`, or a `high_bit` past 7.
    pub fn set_raster(&self, model: Option<Raster>) {
        if let Some(m) = model {
            assert!(m.cycles_per_line > 0 && m.lines > 0 && m.high_bit < 8);
            let frame = Recip::new(m.cycles_per_line as u64 * m.lines as u64);
            self.beam_div
                .set((frame, Recip::new(m.cycles_per_line as u64)));
        }
        let old = self.raster.replace(model);
        for m in [old, model].into_iter().flatten() {
            self.refresh((m.counter >> 8) as usize);
            self.refresh((m.control >> 8) as usize);
        }
    }

    pub fn raster(&self) -> Option<Raster> {
        self.raster.get()
    }

    /// The cycle count raster reads use (the CPU's, at the access's instruction start).
    pub fn now(&self) -> u64 {
        self.hot.now.get()
    }

    pub fn set_now(&self, cycles: u64) {
        self.hot.now.set(cycles)
    }

    /// The address of the most recent data LOAD, None before the first.
    pub fn last_load(&self) -> Option<u16> {
        self.hot.last_load.get()
    }

    pub fn watch_read(&self, addr: u16, on: bool) {
        self.rsub.set(addr, on);
        self.refresh(addr as usize >> 8);
    }

    pub fn watch_write(&self, addr: u16, on: bool) {
        self.wsub.set(addr, on);
        self.refresh(addr as usize >> 8);
    }

    /// Also report `PHA`/`PHP`/`PLA`/`PLP` page-1 accesses to the load/store observers.
    pub fn observe_stack(&self, on: bool) {
        self.stack_obs.set(on)
    }

    #[inline(always)]
    fn observed(&self, access: Access) -> bool {
        access == Access::Data || (access == Access::Stack && self.stack_obs.get())
    }

    pub fn observe_load(&self, addr: u16, on: bool) {
        self.robs.set(addr, on);
        self.refresh(addr as usize >> 8);
    }

    pub fn observe_store(&self, addr: u16, on: bool) {
        self.wobs.set(addr, on);
        self.refresh(addr as usize >> 8);
    }

    /// Observe data loads of exactly the union of half-open `ranges` (clamped to the address space).
    ///
    /// Costs the currently observed pages plus the words the ranges cover.
    pub fn observe_loads(&self, ranges: impl IntoIterator<Item = (u32, u32)>) {
        self.robs.replace(&self.rpage, R_OBS, ranges);
    }

    /// Observe data stores of exactly the union of half-open `ranges` (clamped to the address space).
    pub fn observe_stores(&self, ranges: impl IntoIterator<Item = (u32, u32)>) {
        self.wobs.replace(&self.wpage, W_OBS, ranges);
    }

    fn refresh_block(&self, block: u8) {
        for p in (block as usize) << 4..((block as usize) + 1) << 4 {
            self.refresh(p);
        }
    }

    fn refresh(&self, p: usize) {
        let block = (p >> 4) as u16;
        let io = self.io.get() >> block & 1 != 0;
        let mut r = 0;
        if self.rsub.page_any(p) {
            r |= R_SUB;
        }
        if self.robs.page_any(p) {
            r |= R_OBS;
        }
        let beam = |m: Raster| p == (m.counter >> 8) as usize || p == (m.control >> 8) as usize;
        if io && self.raster.get().is_some_and(beam) {
            r |= R_RASTER;
        }
        if io || self.overlay.get() >> block & 1 != 0 {
            r |= R_MAPPED;
        }
        let mut w = 0;
        if self.wsub.page_any(p) {
            w |= W_SUB;
        }
        if self.wobs.page_any(p) {
            w |= W_OBS;
        }
        if io {
            w |= W_IO;
        }
        self.rpage[p].set(r);
        self.wpage[p].set(w);
    }

    /// The byte an opcode fetch of `addr` reads: RAM, or the page's image where one is mapped.
    #[inline(always)]
    pub fn fetched(&self, addr: u16) -> u8 {
        self.fetch(addr)
    }

    #[inline(always)]
    fn fetch(&self, addr: u16) -> u8 {
        // SAFETY: every `fetch_base` entry is a live 65536-byte array and `addr` < 0x10000.
        unsafe {
            (*self.fetch_base[addr as usize >> 12]
                .get()
                .0
                .add(addr as usize))
            .get()
        }
    }

    fn mapped<H: Hooks>(&self, h: &mut H, addr: u16) -> u8 {
        if self.overlay.get() >> (addr >> 12) & 1 != 0 {
            self.fetch(addr)
        } else if self.io.get() >> (addr >> 12) & 1 != 0 {
            h.io_read(self, addr)
        } else {
            self.ram(addr)
        }
    }

    fn beam(&self, addr: u16) -> Option<u8> {
        let m = self.raster.get()?;
        let (frame, cpl) = self.beam_div.get();
        let line = cpl.divrem(frame.divrem(self.hot.now.get()).1).0 as u32;
        if addr == m.counter {
            Some(line as u8)
        } else if addr == m.control {
            let bit = 1u8 << m.high_bit;
            Some(self.ram(addr) & !bit | ((line >> 8) as u8 & 1) << m.high_bit)
        } else {
            None
        }
    }

    #[inline(always)]
    fn read_as<H: Hooks>(&self, h: &mut H, addr: u16, access: Access) -> u8 {
        let f = self.rpage[addr as usize >> 8].get();
        if access == Access::Data {
            self.hot.last_load.set(Some(addr));
        }
        if f == 0 {
            return self.ram(addr);
        }
        self.read_slow(h, addr, access, f)
    }

    #[inline(never)]
    fn read_slow<H: Hooks>(&self, h: &mut H, addr: u16, access: Access, f: u8) -> u8 {
        let mut v = if f & R_RASTER != 0 {
            self.beam(addr)
        } else {
            None
        };
        if f & R_SUB != 0 && self.rsub.get(addr) {
            if let Some(x) = h.read_hit(self, addr, access) {
                v = Some(x);
            }
        }
        let v = v.unwrap_or_else(|| self.mapped(h, addr));
        if self.observed(access) && f & R_OBS != 0 && self.robs.get(addr) {
            h.observe_load(self, addr);
        }
        v
    }

    #[inline(always)]
    fn write_as<H: Hooks>(&self, h: &mut H, addr: u16, v: u8, access: Access) {
        let f = self.wpage[addr as usize >> 8].get();
        if f == 0 {
            return self.set_ram(addr, v);
        }
        self.write_slow(h, addr, v, access, f)
    }

    #[inline(never)]
    fn write_slow<H: Hooks>(&self, h: &mut H, addr: u16, v: u8, access: Access, f: u8) {
        let stored = if f & W_SUB != 0 && self.wsub.get(addr) {
            h.write_hit(self, addr, v, access)
        } else {
            v
        };
        if f & W_IO != 0 {
            h.io_write(self, addr, stored);
        } else {
            self.set_ram(addr, stored);
        }
        if self.observed(access) && f & W_OBS != 0 && self.wobs.get(addr) {
            h.observe_store(self, addr, v);
        }
    }

    /// A 128-bit digest of the RAM bytes in the half-open `spans` (clamped to the address space), in order:
    /// equal for equal bytes, and for different bytes equal only by collision.
    pub fn digest(&self, spans: impl IntoIterator<Item = (u32, u32)>) -> u128 {
        // SAFETY: `Cell<u8>` has `u8`'s layout and nothing writes RAM during this borrow.
        let ram = unsafe { std::slice::from_raw_parts(self.ram.ptr as *const u8, 0x10000) };
        let (mut h, mut n) = (Digest::new(), 0u64);
        for (lo, hi) in spans {
            let (lo, hi) = (lo.min(0x10000) as usize, hi.min(0x10000) as usize);
            if lo >= hi {
                continue;
            }
            h.mix(lo as u64, hi as u64);
            n += (hi - lo) as u64;
            h.bytes(&ram[lo..hi]);
        }
        h.finish(n)
    }

    /// Whether an address is watched or observed, or stack accesses are observed.
    pub fn watched(&self) -> bool {
        self.stack_obs.get()
            || self.rpage.iter().any(|f| f.get() & (R_SUB | R_OBS) != 0)
            || self.wpage.iter().any(|f| f.get() & (W_SUB | W_OBS) != 0)
    }

    /// The watches and observers a [`load_watches`](Self::load_watches) restores: the
    /// read-watched, write-watched, load-observed and store-observed addresses as bitmaps,
    /// then whether stack accesses are observed.
    pub fn save_watches(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(WATCHES);
        for b in [&self.rsub, &self.wsub, &self.robs, &self.wobs] {
            b.save(&mut out);
        }
        out.push(self.stack_obs.get() as u8);
        out
    }

    /// Replace the watches and observers with a [`save_watches`](Self::save_watches).
    pub fn load_watches(&self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() != WATCHES {
            return Err("watches of another layout");
        }
        let (maps, stack) = state.split_at(WATCHES - 1);
        for (b, words) in [&self.rsub, &self.wsub, &self.robs, &self.wobs]
            .into_iter()
            .zip(maps.as_chunks::<BITMAP>().0)
        {
            b.load(words);
        }
        self.stack_obs.set(stack[0] != 0);
        (0..256).for_each(|p| self.refresh(p));
        Ok(())
    }

    /// The state a [`load_state`](Self::load_state) restores: RAM, the overlaid pages and
    /// their images, the I/O blocks, the raster model, the raster's cycle count and the last
    /// data load; watches and observers are the embedder's and not included.
    pub fn save_state(&self) -> Vec<u8> {
        self.save_state_with(true)
    }

    /// A [`save_state`](Self::save_state), without the RAM unless `ram`: for an embedder
    /// driving this memory's RAM in place ([`with_shared_ram`](Self::with_shared_ram)).
    pub fn save_state_with(&self, ram: bool) -> Vec<u8> {
        let mut out = vec![if ram { STATE_VERSION } else { LAYOUT_VERSION }];
        if ram {
            out.extend(self.ram.iter().map(Cell::get));
        }
        let overlay = self.overlay.get();
        out.extend(overlay.to_le_bytes());
        out.extend(self.io.get().to_le_bytes());
        for p in 0..16usize {
            if overlay >> p & 1 != 0 {
                out.extend(
                    self.shadow.get().unwrap()[p << 12..(p + 1) << 12]
                        .iter()
                        .map(Cell::get),
                );
            }
        }
        match self.raster.get() {
            Some(r) => {
                out.push(1);
                out.extend(r.counter.to_le_bytes());
                out.extend(r.control.to_le_bytes());
                out.push(r.high_bit);
                out.extend(r.cycles_per_line.to_le_bytes());
                out.extend(r.lines.to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend(self.now().to_le_bytes());
        match self.last_load() {
            Some(a) => {
                out.push(1);
                out.extend(a.to_le_bytes());
            }
            None => out.push(0),
        }
        out
    }

    /// Restore a [`save_state_with`](Self::save_state_with), RAM in place when it has RAM;
    /// watches and observers are kept. Errs on a state of another layout.
    pub fn load_state(&self, state: &[u8]) -> Result<(), &'static str> {
        let mut r = Reader(state);
        match r.take(1)?[0] {
            STATE_VERSION => {
                for (c, &b) in self.ram.iter().zip(r.take(0x10000)?) {
                    c.set(b);
                }
            }
            LAYOUT_VERSION => {}
            _ => return Err("a memory state of another version"),
        }
        let overlay = r.u16()?;
        let io = r.u16()?;
        for p in 0..16u8 {
            if overlay >> p & 1 != 0 {
                self.set_page(p, Some(r.take(0x1000)?));
            } else if self.page_mapped(p) {
                self.set_page(p, None);
            }
        }
        self.set_io(io);
        let raster = match r.take(1)?[0] {
            0 => None,
            _ => Some(Raster {
                counter: r.u16()?,
                control: r.u16()?,
                high_bit: r.take(1)?[0],
                cycles_per_line: r.u32()?,
                lines: r.u32()?,
            }),
        };
        if raster.is_some_and(|m| m.cycles_per_line == 0 || m.lines == 0 || m.high_bit > 7) {
            return Err("a raster model with a zero period or a high bit past 7");
        }
        self.set_raster(raster);
        self.set_now(r.u64()?);
        self.hot.last_load.set(match r.take(1)?[0] {
            0 => None,
            _ => Some(r.u16()?),
        });
        if !r.0.is_empty() {
            return Err("a memory state with bytes past its end");
        }
        Ok(())
    }

    /// Whether no page is mapped (an image or I/O) and no address watched or observed, so
    /// every access is of RAM ([`RamBus`]).
    pub fn plain(&self) -> bool {
        self.rpage.iter().chain(&self.wpage).all(|f| f.get() == 0)
    }

    /// A host read: page-mapped, raster and read watches apply; observers do not.
    pub fn peek<H: Hooks>(&self, h: &mut H, addr: u16) -> u8 {
        self.read_as(h, addr, Access::Host)
    }

    /// A host write: write watches apply; observers do not.
    pub fn poke<H: Hooks>(&self, h: &mut H, addr: u16, v: u8) {
        self.write_as(h, addr, v, Access::Host)
    }

    /// A [`Bus`] over this memory dispatching watch hits to `hooks`.
    pub fn bus<'a, H: Hooks>(&'a self, hooks: &'a mut H) -> FlatBus<'a, H> {
        FlatBus { mem: self, hooks }
    }
}

/// [`FlatMemory`] as the CPU's [`Bus`].
pub struct FlatBus<'a, H: Hooks> {
    pub mem: &'a FlatMemory,
    pub hooks: &'a mut H,
}

impl<H: Hooks> Bus for FlatBus<'_, H> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.mem.read_as(self.hooks, addr, Access::Other)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.mem.write_as(self.hooks, addr, v, Access::Other)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.mem.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.mem.read_as(self.hooks, addr, Access::Data)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.mem.write_as(self.hooks, addr, v, Access::Data)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.mem.read_as(self.hooks, addr, Access::Stack)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.mem.write_as(self.hooks, addr, v, Access::Stack)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.mem.hot.now.set(cpu.cycles)
    }

    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.mem.ram(addr)
    }

    #[inline(always)]
    fn fetched(&mut self, addr: u16) -> u8 {
        self.mem.fetch(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.mem.set_ram(addr, v)
    }
}

/// A [`FlatMemory`] with nothing mapped or watched ([`FlatMemory::plain`]) as a [`Bus`] on its
/// RAM alone: every access as [`FlatBus`] makes it, without the page checks.
pub struct RamBus<'a> {
    mem: &'a FlatMemory,
}

impl<'a> RamBus<'a> {
    /// The bus of `mem`, None unless it is [`FlatMemory::plain`].
    pub fn of(mem: &'a FlatMemory) -> Option<Self> {
        mem.plain().then_some(RamBus { mem })
    }
}

impl Bus for RamBus<'_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.mem.ram(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.mem.set_ram(addr, v)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.mem.hot.last_load.set(Some(addr));
        self.mem.ram(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::{FlatMemory, Recip, WATCHES};

    #[test]
    fn plain_state_round_trip_keeps_optional_storage_empty() {
        let m = FlatMemory::new();
        m.watch_read(1, false);
        m.load_watches(&m.save_watches()).unwrap();
        m.load_state(&m.save_state()).unwrap();
        assert!(m.shadow.get().is_none());
        for bits in [&m.rsub, &m.wsub, &m.robs, &m.wobs] {
            assert!(bits.0.get().is_none());
        }
        m.watch_write(0xffff, true);
        assert!(m.wsub.0.get().is_some() && m.rsub.0.get().is_none());
        m.set_page(15, Some(&[42; 4096]));
        assert_eq!(m.fetched(0xffff), 42);
        m.set_page(15, None);
        assert_eq!(m.fetched(0xffff), m.ram(0xffff));
    }

    #[test]
    fn watches_round_trip_and_rearm_their_pages() {
        let m = FlatMemory::new();
        assert!(!m.watched() && m.save_watches() == vec![0; WATCHES]);
        m.watch_read(0xD41B, true);
        m.watch_write(0x0010, true);
        m.observe_loads([(0x80, 0x88)]);
        m.observe_stores([(0x2000, 0x2100)]);
        m.observe_stack(true);
        let w = m.save_watches();
        let other = FlatMemory::new();
        other.load_watches(&w).unwrap();
        assert!(other.watched() && !other.plain() && other.save_watches() == w);
        other.load_watches(&vec![0; WATCHES]).unwrap();
        assert!(!other.watched() && other.plain());
        assert!(other.load_watches(&w[1..]).is_err());
    }

    #[test]
    fn a_state_without_ram_restores_the_layout_and_leaves_the_ram() {
        let m = FlatMemory::new();
        m.set_ram(0x1234, 0x56);
        m.set_page(0xE, Some(&[0xEA; 0x1000]));
        m.set_io(1 << 0xD);
        let layout = m.save_state_with(false);
        assert_eq!(layout.len() + 0x10000, m.save_state().len());
        let other = FlatMemory::new();
        other.set_ram(0x1234, 0x99);
        other.load_state(&layout).unwrap();
        assert_eq!(other.ram(0x1234), 0x99);
        other.set_ram(0x1234, 0x56);
        assert_eq!(other.save_state(), m.save_state());
        let mut bad = layout.clone();
        bad[0] = 0;
        assert!(other.load_state(&bad).is_err());
    }

    #[test]
    fn recip_matches_division() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for d in [
            1u64,
            2,
            3,
            63,
            65,
            63 * 312,
            65 * 263,
            u32::MAX as u64,
            u64::MAX,
        ] {
            let r = Recip::new(d);
            for n in [0, 1, d - 1, d, d.wrapping_add(1), u64::MAX - 1, u64::MAX] {
                assert_eq!(r.divrem(n), (n / d, n % d), "{n} / {d}");
            }
            for _ in 0..10_000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                for n in [x, x >> 20, x >> 40] {
                    assert_eq!(r.divrem(n), (n / d, n % d), "{n} / {d}");
                }
            }
        }
    }
}
