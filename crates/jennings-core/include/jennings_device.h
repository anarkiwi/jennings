/* The device ABI of jennings' proofs (docs/devices.md). A PyCapsule named
 * "jennings.device.v1" holds a jn_device *. */
#ifndef JENNINGS_DEVICE_H
#define JENNINGS_DEVICE_H

#include <stdint.h>

#define JN_DEVICE_ABI 3 /* 1, 2 accepted: their ops end before attach */
#define JN_DUMMY 1u
#define JN_STEALS 1u
#define JN_SCHEDULES 2u /* next_entry and entry_regs depend on the part */
#define JN_ALL_BANKS 0xFFu
#define JN_WRITES_MEMORY 1u /* jn_device.flags: leave writes memory */
#define JN_DRIVES_IRQ 2u    /* jn_device.flags: lines drives IRQ */
#define JN_DRIVES_NMI 4u    /* jn_device.flags: lines drives NMI */
#define JN_DRIVES_SO 8u     /* jn_device.flags: lines drives SO */
#define JN_LINE_IRQ 1u      /* lines: IRQ held low */
#define JN_LINE_NMI 2u      /* lines: NMI held low */
#define JN_LINE_SO 4u       /* lines: an SO falling edge since last asked */

typedef struct jn_part {
  const uint32_t *ranges; /* nranges [lo, hi) pairs answered */
  uint32_t nranges;
  /* ninputs [lo, hi) pairs within ranges: external inputs */
  const uint32_t *inputs;
  uint32_t ninputs;
  /* ncontrols [lo, hi) pairs: writes that may change stalls */
  const uint32_t *controls;
  uint32_t ncontrols;
  uint32_t canon_len;
  uint32_t deps;  /* bitmask over the device's parts */
  uint32_t flags; /* JN_STEALS, JN_SCHEDULES */
  uint32_t banks; /* bit b: answered when (mem[1] | ~mem[0]) & 7 == b */
} jn_part;

/* The proof's memory as the host's code after play's RTS uses it. */
typedef struct jn_mem {
  void *ctx;
  uint8_t (*read)(void *ctx, uint16_t addr);
  void (*write)(void *ctx, uint16_t addr, uint8_t v);
} jn_mem;

/* The wires of a system of CPUs (docs/multicpu.md): t is the device's machine
 * cycle, core the one attach gave; level is 1 while the line is high. */
typedef struct jn_wires {
  uint32_t size;
  void *ctx;
  /* pull line (0 to 31) low, or release it */
  void (*drive)(const struct jn_wires *w, uint32_t core, uint32_t line,
                uint32_t low, uint64_t t);
  uint32_t (*level)(const struct jn_wires *w, uint32_t core, uint32_t line,
                    uint64_t t);
  /* reserved for 8-line ports, NULL */
  void (*drive_port)(const struct jn_wires *w, uint32_t core, uint32_t port,
                     uint8_t out, uint8_t ddr, uint64_t t);
  uint8_t (*port)(const struct jn_wires *w, uint32_t core, uint32_t port,
                  uint64_t t);
  /* this and the fields after it are present when size covers them */
  /* run the core at hz from machine cycle t on: 1, or 0 when hz is not one of
   * its clocks or t is past */
  uint32_t (*clock)(const struct jn_wires *w, uint32_t core, uint64_t hz,
                    uint64_t t);
  /* replace the core's changes of the lines in mask after cycle from with n
   * changes, low[i] held low from cycle t[i]: 1, or 0 when refused */
  uint32_t (*schedule)(const struct jn_wires *w, uint32_t core, uint64_t from,
                       uint32_t n, const uint64_t *t, const uint32_t *low,
                       uint32_t mask);
  /* the first cycle after after whose access samples line at another level:
   * 1 with *t and *high set, or 0 when none is known yet */
  uint32_t (*edge)(const struct jn_wires *w, uint32_t core, uint32_t line,
                   uint64_t after, uint64_t *t, uint32_t *high);
  /* hold out low while input is low and armed is 0, or high and armed is 1,
   * from cycle t on: 1, or 0 when refused */
  uint32_t (*gate)(const struct jn_wires *w, uint32_t core, uint32_t out,
                   uint32_t input, uint32_t armed, uint64_t t);
} jn_wires;

/* or'd into level's line: sample with the core's read jitter */
#define JN_LEVEL_JITTER 0x80000000u

typedef struct jn_device_ops {
  void *(*clone)(const void *ctx);
  void (*drop)(void *ctx);
  uint8_t (*read)(void *ctx, uint16_t addr, uint64_t t, uint32_t flags);
  void (*write)(void *ctx, uint16_t addr, uint8_t v, uint64_t t, uint32_t f);
  uint64_t (*ready)(void *ctx, uint64_t t);
  uint64_t (*busy)(void *ctx, uint64_t t);
  uint64_t (*steal_bound)(const void *ctx, uint64_t n);
  void (*enter)(void *ctx, uint64_t t);
  void (*canon)(void *ctx, uint32_t part, uint64_t t, uint8_t *out);
  void (*save)(void *ctx, uint8_t *out);
  void (*load)(void *ctx, const uint8_t *in);
  void (*leave)(void *ctx, uint64_t t, const jn_mem *mem);
  /* NULL: the machine's periods */
  uint64_t (*next_entry)(void *ctx, uint64_t t);
  /* A X Y P; NULL: carried over */
  void (*entry_regs)(void *ctx, uint64_t t, uint8_t regs[4]);
  /* ABI 2: JN_LINE_* on cycle t; NULL: none */
  uint32_t (*lines)(void *ctx, uint64_t t);
  /* ABI 3: the system's wires and this instance's core; w NULL detaches. NULL:
   * no wires */
  void (*attach)(void *ctx, const jn_wires *w, uint32_t core);
} jn_device_ops;

typedef struct jn_device {
  uint32_t abi;
  uint32_t size;
  const jn_device_ops *ops;
  void *ctx;
  const jn_part *parts;
  uint32_t nparts;
  uint32_t save_len;
  uint32_t flags; /* JN_WRITES_MEMORY, JN_DRIVES_* */
} jn_device;

#endif
