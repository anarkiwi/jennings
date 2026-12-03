/* The device ABI of jennings' proofs (docs/devices.md). A PyCapsule named
 * "jennings.device.v1" holds a jn_device *. */
#ifndef JENNINGS_DEVICE_H
#define JENNINGS_DEVICE_H

#include <stdint.h>

#define JN_DEVICE_ABI 1
#define JN_DUMMY 1u
#define JN_STEALS 1u
#define JN_ALL_BANKS 0xFFu

typedef struct jn_part {
  const uint32_t *ranges;   /* nranges [lo, hi) pairs answered */
  uint32_t nranges;
  const uint32_t *inputs;   /* ninputs [lo, hi) pairs within ranges: external inputs */
  uint32_t ninputs;
  const uint32_t *controls; /* ncontrols [lo, hi) pairs: writes that may change stalls */
  uint32_t ncontrols;
  uint32_t canon_len;
  uint32_t deps;            /* bitmask over the device's parts */
  uint32_t flags;           /* JN_STEALS */
  uint32_t banks;           /* bit b: answered when (mem[1] | ~mem[0]) & 7 == b */
} jn_part;

typedef struct jn_device_ops {
  void *(*clone)(const void *ctx);
  void (*drop)(void *ctx);
  uint8_t (*read)(void *ctx, uint16_t addr, uint64_t t, uint32_t flags);
  void (*write)(void *ctx, uint16_t addr, uint8_t v, uint64_t t, uint32_t flags);
  uint64_t (*ready)(void *ctx, uint64_t t);
  uint64_t (*busy)(void *ctx, uint64_t t);
  uint64_t (*steal_bound)(const void *ctx, uint64_t n);
  void (*enter)(void *ctx, uint64_t t);
  void (*canon)(void *ctx, uint32_t part, uint64_t t, uint8_t *out);
  void (*save)(void *ctx, uint8_t *out);
  void (*load)(void *ctx, const uint8_t *in);
  void (*leave)(void *ctx, uint64_t t);
} jn_device_ops;

typedef struct jn_device {
  uint32_t abi;
  uint32_t size;
  const jn_device_ops *ops;
  void *ctx;
  const jn_part *parts;
  uint32_t nparts;
  uint32_t save_len;
} jn_device;

#endif
