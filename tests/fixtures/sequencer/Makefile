CC = mos-common-clang
CFLAGS = -g -Os
LDFLAGS = -nostartfiles -nostdlib -T link.ld -Wl,-e,init

all: sequencer.bin

sequencer.bin: sequencer.s freq.c link.ld
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ sequencer.s freq.c

.PHONY: all
