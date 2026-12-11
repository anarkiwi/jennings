FROM ghcr.io/anarkiwi/docker-mos-llvm-sdk:23.4.0 AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*

FROM toolchain AS build
WORKDIR /work
COPY Makefile link.ld sequencer.s freq.c ./
RUN make

FROM scratch AS artifacts
COPY --from=build /work/sequencer.bin /work/sequencer.bin.elf /
