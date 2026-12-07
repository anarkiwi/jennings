"""SID tunes' songs played under coverage: ``init`` with the song in A, then ``play`` per frame."""

from jennings.coverage import CoverageMap, CoverageMPU, call


def play_songs(mem, syms, songs=(0, 1), frames=300, mpu_class=CoverageMPU):
    """Each of ``songs`` run on a fresh ``mpu_class`` over ``mem``: ``syms["init"]`` with the
    song in A, then ``frames`` calls of ``syms["play"]``. ``(mpus, union of their coverage)``."""
    mpus, cov = [], CoverageMap()
    for song in songs:
        mpu = mpu_class(memory=mem.tolist())
        call(mpu, syms["init"], a=song)
        for _ in range(frames):
            call(mpu, syms["play"])
        mpus.append(mpu)
        cov |= mpu.cov
    return mpus, cov
