"""Native drives on threads, stopped together (:class:`~jennings.devices.mpu6502.Cancel`)."""

from concurrent.futures import ThreadPoolExecutor

from jennings.devices.mpu6502 import Cancel


def _beside(first, second):
    """``(first(), None)`` where that is not None, else ``(None, second())``: ``second`` runs
    on a thread of its own meanwhile, its native drives stopped once ``first`` gives a result
    (:class:`~jennings.devices.mpu6502.Cancel`)."""
    scope = Cancel()

    def scoped():
        scope.enter()
        try:
            return second()
        finally:
            scope.leave()

    with ThreadPoolExecutor(1) as pool:
        later = pool.submit(scoped)
        try:
            found = first()
        except BaseException:
            scope.cancel()
            raise
        if found is not None:
            scope.cancel()
            return found, None
        return None, later.result()
