"""Hand large numpy arrays to worker processes through shared memory.

Passing arrays as ProcessPoolExecutor initargs pickles them through a pipe into
every worker (about 300 MB each here). On Windows, with several bands starting
workers at once, that write can fail ("OSError: [Errno 22] Invalid argument",
"pickle data was truncated"). Instead the parent copies each array into a named
shared-memory block once; workers attach to the block by name, so only a few
bytes (name, shape, dtype) are pickled and all workers read the same memory.

    with SharedArrays(data=data, mask=mask) as shared:
        pool = ProcessPoolExecutor(initializer=init, initargs=(shared.specs, ...))
        ...
    # in the worker:  arrays = attach(specs); arrays["data"]

Workers must treat the arrays as read-only (copy before modifying).
"""

from __future__ import annotations

from multiprocessing import shared_memory

import numpy as np

_attached: list[shared_memory.SharedMemory] = []  # keep blocks open in the worker


class SharedArrays:
    def __init__(self, **arrays: np.ndarray):
        self._blocks: list[shared_memory.SharedMemory] = []
        self.specs: dict[str, tuple[str, tuple[int, ...], str]] = {}
        try:
            for name, arr in arrays.items():
                arr = np.ascontiguousarray(arr)
                shm = shared_memory.SharedMemory(create=True, size=max(arr.nbytes, 1))
                self._blocks.append(shm)
                np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)[...] = arr
                self.specs[name] = (shm.name, arr.shape, arr.dtype.str)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "SharedArrays":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for shm in self._blocks:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        self._blocks = []


def _open(name: str) -> shared_memory.SharedMemory:
    try:  # Python 3.13+: do not let this worker's resource tracker unlink the block
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def attach(specs: dict[str, tuple[str, tuple[int, ...], str]]) -> dict[str, np.ndarray]:
    """Arrays backed by the parent's shared-memory blocks (no copy)."""
    out = {}
    for key, (shm_name, shape, dtype) in specs.items():
        shm = _open(shm_name)
        _attached.append(shm)
        out[key] = np.ndarray(tuple(shape), dtype=np.dtype(dtype), buffer=shm.buf)
    return out
