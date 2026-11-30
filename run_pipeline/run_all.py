"""Run the pipeline for several colour bands in parallel.

Each band runs its steps in order (detect -> photometry -> calibrate -> classifier -> number_counts)
as separate Python processes; different bands run at the same time. A band stops at
its first failed step; the other bands carry on.

Examples (from repo root):
    python run_pipeline/run_all.py
    python run_pipeline/run_all.py u g
    python run_pipeline/run_all.py u --steps detect
    python run_pipeline/run_all.py i --from calibrate
    python run_pipeline/run_all.py --parallel 1
    python run_pipeline/run_all.py --list

Output of each band goes to result/logs/<band>.log; the console shows one line per step.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUN_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paths import DATA_DIR

STEPS = ["detect", "photometry", "calibrate", "classifier", "number_counts"]
LOG_DIR = REPO_ROOT / "result" / "logs"


def find_mosaics(data_dir: Path) -> dict[str, Path]:
    """Map band name -> mosaic path for every mosaic_<band>.fits in data_dir."""
    return {p.stem.removeprefix("mosaic_"): p for p in sorted(data_dir.glob("mosaic_*.fits"))}


def resolve_bands(requested: list[str], data_dir: Path) -> dict[str, Path]:
    found = find_mosaics(data_dir)
    if not requested:
        if not found:
            raise SystemExit(f"no mosaic_*.fits files in {data_dir}")
        return found
    chosen = {}
    for item in requested:
        as_path = Path(item)
        if as_path.suffix == ".fits" and as_path.is_file():
            chosen[as_path.stem.removeprefix("mosaic_")] = as_path
        elif item in found:
            chosen[item] = found[item]
        else:
            raise SystemExit(f"band '{item}' not found; available: {', '.join(found) or 'none'}")
    return chosen


# Rough memory per process, measured on the 2570 x 4611 mosaics: a band's main
# process holds the image, mask, background and segmentation maps; each injection
# worker holds its own copies of one image and its detection arrays.
GB_PER_BAND = 2.0
GB_PER_WORKER = 1.5


def available_memory_gb() -> float | None:
    """Free physical memory in GB, or None if it cannot be read."""
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPhys / 2**30
        return None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def plan_processes(n_bands: int, parallel: int | None, inject_workers: int | None) -> tuple[int, int, str]:
    """Bands at once and injection workers per band that fit the CPU and free memory."""
    cores = os.cpu_count() or 2
    mem = available_memory_gb()
    n_parallel = max(1, min(parallel or n_bands, n_bands))
    if parallel is None and mem is not None:
        # every band needs its main process plus at least one worker
        n_parallel = max(1, min(n_parallel, int(mem // (GB_PER_BAND + GB_PER_WORKER))))
    if inject_workers:
        workers = inject_workers
    else:
        workers = max(1, (cores - 1) // n_parallel)
        if mem is not None:
            fit = int((mem - n_parallel * GB_PER_BAND) // (n_parallel * GB_PER_WORKER))
            workers = max(1, min(workers, fit))
    mem_note = f"{mem:.1f} GB RAM free" if mem is not None else "free RAM unknown"
    return n_parallel, workers, f"{cores} cores, {mem_note}"


def run_band(band: str, mosaic: Path, steps: list[str], inject_workers: int, t0: float) -> tuple[str, bool, str]:
    """Run the steps for one band in order; returns (band, all_ok, summary)."""
    log_path = LOG_DIR / f"{band}.log"
    env = dict(os.environ, INJECT_WORKERS=str(inject_workers), PYTHONUNBUFFERED="1")
    with open(log_path, "w", encoding="utf-8") as log:
        for step in steps:
            log.write(f"=== {step} {mosaic} ===\n")
            log.flush()
            start = time.time()
            result = subprocess.run(
                [sys.executable, str(RUN_DIR / f"{step}.py"), str(mosaic)],
                cwd=REPO_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            took = time.time() - start
            ok = result.returncode == 0
            status = "ok" if ok else f"FAILED (exit {result.returncode})"
            print(f"[{time.time() - t0:6.0f}s] {band:>3} {step:<14} {status} in {took:.0f}s", flush=True)
            if not ok:
                return band, False, f"stopped at {step}; see {log_path}"
    return band, True, f"all steps ok; log {log_path}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pipeline for several bands in parallel.")
    parser.add_argument("bands", nargs="*", help="band names (e.g. u g i) or mosaic paths; default: all found")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"default {DATA_DIR}")
    parser.add_argument("--steps", nargs="+", choices=STEPS, help="run only these steps (kept in pipeline order)")
    parser.add_argument("--from", dest="from_step", choices=STEPS, help="start at this step and run the rest")
    parser.add_argument("--parallel", type=int, default=None, help="bands at once (default: all chosen bands that fit in free memory)")
    parser.add_argument(
        "--inject-workers",
        type=int,
        default=None,
        help="injection worker processes per band (default: fit to CPU cores and free memory)",
    )
    parser.add_argument("--list", action="store_true", help="list the bands found and exit")
    args = parser.parse_args()

    if args.list:
        for band, path in find_mosaics(args.data_dir).items():
            print(f"{band:>3}  {path}")
        return

    bands = resolve_bands(args.bands, args.data_dir)
    if args.steps:
        steps = [s for s in STEPS if s in args.steps]
    elif args.from_step:
        steps = STEPS[STEPS.index(args.from_step) :]
    else:
        steps = list(STEPS)

    n_parallel, inject_workers, machine = plan_processes(len(bands), args.parallel, args.inject_workers)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"bands {', '.join(bands)} | steps {' -> '.join(steps)} | "
        f"{n_parallel} band(s) at once, {inject_workers} injection worker(s) each ({machine}) | logs in {LOG_DIR}",
        flush=True,
    )

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = [pool.submit(run_band, b, p, steps, inject_workers, t0) for b, p in bands.items()]
        for f in as_completed(futures):
            results.append(f.result())

    print(f"\nfinished in {time.time() - t0:.0f}s")
    for band, ok, summary in sorted(results):
        print(f"  {band:>3}: {'OK    ' if ok else 'FAILED'} {summary}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()