"""Background resource sampler — peak/avg RAM, CPU% and (on cuda/mps) VRAM.

Shared by cli/transcribe.py and api/app.py so both report identical metrics.
Sampling covers the current process plus all child processes (the ASR/diarization
subprocess workers), so e.g. faster-whisper/whisper worker RAM is included.

CPU% is derived from *cumulative* CPU-time deltas over the sampler's own clock,
not from psutil's per-process percentages. Per-process percentages each measure
against their own last-call timestamp, so a process first seen late in a poll
gets a very short measurement window; with short-lived workers churning, those
mismatched windows made the summed peak overshoot the physical ceiling (measured
1379% on an 8-core box). Cumulative deltas over one shared interval are bounded
by cpu_count * 100% and also retain the CPU time of children that exit between
polls. `cpu_count` is reported alongside so the numbers can be read against
their ceiling.

Note that CPU% is an *occupancy* measure, not a throughput measure. On Apple
Silicon the cores are heterogeneous (e.g. M1: 4 performance + 4 efficiency), so
the same percentage represents different amounts of work depending on which
cores the scheduler picked, and is not comparable to a run on homogeneous cores.

VRAM is only sampled on cuda/mps (see pipeline.device.supports_vram). Note that
diarization running in a *subprocess* (faster-whisper/whisper/stable-whisper use
pyannote_worker.py) is invisible to the main-process VRAM reading — only the
in-process parakeet path reports MPS/CUDA memory. On unified-memory Macs the
VRAM figure also overlaps the RAM figure — the two must not be added.
"""
import threading
import time
from typing import List, Tuple

from pipeline.device import supports_vram


class ResourceSample:
    __slots__ = ("ram_mb", "cpu_pct", "vram_mb")

    def __init__(self, ram_mb: float, cpu_pct: float, vram_mb: float) -> None:
        self.ram_mb = ram_mb
        self.cpu_pct = cpu_pct
        self.vram_mb = vram_mb


class ResourceStats:
    peak_ram_mb:  float = 0.0
    avg_ram_mb:   float = 0.0
    peak_cpu_pct: float = 0.0
    avg_cpu_pct:  float = 0.0
    peak_vram_mb: float = 0.0
    cpu_count:    int   = 0    # logical cores; the ceiling for CPU% is cpu_count * 100
    window_s:     float = 0.0  # wall-clock span the sampler actually covered


def sample_vram_mb(device: str = "cpu") -> float:
    if not supports_vram(device):
        return 0.0
    try:
        import torch
        if device == "mps":
            # current_allocated_memory() is the counterpart of CUDA's
            # memory_allocated(): memory held by live tensors. The older
            # driver_allocated_memory() reports the whole Metal driver pool
            # including cache and overhead — measured 1024 MB for a 32 MB
            # tensor — which is not comparable to the CUDA branch below.
            current = getattr(torch.mps, "current_allocated_memory", None)
            if current is not None:
                return current() / (1024 * 1024)
            return torch.mps.driver_allocated_memory() / (1024 * 1024)
        if device == "cuda":
            return torch.cuda.memory_allocated() / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def start_resource_tracker(interval: float = 0.5, device: str = "cpu") -> "Tuple[threading.Event, List[ResourceStats], threading.Thread]":
    """Poll RAM, CPU% and VRAM every `interval` seconds in a daemon thread.

    Returns (stop_event, stats_list, poll_thread); stats_list[0] is filled once
    the poll thread exits its loop. Usage: call stop.set() then
    poll_thread.join() to let the poller finish and compute peak/avg into
    stats_list[0], then read stats_list[0].

    Do NOT use stop.wait() to wait for completion: wait() on the just-set stop
    event returns immediately, so the caller races the poll thread and reads the
    stats before _poll() computes them — peak/avg stay at their 0.0 default and
    get reported as "N/A". join() the returned thread instead.

    The sampler takes one final reading *after* stop is set, so work done
    between the last poll and stop.set() still lands in the numbers.
    """
    stats_holder: List[ResourceStats] = [ResourceStats()]
    stop = threading.Event()

    def _poll() -> None:
        samples: List[ResourceSample] = []
        try:
            import psutil
        except ImportError:
            return

        proc = psutil.Process()
        # Cumulative CPU seconds per (pid, create_time). create_time is part of
        # the key so a recycled PID starts a fresh counter instead of inheriting
        # the dead process' total. Entries are never dropped: keeping the last
        # known total of an exited child preserves the CPU time it burned in the
        # interval it died in, which a live-children-only scan would lose.
        cpu_totals: "dict[tuple[int, float], float]" = {}
        base_cpu = prev_cpu = 0.0
        base_t = prev_t = time.monotonic()
        first = True

        while True:
            stopping = stop.is_set()
            try:
                rss = 0
                # CPU a process had already burned before this poll first saw it.
                # It is real work done inside the window, so it belongs in the
                # total the average is computed from — but charging it to the
                # single interval that happened to discover the process is what
                # produced peaks like 1001180% on an 8-core box. Held separate
                # and subtracted from the interval rate only.
                catchup = 0.0
                for p in [proc, *proc.children(recursive=True)]:
                    try:
                        key = (p.pid, p.create_time())
                        times = p.cpu_times()
                        used = times.user + times.system
                        if key not in cpu_totals:
                            catchup += used
                        cpu_totals[key] = used
                        rss += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                now = time.monotonic()
                total_cpu = sum(cpu_totals.values())
                delta_t = now - prev_t
                # The first reading only seeds the baseline — there is no
                # interval to divide by yet, so it contributes no CPU sample.
                # max(0, ...) because a process can exit between the poll that
                # discovered it and this one, leaving catchup > the raw delta.
                interval_cpu = max(0.0, total_cpu - prev_cpu - catchup)
                cpu_pct = (interval_cpu / delta_t * 100.0) if (not first and delta_t > 0) else 0.0
                if first:
                    base_cpu, base_t, first = total_cpu, now, False
                else:
                    samples.append(ResourceSample(
                        ram_mb=rss / (1024 * 1024),
                        cpu_pct=cpu_pct,
                        vram_mb=sample_vram_mb(device),
                    ))
                prev_cpu, prev_t = total_cpu, now
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

            if stopping:
                break
            stop.wait(interval)

        s = stats_holder[0]
        s.cpu_count = psutil.cpu_count(logical=True) or 0
        s.window_s = max(0.0, prev_t - base_t)
        if samples:
            s.peak_ram_mb  = max(x.ram_mb  for x in samples)
            s.avg_ram_mb   = sum(x.ram_mb  for x in samples) / len(samples)
            s.peak_cpu_pct = max(x.cpu_pct for x in samples)
            s.peak_vram_mb = max(x.vram_mb for x in samples)
            # Average over the whole window from total CPU time consumed, rather
            # than averaging the per-poll percentages: exact, and unaffected by
            # uneven poll spacing or CPU-time quantisation on short intervals.
            s.avg_cpu_pct  = ((prev_cpu - base_cpu) / s.window_s * 100.0) if s.window_s > 0 else 0.0

    thread = threading.Thread(target=_poll, daemon=True)
    thread.start()
    return stop, stats_holder, thread
