"""The same timed loop as jitter.c, in Python. usage: jitter.py HZ SECONDS sleep|spin|rtsleep|rtspin OUT.npy
The rt modes ask the OS for real-time scheduling for this one thread: no root needed on macOS."""
import ctypes, sys, time, numpy as np

def go_realtime(period_ns):
    """macOS time-constraint policy, or SCHED_FIFO on Linux. Call it from the thread that runs the loop."""
    if sys.platform != "darwin":
        import os
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80)); return
    lib = ctypes.CDLL(None)
    tb = (ctypes.c_uint32 * 2)(); lib.mach_timebase_info(tb)
    ticks = lambda ns: int(ns * tb[1] / tb[0])
    f = min(period_ns, 1_000_000)
    policy = (ctypes.c_uint32 * 4)(ticks(period_ns), ticks(f // 4), ticks(f // 2), 1)
    lib.pthread_self.restype = ctypes.c_void_p
    lib.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
    r = lib.thread_policy_set(lib.pthread_mach_thread_np(lib.pthread_self()), 2, policy, 4)   # 2 = THREAD_TIME_CONSTRAINT_POLICY
    if r: raise OSError(f"thread_policy_set returned {r}")

def run(hz, secs, mode):
    period = int(1e9 / hz); n = int(hz * secs); late = np.ones(n, np.int64)
    if mode.startswith("rt"): go_realtime(period)
    spin = mode.endswith("spin")
    now, sleep = time.perf_counter_ns, time.sleep
    spin_ns = 1_500_000 if period > 3_000_000 else period // 2
    k = i = skipped = 0; nxt = now() + period
    while i < n:
        dt = nxt - now() - (spin_ns if spin else 0)
        if dt > 0: sleep(dt / 1e9)
        if spin:
            while now() < nxt: pass
        t = now(); late[k] = t - nxt; k += 1; i += 1; nxt += period
        while nxt <= t: nxt += period; skipped += 1; i += 1
    return late[:k], skipped

if __name__ == "__main__":
    hz, secs, mode, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
    late, skipped = run(hz, secs, mode)
    np.save(out, late); print(skipped, file=sys.stderr)
