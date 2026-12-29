// Timed-loop jitter test. Same test on macOS and Linux, so the Mac and a future node can be compared.
//   macOS:  clang -O2 -o /tmp/jitter jitter.c
//   Linux:  gcc -O2 -o /tmp/jitter jitter.c        (rt modes need: sudo, or rtprio in limits.conf)
//   ./jitter HZ SECONDS MODE > lateness.i64        MODE: sleep | spin | rtsleep | rtspin
// Writes one int64 per loop: wake time minus ideal time, in ns. Slots that were skipped whole are
// not written; the gap shows up as lateness >= one period, and the skip count goes to stderr.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
static mach_timebase_info_data_t tb;
static uint64_t now_ns(void) { return mach_absolute_time() * tb.numer / tb.denom; }
static void sleep_until(uint64_t ns) { mach_wait_until(ns * tb.denom / tb.numer); }
static int go_rt(uint64_t period_ns) {
  uint64_t f = period_ns > 1000000 ? 1000000 : period_ns;   // cap so 125 Hz does not ask for a big slice
  thread_time_constraint_policy_data_t p = {
      .period = (uint32_t)(period_ns * tb.denom / tb.numer),
      .computation = (uint32_t)(f / 4 * tb.denom / tb.numer),
      .constraint = (uint32_t)(f / 2 * tb.denom / tb.numer),
      .preemptible = 1};
  return thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                           (thread_policy_t)&p, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}
static void init(void) { mach_timebase_info(&tb); }
#else
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
static uint64_t now_ns(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}
static void sleep_until(uint64_t ns) {
  struct timespec t = {ns / 1000000000ull, ns % 1000000000ull};
  clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, NULL);
}
static int go_rt(uint64_t period_ns) {
  (void)period_ns;
  struct sched_param p = {.sched_priority = 80};
  mlockall(MCL_CURRENT | MCL_FUTURE);
  return sched_setscheduler(0, SCHED_FIFO, &p);
}
static void init(void) {}
#endif

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s HZ SECONDS sleep|spin|rtsleep|rtspin\n", argv[0]); return 2; }
  init();
  uint64_t period = (uint64_t)(1e9 / atof(argv[1])), n = (uint64_t)(atof(argv[1]) * atof(argv[2])), skipped = 0, k = 0;
  int rt = !strncmp(argv[3], "rt", 2), spin = strstr(argv[3], "spin") != NULL;
  int64_t *late = calloc(n, 8);
  memset(late, 1, n * 8);                                   // touch every page before timing
  if (rt && go_rt(period)) { fprintf(stderr, "could not get real-time priority\n"); return 3; }
  uint64_t next = now_ns() + period, spin_ns = period < 1000000 ? period / 2 : 500000;
  for (uint64_t i = 0; i < n; i++) {
    if (spin) { sleep_until(next - spin_ns); while (now_ns() < next) {} } else sleep_until(next);
    uint64_t t = now_ns();
    late[k++] = (int64_t)(t - next);
    next += period;
    while (next <= t) { next += period; skipped++; i++; }   // whole slots lost, do not burst to catch up
  }
  fwrite(late, 8, k, stdout);
  fprintf(stderr, "%llu\n", (unsigned long long)skipped);
  return 0;
}
