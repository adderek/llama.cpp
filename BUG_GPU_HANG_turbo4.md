# Bug handoff: GPU/HSA lost-wakeup hang (turbo4 KV path, RDNA3)

**Status:** root-caused to the GPU/ROCm layer, not yet fixed.
**Symptom:** llama-server wedges mid-generation — produces zero tokens, never
releases the slot. Recoverable only by killing the client connection (or the
server). Reproduced once under normal load.

---

## 1. What was observed

A `llama-server` instance (the IQ4 instruct model on port 8081) stopped
generating mid-request and hung for >5 minutes. Server log ended at:

```
17:28:19.074 I slot create_check: id  2 | task 2008 | 1/3 | created context checkpoint 4 of 4 (pos_min = 29362, pos_max = 29362, n_tokens = 29363, size = 149.626 MiB)
```

…then total silence. No `print_timing`, no `release`, no further tokens. The
previous task (1946, 17 tokens) completed normally just before. Task 2008 was a
~29k-token prompt decode.

### Exact launch command (the wedged server)

```
llama-server -m /home/adderek/LLM/instruct/bartowski/Qwen_Qwen3.6-27B-IQ4_NL.gguf \
  --port 8081 \
  --cache-type-k turbo4 --cache-type-v turbo4 \
  -c 200000 -fa on -ngl 99 -np 3 -b 4096 -ub 4096 -t 12 \
  --offline --models-max 1 --cont-batching --tools all --jinja \
  --cache-ram 8192 --temperature 0.10 --kv-offload \
  --ctx-checkpoints 4 --reasoning-budget 256 \
  --spec-type ngram-cache --spec-draft-n-max 16
```

The fork-custom flags (NOT upstream) are the suspects:
`--cache-type-k/v turbo4`, `--spec-type ngram-cache`, `--ctx-checkpoints`,
`--reasoning-budget`.

---

## 2. Evidence — this is a GPU/HSA lost-wakeup, NOT a C++ logic deadlock

Captured live from the hung process (PID was 371633) via `gdb -p ... -batch
-ex "thread apply all bt"` and `/proc`:

**Thread backtraces:**

- **Thread 1 (main, LWP 371633):**
  `server_queue::start_loop` → `pthread_cond_clockwait`
  → idle, timed-polling the task queue. NOT inside `llama_decode`/`update_slots`.

- **Thread 36 (compute, LWP 371642):**
  `ioctl` → `libhsa-runtime64.so.1` (ROCm)
  → blocked waiting on a GPU event/signal.

- **Thread 35 (LWP 371643):**
  `kfd_wait_on_events` (AMD KFD driver event wait), same ROCm path.

- Remaining ~32 threads: `__futex_wait` — idle threadpool, parked.

**GPU state at hang time (`rocm-smi`):**

```
GPU%  = 0%       <- GPU is IDLE, doing no compute
SCLK  = 24 MHz   <- clocked down (idle)
MCLK  = 96 MHz
VRAM% = 97%      <- model still resident
Temp  = 46 C, Power = 26 W   <- idle power
```

**CPU sampling (`/proc/<tid>/stat` utime delta over 1s):**
- During the active phase the process burned ~170% CPU for ~30 min wall
  (HSA busy-polling before falling into the blocking wait).
- Once quiesced: both spinning threads → **0 ticks/s** (fully blocked).

**Kernel logs:** `dmesg` showed no `amdgpu` ring timeout / VM fault / GPU reset
(checked without sudo — re-check WITH sudo, see §5).

### Interpretation

The compute thread submitted GPU work, then armed an HSA wait on a completion
signal. The GPU went **idle** (0%, downclocked) — meaning the work either
finished without signaling, or the doorbell/signal was lost — but the host
remains blocked in `hsaKmtWaitOnEvent` forever. Classic **lost-wakeup / signal
race** at the HSA/HIP synchronization boundary.

It is **not**:
- a mutex deadlock (those show `futex_wait`, S-state; no `llama`/`update_slots`
  frames in the running stacks).
- a GPU crash/hang (rocm-smi responsive, no reset, no dmesg fault, VRAM intact).
- the spec-decode checkpoint-restore livelock (no `common_speculative` /
  `update_slots` frames in the live stack — ruled out).

Recoverable: when the client TCP connection was closed, the server released the
slot — consistent with a transient signal race rather than a permanent wedge.

---

## 3. Prime suspect

`ggml/src/ggml-turbo-quant-hip.hip` — the fork's custom RDNA3 KV-cache
dequant/quant HIP kernels, selected by `--cache-type-k/v turbo4`.

Hypothesis: the turbo4 dequant kernel dispatch sets up its HIP stream / HSA
completion signal incorrectly under some condition hit on the large (29k-token)
decode after a context-checkpoint restore — e.g. a kernel that early-returns on
an empty/edge tile without signaling, a missing `hipStreamSynchronize` /
event-record ordering, or a doorbell race. Result: GPU idles, host waits forever.

Secondary (lower priority) candidates if turbo4 is cleared by bisect:
- ngram-cache speculative path (`common/ngram-*.cpp`, `--spec-type ngram-cache`).
- context-checkpoint save/restore interacting with KV offload
  (`--ctx-checkpoints`, `--kv-offload`).

Related fork-custom files to read:
- `ggml/src/ggml-turbo-quant-hip.hip`  (HIP kernels — main suspect)
- `ggml/src/ggml-turbo-quant.c`        (host-side turbo quant)
- `ggml/src/ggml-cuda/turbo-innerq.cuh`
- `ggml/src/ggml-cuda/dequantize.cuh`
- `tools/server/server-context.cpp`    (decode loop ~L3140 checkpoint, L3201 `llama_decode`)

---

## 4. Reproduction + bisect plan

### 4a. Reproduce
Drive the server with a ~17k→29k token context that triggers a context
checkpoint restore, then a follow-up decode (the agent workload did this). A
single large decode after `--ctx-checkpoints` rollover is the trigger window.
Aim for a deterministic repro script that POSTs the same prompt sequence.

### 4b. Bisect the trigger — toggle ONE custom flag at a time, rerun repro:

| Variant | Change | If it stops hanging → culprit |
|---|---|---|
| A | `--cache-type-k/v turbo4` → `q8_0` (or `f16`) | turbo4 HIP kernel **(test first)** |
| B | `--spec-type ngram-cache` → `none` | ngram speculative path |
| C | `--ctx-checkpoints 4` → `0` | checkpoint save/restore |
| D | `--kv-offload` removed | KV offload × turbo4 interaction |

Start with A. It is the most likely and the cleanest signal.

### 4c. Instrument once the trigger is isolated
Run with ROCm tracing to capture the stuck dispatch and the un-signaled event:

```
AMD_LOG_LEVEL=3 HSA_ENABLE_INTERRUPT=0 \
  llama-server ... 2> hsa-trace.log
```

(Also try `HSA_ENABLE_INTERRUPT=1` — flips between interrupt and polled
completion; a behavior change here strongly implies a signal/doorbell race.)

For a kernel-level stack at hang time, attach `rocgdb` (ROCm gdb) instead of
plain gdb — it can show device-side state:

```
rocgdb -p <pid> -batch -ex "info threads" -ex "thread apply all bt"
```

---

## 5. Privileged steps you'll need

These require elevation (the diagnostics, NOT the build/edit):

- `sudo dmesg | grep -iE 'amdgpu|ring.*timeout|VM_L2|gpu reset|kfd'` — confirm
  whether the kernel logged a GPU fault (definitive).
- Attaching a debugger to the *already-running* server (not a child of the
  debugger) is gated by `kernel.yama.ptrace_scope` (currently `1`). Either run
  the debugger via `sudo`, or temporarily `sudo sysctl kernel.yama.ptrace_scope=0`
  (revert after).
- If a future repro truly wedges the GPU ring (dmesg fault), recovery may need a
  GPU reset / module reload (`sudo modprobe -r amdgpu` … or reboot).

**Do NOT run the coding/build work as root** — see §7.

---

## 6. Definition of done

- Deterministic repro script.
- Bisect identifies which custom flag (expected: `turbo4`).
- Root cause in the HIP dispatch/sync path identified (the specific
  kernel/stream/event-signal bug).
- Fix: correct the kernel dispatch / add the missing synchronization / fix the
  signal race.
- Verify: repro no longer hangs across N runs; tokens/s unchanged; correctness
  unchanged (logits/output match a `q8_0` KV baseline within tolerance).

## 7. Note for the fixing agent

The owncoder agent that hit this already has a client-side mitigation (stream
stall watchdog + timeout + retry) so it no longer hangs forever — but that only
masks the symptom. This bug is the real defect: a wedged GPU dispatch in the
turbo4 path. Fix it at the kernel/sync level.

Build is plain CMake/HIP for RDNA3 — no root needed to compile or edit. Only the
live-GPU diagnostics in §5 need elevation, and those should be run as discrete
`sudo` commands, not by running the whole agent as root.
