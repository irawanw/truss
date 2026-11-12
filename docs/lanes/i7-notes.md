# I7 notes - the CPU expert tier race: which suspect the code allows

Measured basis (I6, /tmp/lanes/i6): r1 vs r2 same build -> the margin>0.5 mismatch MOVED (row5 step4 vs step45);
6ea23c8 has it too; `cp0` (TRUSS_CPU_TRELLIS=0) is 512/512 EXACT, max logit diff 0; the teacher-fed solo2 floor
with the CPU tier ON shows max logit diff 7.5 at solo margin 15. A 7.5-20 logit jump = a wrong/partial expert
term, not fp order. The layer bisect lands on different layers per row (29 row4, 24 row2, 22 row7) - per (layer,
pass), independently timed: a handshake race, not a fixed kernel.

## Verdict: suspect (a). The doorbell CPU join releases the GPU before the CPU's rows are provably visible.

The producer (host, driver thread) - `src/runtime/moe_serve.cu:172-184`:

    ct->pool->wait();                                             // every worker has written its rows of b.y
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile int *) b.cpu_done = j.seq;                         // b.cpu_done is mapped PINNED host memory

Host-side ordering is fine (x86 TSO: the y stores cannot sink below the flag store).

The consumer (GPU, stream path) - `src/runtime/moe_exec.cu:186-189`:

    runtime::spin_until(bells_[l].cpu_done, bells_[l].seq, g_.s);  // kernel 1: spin on the host flag
    runtime::add_mapped(c.routed, bells_[l].y, -cpu_rows_ * k_.d_model, g_.s);   // kernel 2: READ b.y

Two defects, either alone enough to lose the ordering:

1. **Wrong fence scope** - `spin_kernel` (`src/runtime/doorbell.cu:24-28`) does
   `while (*flag < seq) __nanosleep(256); __threadfence();`. `__threadfence()` is DEVICE scope: it orders this
   thread against device memory, not against writes the HOST made to mapped memory. Acquiring host writes after
   observing a host-written flag needs `__threadfence_system()` (system scope).
2. **The fence is in the wrong kernel** - even a system fence in `spin_kernel` could not order `add_mapped_kernel`'s
   reads: they run in a *separate launch* (`src/runtime/doorbell.cu:47-58`, plain cached float4 loads of the mapped
   host buffer). Stream order between two kernels is a device-scope guarantee about *device* memory; it says nothing
   about when host writes become visible. Volta+ caches sysmem reads in the GPU L2, and `b.y` is the SAME address
   every pass (`src/runtime/moe_driver.cu:48`, one mapped buffer per layer, reused seq after seq) - so
   `add_mapped_kernel` can hit L2 lines from the PREVIOUS pass's add of the same buffer while `*cpu_done` already
   reads `seq`. That is precisely "the flag says done, the data is last pass's": a stale/partial expert term.

The correct host->GPU acquire pattern already exists in the same file: `wait_plan_kernel`
(`src/runtime/doorbell.cu:30-44`) spins on the volatile host word `plan`, does `__threadfence_system()`,
`__syncthreads()`, and only then reads the mapped plan - all in ONE kernel. The plan/go handoff is exact (cp0 and
cp1 share it); the cpu_done join is the only host->GPU data handoff that breaks the pattern.

Everything else in the handshake is ordered: GPU->host publish does `__threadfence_system()` before ringing the
doorbell (`doorbell.cu:19-21`); the driver acquire after the doorbell is a host thread reading host memory
(`moe_driver.cu:115-120`, trivially coherent); `wait_plan`'s device-scope fence after `go` is right because `go`
is written by a DEVICE kernel on the copy stream (`moe_serve.cu:120`).

Why the evidence fits: with CPU_TRELLIS=0 the join is never armed (`moe_paths.cu:60` sets `cpu_rows_ = -T` only
`if (cpu_on)`) -> cp0 exact bit-for-bit; the join is the same stream path for solo decode (`moe_exec.cu:186`,
S=1 included) -> the served path and the teacher-fed solo2 floor are affected too; whether a block hits a stale
line depends on L2 state and timing -> the mismatch moves per run, per row and per layer.

## Suspect (b) - buffer reuse racing the next plan: ruled out

`b.y`/`b.x` are reused per pass, but the next writer cannot start early: the driver serves job (l, seq+1) only
after `*b.doorbell >= seq+1` (`moe_driver.cu:115`), and that doorbell is rung by `publish_kernel(l, seq+1)`,
which is STREAM-ORDERED after this pass's `add_mapped(l, seq)` (`moe_exec.cu:188` precedes the next publish of
layer l in the same stream). So the consumer of `b.y` finishes before the producer of pass seq+1 starts. The
fetch/split paths join with a HOST-side `pool->wait()` BEFORE enqueuing the H2D copy (`moe_exec.cu:193-197`) -
the copy engine then reads host RAM, no cache-staleness window. Correct there.

## Suspect (c) - CPU_DYNAMIC double/zero counting: ruled out for this bug

The split is computed once per (layer, pass): the single loop `moe_serve.cu:102-108` derives BOTH the GPU mask
(`b.mids[i] = to_cpu[i] || skip[i] ? -1 : e`) and the CPU slot list from the same `to_cpu[]` array, so within a
pass every routed entry is counted exactly once on exactly one side. `is_cpu`/admit changes (`moe_serve.cu:154-168`,
`store_->claim`) only move the sets for a LATER pass's split. d0 (CPU_DYNAMIC=0) is still worth running as
confirmation - if (a) is the only bug, d0 will show the SAME moved mismatch as r1, since the static split takes
the identical join.

## The fix

Fuse the acquire into the reader kernel, mirroring `wait_plan_kernel`: one `spin_add_mapped_kernel` - thread 0 of
EVERY block spins on the volatile host flag, `__threadfence_system()`, `__syncthreads()`, then the block reads its
slice of `b.y` (same math as `add_mapped_kernel`, same grid). Every block acquires independently, so no block can
read `b.y` before it personally observed `cpu_done >= seq` with a system-scope acquire. In the common case the CPU
pool is already done when the GPU reaches the join (`serve()` waits for the pool before raising `plan`), so each
block's spin is a single PCIe read. Also fix `spin_kernel`'s fence to `__threadfence_system()` (it is documented
for mapped host words; harmless for device ones). Values are unchanged when the handshake wins the race, so
golden's 7 configurations - including `cpu`, which exercises this exact join - stay byte-identical.
