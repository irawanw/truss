// GPU <-> host signalling for decode layers without a synchronizing driver call (Strata's "doorbell", TRACKER #61).
//
// A decode FFN needs the host between the router and the experts (which cold experts to copy, which run on the CPU).
// Instead of cudaStreamSynchronize + relaunch per layer, the host enqueues the whole pass ahead and:
//   publish       the GPU copies the layer's routing (ids, the next layer's predicted ids, weights) and FFN input rows
//                 into mapped pinned host memory, then raises the layer's doorbell (a mapped int = the pass's seq);
//   spin_until    a one-thread kernel holds the stream until a flag reaches seq: the "go" word the copy stream writes
//                 after the layer's expert copies;
//   spin_add_mapped  routed += the CPU tier's rows from mapped host memory, acquiring the done flag in the SAME
//                 kernel as the reads (I7).
// A host driver thread (qwen4exp::Forward) spins on each doorbell, splits the experts, issues the copies and the CPU
// work, and raises the flags. Flags only increase (seq per pass), so no reset is needed between passes.
#pragma once
#include <cuda_runtime.h>

namespace truss::runtime {

// dst_* are mapped host pointers (device view). n_ids = T * k, n_x = T * d.
void publish(const int * ids, const int * pred, const float * wts, int n_ids, const float * x, int n_x, int * dst_ids,
             int * dst_pred, float * dst_wts, float * dst_x, volatile int * doorbell, int seq, cudaStream_t stream);

// waits until *flag >= seq (flag: device memory or a mapped host word)
void spin_until(const volatile int * flag, int seq, cudaStream_t stream);

// Strata's per-layer plan handoff (TRACKER #77): wait until the mapped word plan >= seq (the host writes it straight
// into pinned memory, no CUDA call); then, only when the mapped word need_copy == seq (the layer queued expert
// copies), also until the device word go >= seq (the copy stream writes it behind the copies); then copy n masked
// ids from mapped host memory to dst (n = 0: none). Before, every layer waited for go, which the copy stream wrote
// behind the previous layers' hint copies and meta uploads (TRUSS routed MoE 14.5 ms/pass vs Strata's 4.7).
void wait_plan(const volatile int * plan, const volatile int * need_copy, const volatile int * go, int seq,
               const int * mapped_ids, int * dst, int n, cudaStream_t stream);

// y [n] += x [n] with x in mapped host memory, AFTER the mapped host word flag reaches seq: the spin and the reads
// are ONE kernel and every block takes a __threadfence_system() acquire between them (I7 - the CPU tier's rows must
// not be read from stale L2 lines of the reused buffer; see docs/lanes/i7-notes.md).
void spin_add_mapped(float * y, const float * x, int n, const volatile int * flag, int seq, cudaStream_t stream);

}  // namespace truss::runtime
