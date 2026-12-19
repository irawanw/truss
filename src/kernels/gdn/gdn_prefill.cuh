// Gated delta rule over a prompt chunk (the GDN mixer's recurrent core), one sequence.
//
// Same contract as ref::gated_delta_rule (kernels/reference/ref.cuh): q, k [T][Hk][128] (l2-normed), v [T][Hv][128],
// g, beta [T][Hv]; value head h reads key head h % Hk; state [Hv][128 (key)][128 (value)] in/out; out [T][Hv][128].
// Token-sequential (exact recurrence, fp32), parallel over heads x state columns: FLOPs are negligible (~3 MFLOP per
// token per layer), so the cost is per-step latency.
#pragma once
#include <cuda_runtime.h>

namespace truss::gdn {

// state may be nullptr (zero start, final state discarded)
void delta_rule(const float * q, const float * k, const float * v, const float * g, const float * beta, float * state,
                float * out, int T, int Hk, int Hv, cudaStream_t stream);
// start from state_in, final state to state_out (may be the same buffer; either may be nullptr). A verify window
// writes to a second buffer so rejected rows leave the committed state untouched (Forward::verify).
void delta_rule(const float * q, const float * k, const float * v, const float * g, const float * beta,
                const float * state_in, float * state_out, float * out, int T, int Hk, int Hv, cudaStream_t stream);

// I5 (Options::xslot + xslot_mixer): T rows, row t is ONE decode step of sequence slot row_slot[t] - the state it
// reads and writes is state_by_slot[row_slot[t]] (in place), its q, k, v, g, beta and out rows are the chunk's row t.
// One launch for all rows; the per-token math is delta_rule's, so a row's result is what the same row gives run alone.
void delta_rule_rows(const float * q, const float * k, const float * v, const float * g, const float * beta,
                     float * const * state_by_slot, const int * row_slot, float * out, int T, int Hk, int Hv,
                     cudaStream_t stream);
// X3.2 port (TensorFold flashnext_gdn_tpr.cuh chain, Apache-2.0): gb[i] = {expf(g[i]), beta[i]} pairs [T][Hv][2],
// and the TPR chain rule consuming them (q unscaled here; the 1/sqrt(S) scale is applied to out, as delta_rule does).
void make_gb(const float * g, const float * beta, float * gb, int n, cudaStream_t stream);
// X3.2 S12: rows8 chain at T==1 (TensorFold flashnext_gdn_rows8.cuh core; fp32, our state layout).
void delta_rule_rows8(const float * q, const float * k, const float * v, const float * g, const float * beta,
                      const float * state_in, float * state_out, float * out, int Hk, int Hv, cudaStream_t stream);
void delta_rule_gb(const float * q, const float * k, const float * v, const float * gb, const float * state_in,
                   float * state_out, float * out, int T, int Hk, int Hv, cudaStream_t stream);

}  // namespace truss::gdn
