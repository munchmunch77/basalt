// src/models/mistral5/prompt_experts.cpp - the non-MXFP4 expert products of the prompt path.
#include "models/mistral5/prompt.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

// A non-MXFP4 layer's experts on the native grouped kernels (layers MMQ cannot take): the rows quantized to q8_1 once,
// the pairs sorted by expert, then batches of the layer's experts whose entries fit the scratch (the blob is [up | down], gateless).
void PromptPath::experts_native(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, k = g.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    bk::NativeExpertLayout L = bk::native_expert_layout(el.gu_type, el.d_type, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    bk::quantize_q8_1_rows(lat, rows, LT, iq_exq_, st);   // any row count (native_quantize_q8_1 caps at 320 columns)
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    cudaMemcpyAsync(iq_bounds_.data(), eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the expert sort's bounds");
    const std::vector<const void*>& blobs = blobs_;
    const int total_entries = iq_bounds_[(size_t) NE];
    std::vector<unsigned long long> ptrs;
    std::vector<int32_t> starts;
    int cur = 0, e = 0;
    while (cur < total_entries) {
        ptrs.clear();
        starts.assign(1, 0);
        int total = 0;
        while (e < NE && iq_bounds_[(size_t) e + 1] <= cur) ++e;
        while (e < NE && total < kIqBatchEntries) {
            const int e0 = std::max(cur, iq_bounds_[(size_t) e]);
            const int e1 = iq_bounds_[(size_t) e + 1];
            if (e1 <= cur) { ++e; continue; }
            const int take = std::min(kIqBatchEntries - total, e1 - e0);
            ptrs.push_back((unsigned long long) blobs[(size_t) l * NE + e]);
            total += take;
            starts.push_back(total);
            cur = e0 + take;
            if (cur >= e1) ++e;
            else break;   // this expert continues in the next batch
        }
        const int groups = (int) ptrs.size();
        if (groups == 0) break;
        const int base = cur - total;
        int32_t ng = groups;
        cudaMemcpyAsync(iq_ptr_, ptrs.data(), ptrs.size() * 8, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(iq_start_, starts.data(), starts.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(iq_ng_, &ng, 4, cudaMemcpyHostToDevice, st);
        bk::native_expert_grouped(L, iq_ptr_, iq_start_, iq_ng_, eb_.dst + base, eb_.tok + base, groups, total,
                                  iq_exq_, iq_scr_, out, st);
    }
}

// A non-MXFP4 layer's experts on llama.cpp's MMQ int8 tensor cores: the chunk's latent rows quantized once to q8_1, the
// (row, slot) pairs sorted by expert, then batches of the layer's experts whose pair rows fit the buffers: the batch's
// activation rows gathered, the up product (n_ff_exp x n_latent) into FP32 rows, the squared ReLU with the model's soft
// clamp quantized to q8_1 for the down weights, and the down product (n_latent x n_ff_exp) scattered to the pairs' output
// rows. The pointers tables are the same ones the MXFP4 path reads (up_ptrs_, dn_ptrs_), so the staging is unchanged.
void PromptPath::experts_mmq(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, k = g.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const int P = rows * k;
    mmq::quantize(lat, nullptr, mq_xq_tok_, el.gu_type, LT, LT, rows, st);
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    cudaMemcpyAsync(iq_bounds_.data(), eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the expert sort's bounds");
    int pos = 0, e = 0, slot = 0;
    while (pos < P) {
        while (e < NE && iq_bounds_[(size_t) e + 1] <= pos) ++e;
        if (e >= NE) break;
        const int first_e = e;
        cudaEventSynchronize(mq_bounds_ev_[slot]);   // the previous batch's upload from this slot's host buffer has landed
        int32_t* bounds_h = mq_bounds_h_[slot];
        int batch = 0, nb = 0, max_rows = 0;
        bounds_h[0] = 0;
        for (int q = e; q < NE && batch < kMqBatchPairs; ++q) {
            const int a0 = std::max(iq_bounds_[(size_t) q], pos), b0 = iq_bounds_[(size_t) q + 1];
            const int rem = std::max(0, b0 - a0);
            const int take = std::min(rem, kMqBatchPairs - batch);
            batch += take;
            max_rows = std::max(max_rows, take);
            // An unrouted expert keeps a bounds entry (a repeated value) so bounds index zt stays aligned with
            // w_ptrs[first_e + zt]; MMQ's tile loop skips the empty expert.
            bounds_h[++nb] = batch;
            if (take < rem) break;   // this expert continues in the next batch
        }
        if (nb == 0) break;
        cudaMemcpyAsync(mq_bounds_[slot], bounds_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(mq_bounds_ev_[slot], st);
        mmq::gather_q8(mq_xq_tok_, rows, eb_.tok + pos, mq_xq_gu_, batch, LT, st);
        mmq::Product up;
        up.w_ptrs = (const void* const*) (up_ptrs_ + (size_t) l * NE + first_e);
        up.type = el.gu_type;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = nb;
        up.xq = mq_xq_gu_;
        up.bounds = mq_bounds_[slot];
        up.ids = mq_ident_;
        up.total_rows = batch;
        up.max_rows = max_rows;
        up.dst = mq_gu_;
        up.ld_dst = F;
        mq_ctx_->run(up, st);
        // Mistral 5's gateless expert activation uses this clamped squared ReLU.
        mmq::relu2_clamped_quantize(mq_gu_, mq_xq_h_, el.d_type, batch, F, g.clamp, st);
        mmq::Product dn;
        dn.w_ptrs = (const void* const*) (dn_ptrs_ + (size_t) l * NE + first_e);
        dn.type = el.d_type;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.n = nb;
        dn.xq = mq_xq_h_;
        dn.bounds = mq_bounds_[slot];
        dn.ids = eb_.dst + pos;
        dn.total_rows = batch;
        dn.max_rows = max_rows;
        dn.dst = out;
        dn.ld_dst = LT;
        mq_ctx_->run(dn, st);
        pos += batch;
        slot = (slot + 1) & (kMqBoundsSlots - 1);
    }
}


}  // namespace basalt::models::mistral5
