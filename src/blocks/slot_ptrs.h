// I5 (Stage I5, docs/lanes/I5-results.md): the batched cross-slot mixer runs ONE kernel for the whole chunk and picks
// each row's OWN slot state on the device,
//     state = state_by_slot[row_slot[t]]
// so a block hands its kernels a device array of its per-slot state pointers. The pointers come from alloc_slots and
// only move when a buffer is swapped (a verify window flips Gdn's recurrent buffer), so ensure() copies them over only
// when the host list actually changed: one small H2D the first time, none in steady state. Reached only behind
// Options::xslot (TRUSS_XSLOT), so every existing path never builds one.
#pragma once
#include "engine/gpu.h"
#include "engine/util.h"

#include <cstring>
#include <vector>

namespace truss::blocks {

template <class T> class SlotPtrs {
public:
    // `now` = the per-slot pointers, in slot order; staged to the device when they differ from the last call
    void ensure(engine::Gpu & g, const std::vector<T *> & now)
    {
        if (!dev_ || cap_ < (int) now.size()) {
            cap_ = (int) now.size();
            dev_ = g.alloc<T *>(cap_);
            host_.clear();
        }
        engine::require((int) now.size() <= cap_, "SlotPtrs: more slots than the table");
        if (now == host_) return;
        TRUSS_CUDA(cudaMemcpyAsync(dev_, now.data(), sizeof(T *) * now.size(), cudaMemcpyHostToDevice, g.s));
        host_ = now;
    }
    T * const * dev() const { return dev_; }

private:
    T ** dev_ = nullptr;
    int cap_ = 0;
    std::vector<T *> host_;
};

// the same for a per-slot value table (dsa::KvCache: six pointers that make one slot's cache), compared by bytes
template <class T> class SlotTable {
public:
    void ensure(engine::Gpu & g, const std::vector<T> & now)
    {
        if (!dev_ || cap_ < (int) now.size()) {
            cap_ = (int) now.size();
            dev_ = g.alloc<T>(cap_);
            host_.clear();
        }
        engine::require((int) now.size() <= cap_, "SlotTable: more slots than the table");
        if (host_.size() == now.size() && !memcmp(host_.data(), now.data(), sizeof(T) * now.size())) return;
        TRUSS_CUDA(cudaMemcpyAsync(dev_, now.data(), sizeof(T) * now.size(), cudaMemcpyHostToDevice, g.s));
        host_ = now;
    }
    const T * dev() const { return dev_; }

private:
    T * dev_ = nullptr;
    int cap_ = 0;
    std::vector<T> host_;
};

}  // namespace truss::blocks
