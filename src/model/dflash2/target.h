// What a DFlash2 drafter needs from its target family (the family's StageModel implements it).
#pragma once
#include "engine/model.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace truss::dflash2 {

class Target {
public:
    virtual ~Target() = default;
    virtual void embed_ids(engine::Stage &, const int32_t * ids, int T, float * out) = 0;   // [T][d_model] raw rows
    virtual void head_raw(engine::Stage &, const half * rows16, int n, float * logits) = 0;   // [n][columns]
    virtual int head_rows() const { return 0; }   // the columns when the head scores a vocabulary subset (Drafter reads it)
};

}  // namespace truss::dflash2
