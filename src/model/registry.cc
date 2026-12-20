// general.architecture -> model family: the one place that lists every family TRUSS serves (docs/ENGINE.md).
// Adding a family: its folder under src/model/ and one line here.
#include "engine/model.h"
#include "model/deepseek41/model.h"
#include "model/dense_hybrid/model.h"
#include "model/lfm2moe/model.h"
#include "model/muse_glimmer/model.h"
#include "model/nemochonk/model.h"
#include "model/qwen4exp/model.h"

#include <stdexcept>

namespace truss::engine {

std::unique_ptr<Family> open_family(const gguf::File & f, const DrafterFiles & d)
{
    const std::string arch = f.get_string("general.architecture");
    if (arch == "qwen4exp") {
        // The family is a template on the shape pair: pick it by the numbers in the file, and refuse an
        // unknown geometry with the supported list instead of failing deep inside a kernel launch.
        const qwen4exp::Config c = qwen4exp::Config::from_gguf(f);
        if (c.n_head == 16 && c.d_model == 2048 && c.d_ff_exp == 512 && c.n_expert_used == 8 && c.n_expert == 256)
            return std::make_unique<qwen4exp::FamilyT<qwen4exp::Q4LiteShapes>>(f, d);
        if (c.n_head == 24 && c.d_model == 2560 && c.d_ff_exp == 640 && c.n_expert_used == 10 && c.n_expert == 512)
            return std::make_unique<qwen4exp::FamilyT<qwen4exp::FlashNextShapes>>(f, d);
        throw std::runtime_error("qwen4exp: unsupported shape (d_model " + std::to_string(c.d_model) + ", d_ff_exp " +
                                 std::to_string(c.d_ff_exp) + ", heads " + std::to_string(c.n_head) + ", top-k " +
                                 std::to_string(c.n_expert_used) + "); supported: Flash-Next (2560/640/24/top-10), "
                                 "Q4Lite (2048/512/16/top-8)");
    }
    if (arch == "lfm2moe") return std::make_unique<lfm2moe::Family>(f, d);
    if (arch == "deepseek41") return std::make_unique<deepseek41::Family>(f, d);
    if (arch == "paw-dense") return std::make_unique<dense_hybrid::Family>(f, d);   // PAW-27B-X3.1
    if (arch == "muse-glimmer") return std::make_unique<muse_glimmer::Family>(f, d);
    if (arch == "nemochonk") return std::make_unique<nemochonk::Family>(f, d);
    throw std::runtime_error("unsupported architecture " + arch);
}

}  // namespace truss::engine
