// X3.2 build split: FlashNext instantiation TU for ../moe_prefill.cu (see the guard at its bottom).
// Compiling this directly (no CMake) instantiates all shapes, as the single TU did before.
#define TRUSS_MOE_PREFILL_SHAPE 0
#include "../moe_prefill.cu"
