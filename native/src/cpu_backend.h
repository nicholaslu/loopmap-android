#pragma once
#include "ggml-backend.h"
namespace lm {
// The CPU code built for the best instruction set this processor has; name: which one.
ggml_backend_reg_t cpu_reg(const char** name);
}
