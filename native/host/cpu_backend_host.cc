#include "../src/cpu_backend.h"
#include "ggml-cpu.h"
ggml_backend_reg_t lm::cpu_reg(const char** name) { *name = "native"; return ggml_backend_cpu_reg(); }
