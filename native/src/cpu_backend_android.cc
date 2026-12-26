// ggml's CPU code is linked three times, each built for one instruction set and with its own symbol
// prefix (build_android.sh). Only the variant this processor supports is ever called.
#include <sys/auxv.h>

#include <cstdlib>
#include <cstring>

#include "cpu_backend.h"

extern "C" ggml_backend_reg_t v80_ggml_backend_cpu_reg(void);
extern "C" ggml_backend_reg_t v82_ggml_backend_cpu_reg(void);
extern "C" ggml_backend_reg_t v86_ggml_backend_cpu_reg(void);

ggml_backend_reg_t lm::cpu_reg(const char** name) {
  const unsigned long a = getauxval(AT_HWCAP), b = getauxval(AT_HWCAP2);
  const bool fp16 = (a >> 9 & 1) && (a >> 10 & 1), dot = a >> 20 & 1, i8mm = b >> 13 & 1;  // HWCAP_FPHP, _ASIMDHP, _ASIMDDP, HWCAP2_I8MM
  const char* force = getenv("LOOPMAP_CPU");  // tests: "v80" or "v82" choose a lower variant
  if (fp16 && dot && i8mm && !force) { *name = "armv8.2+fp16+dotprod+i8mm"; return v86_ggml_backend_cpu_reg(); }
  if (fp16 && dot && !(force && !strcmp(force, "v80"))) { *name = "armv8.2+fp16+dotprod"; return v82_ggml_backend_cpu_reg(); }
  *name = "armv8.0";
  return v80_ggml_backend_cpu_reg();
}
