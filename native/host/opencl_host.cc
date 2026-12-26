// The tests link the emulator directly, so there is nothing to open.
#include "../src/opencl_shim.h"
bool lm::open_opencl(std::string*) { return true; }
const char* lm::opencl_path() { return "clemu"; }
