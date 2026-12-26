// clemu: a small OpenCL "driver" for tests on this Mac. It compiles ggml's own kernels with clang and runs them
// on the CPU, work-item by work-item, with real barriers and strict checks. It pretends to be a Mali GPU.
// It tests ggml's host code and the arithmetic of the kernels, not Mali's compiler, driver, memory model or speed.
//
// Environment: CLEMU_CLANG, CLEMU_COMPILE (path of compile.py), CLEMU_CACHE (folder)
//   CLEMU_NAME=<device name>  CLEMU_FAIL_BUILD=<text in the source>  CLEMU_FAIL_ENQUEUE=<n: the n-th launch fails>
//   CLEMU_ABORT=<kernel>: every wait after its launch fails with -14
//   CLEMU_WRONG=<kernel>: its results are changed a little  CLEMU_MAX_ALLOC=<MB>  CLEMU_NO_FP16=1  CLEMU_NO_DOT=1  CLEMU_STATS=1
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct _cl_platform_id {} g_platform;
struct _cl_device_id {} g_device;
struct _cl_context {} g_context;
struct _cl_command_queue {} g_queue;
struct _cl_event { cl_ulong start, end; } g_event;
static cl_ulong g_start, g_end;  // of the last launch: launches run one after another and at once
struct Image { char* p; size_t width; int type; };  // as in builtins.h
struct _cl_mem { Image image{}; std::atomic<int> refs{1}; char* p; size_t size; cl_mem parent = nullptr; void* map = nullptr; size_t map_size = 0; };
constexpr int kWorkers = 8;
struct Copy { void* dl; int* v[6]; };  // one copy of the program per worker: "local" variables of a kernel are static in it
struct _cl_program { std::atomic<int> refs{1}; std::string src, opts, log; Copy copy[kWorkers] = {}; };
struct Arg { bool set = false; uint64_t value = 0; size_t size = 0; cl_mem mem = nullptr; };
struct _cl_kernel { std::atomic<int> refs{1}; cl_program prog; std::string name, kinds; void (*fn[kWorkers])(uint64_t*); std::vector<Arg> args; };

static const char* env(const char* n) { const char* v = getenv(n); return v && *v ? v : nullptr; }
static bool adreno() { return env("CLEMU_NAME") && strstr(env("CLEMU_NAME"), "Adreno"); }  // images, and the extensions of an Adreno
static std::map<std::string, std::pair<int, double>> g_stats;
static struct AtExit { ~AtExit() { if (env("CLEMU_STATS")) for (auto& [n, s] : g_stats) fprintf(stderr, "clemu: %-34s %6d launches %8.2f s\n", n.c_str(), s.first, s.second); } } g_at_exit;

// ---- work-items as fibers: a barrier switches back to the group's loop
extern "C" void clemu_switch(void** from, void* to);
__asm__(".text\n.globl _clemu_switch\n.p2align 2\n_clemu_switch:\n"
        "sub sp, sp, #160\nstp x19, x20, [sp]\nstp x21, x22, [sp, #16]\nstp x23, x24, [sp, #32]\nstp x25, x26, [sp, #48]\nstp x27, x28, [sp, #64]\nstp x29, x30, [sp, #80]\n"
        "stp d8, d9, [sp, #96]\nstp d10, d11, [sp, #112]\nstp d12, d13, [sp, #128]\nstp d14, d15, [sp, #144]\nmov x9, sp\nstr x9, [x0]\nmov sp, x1\n"
        "ldp x19, x20, [sp]\nldp x21, x22, [sp, #16]\nldp x23, x24, [sp, #32]\nldp x25, x26, [sp, #48]\nldp x27, x28, [sp, #64]\nldp x29, x30, [sp, #80]\n"
        "ldp d8, d9, [sp, #96]\nldp d10, d11, [sp, #112]\nldp d12, d13, [sp, #128]\nldp d14, d15, [sp, #144]\nadd sp, sp, #160\nret\n");
constexpr size_t kStack = 128 << 10, kMaxGroup = 1024;
struct Worker { char* stacks = nullptr; void* sp[kMaxGroup]; bool done[kMaxGroup]; void* main; int cur; void (*fn)(uint64_t*); uint64_t* args; };
static thread_local Worker* t_worker;
static thread_local int* const* g_fault_v;
static void item_main() {
  Worker* w = t_worker;
  uint64_t a[80];
  memcpy(a, w->args, sizeof a);
  w->fn(a);
  w->done[w->cur] = true;
  clemu_switch(&w->sp[w->cur], w->main);
  abort();
}
extern "C" __attribute__((visibility("default"), used)) void clemu_barrier() { Worker* w = t_worker; clemu_switch(&w->sp[w->cur], w->main); }

extern "C" __attribute__((visibility("default"), used)) void clemu_bad_image(int i, size_t width, int type) { fprintf(stderr, "clemu: reads pixel %d of an image with %zu, type %d\n", i, width, type); _exit(3); }

// A buffer overrun ends the program: say where.
static const char* volatile g_kernel = "";
static void on_fault(int, siginfo_t* i, void*) {
  Worker* w = t_worker;
  fprintf(stderr, "clemu: %s reads or writes outside its buffers, at %p, group (%d %d %d) item %d\n", g_kernel, i->si_addr, w ? g_fault_v[2][0] : -1, w ? g_fault_v[2][1] : -1, w ? g_fault_v[2][2] : -1, w ? w->cur : -1);
  _exit(3);
}
static bool g_aborted = false;
static cl_int launch(cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws) {
  size_t g[3] = {1, 1, 1}, l[3] = {1, 1, 1};
  for (cl_uint i = 0; i < dim; ++i) { g[i] = gws[i]; l[i] = lws ? lws[i] : (i == 0 ? (g[0] % 64 == 0 ? 64 : 1) : 1); }
  for (int i = 0; i < 3; ++i) if (!l[i] || g[i] % l[i]) { fprintf(stderr, "clemu: %s: global %zu is no multiple of local %zu\n", k->name.c_str(), g[i], l[i]); return CL_INVALID_WORK_GROUP_SIZE; }
  const size_t items = l[0] * l[1] * l[2];
  if (items > 1024) return CL_INVALID_WORK_GROUP_SIZE;
  size_t local = 0;
  for (size_t i = 0; i < k->args.size(); ++i) {
    if (!k->args[i].set) { fprintf(stderr, "clemu: %s: argument %zu not set\n", k->name.c_str(), i); return CL_INVALID_KERNEL_ARGS; }
    if (k->kinds[i] == 'l') local += (k->args[i].size + 127) & ~size_t(127);
  }
  if (local > 32768) return CL_OUT_OF_RESOURCES;
  if (const char* f = env("CLEMU_ABORT")) if (k->name == f) { g_aborted = true; return CL_SUCCESS; }
  static std::atomic<int> count{0};
  if (const char* f = env("CLEMU_FAIL_ENQUEUE")) if (++count == atoi(f)) return CL_OUT_OF_RESOURCES;
  const auto t0 = std::chrono::steady_clock::now();
  const size_t n[3] = {g[0] / l[0], g[1] / l[1], g[2] / l[2]}, total = n[0] * n[1] * n[2];
  std::atomic<size_t> counter{0};
  std::atomic<size_t>* next = &counter;
  static Worker workers[kWorkers];
  const size_t *gp = g, *lp = l, *np = n;
  g_kernel = k->name.c_str();
  static bool installed = [] { struct sigaction a{}; a.sa_sigaction = on_fault; a.sa_flags = SA_SIGINFO | SA_ONSTACK; sigaction(SIGBUS, &a, nullptr); sigaction(SIGSEGV, &a, nullptr); return true; }();
  (void)installed;
  dispatch_apply(std::min<size_t>(kWorkers, total), DISPATCH_APPLY_AUTO, ^(size_t t) {
    Worker& w = workers[t];
    if (!w.stacks) w.stacks = (char*)mmap(nullptr, kStack * kMaxGroup, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    std::vector<char> lm(local + 128, (char)0x7f);  // local memory starts as garbage
    uint64_t a[80] = {};
    char* lpos = (char*)(((uintptr_t)lm.data() + 127) & ~uintptr_t(127));
    for (size_t i = 0; i < k->args.size(); ++i) {
      const Arg& r = k->args[i];
      if (k->kinds[i] == 'i') a[i] = r.mem ? (uint64_t)&r.mem->image : 0;
      else if (k->kinds[i] == 'g' || k->kinds[i] == 'c') a[i] = r.mem ? (uint64_t)r.mem->p : 0;
      else if (k->kinds[i] == 'l') { a[i] = (uint64_t)lpos; lpos += (r.size + 127) & ~size_t(127); }
      else a[i] = r.value;
    }
    w.fn = k->fn[t]; w.args = a;
    int* const* v = k->prog->copy[t].v;  // gid lid grp lsz gsz ngrp
    for (int d = 0; d < 3; ++d) { v[3][d] = (int)lp[d]; v[4][d] = (int)gp[d]; v[5][d] = (int)np[d]; }
    for (size_t id; (id = (*next)++) < total;) {
      const size_t grp[3] = {id % np[0], id / np[0] % np[1], id / np[0] / np[1]};
      for (size_t i = 0; i < items; ++i) {
        w.done[i] = false;
        char* top = w.stacks + kStack * (i + 1) - 160 - 64;
        memset(top, 0, 160);
        *(void**)(top + 88) = (void*)item_main;  // x30
        w.sp[i] = top;
      }
      for (size_t left = items; left;) {
        size_t stopped = 0;
        for (size_t i = 0; i < items; ++i) {
          if (w.done[i]) continue;
          const size_t lid[3] = {i % lp[0], i / lp[0] % lp[1], i / lp[0] / lp[1]};
          for (int d = 0; d < 3; ++d) { v[0][d] = (int)(grp[d] * lp[d] + lid[d]); v[1][d] = (int)lid[d]; v[2][d] = (int)grp[d]; }
          w.cur = (int)i;
          t_worker = &w; g_fault_v = v;
          clemu_switch(&w.main, w.sp[i]);
          if (w.done[i]) --left; else ++stopped;
        }
        if (stopped && left != items && stopped != left) { fprintf(stderr, "clemu: %s: not all work-items reached the barrier\n", k->name.c_str()); abort(); }
        if (stopped && left < items) { fprintf(stderr, "clemu: %s: some work-items ended while others wait\n", k->name.c_str()); abort(); }
      }
    }
  });
  // A fault: one value in a hundred of the output (the last buffer that is not const) is 10 % off.
  if (const char* wr = env("CLEMU_WRONG")) if (k->name == wr)
    for (size_t i = k->args.size(); i-- > 0;) {
      if (k->kinds[i] != 'g' || !k->args[i].mem || k->args[i].mem->size <= 64) continue;  // a counter, or not used
      const cl_mem m = k->args[i].mem;
      const size_t off = i + 1 < k->args.size() && k->kinds[i + 1] == 's' && k->args[i + 1].size == 8 && k->args[i + 1].value < m->size ? k->args[i + 1].value : 0;
      const bool half = k->name.find("f32_f16") != std::string::npos && k->name.find("cpy") != std::string::npos || k->name.find("pad_f16") != std::string::npos;
      const size_t n = std::min<size_t>((m->size - off) / (half ? 2 : 4), 200000);
      for (size_t x = 0; x < n; x += 100) if (half) ((__fp16*)(m->p + off))[x] *= 1.1f; else ((float*)(m->p + off))[x] *= 1.1f;
      break;
    }
  auto& s = g_stats[k->name]; ++s.first; s.second += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  g_start = t0.time_since_epoch().count(); g_end = std::chrono::steady_clock::now().time_since_epoch().count();
  return CL_SUCCESS;
}

template <class T> static cl_int put(T v, size_t n, void* out, size_t* ret) { if (ret) *ret = sizeof v; if (out) { if (n < sizeof v) return CL_INVALID_VALUE; memcpy(out, &v, sizeof v); } return CL_SUCCESS; }
static cl_int put_s(const std::string& v, size_t n, void* out, size_t* ret) { if (ret) *ret = v.size() + 1; if (out) { if (n < v.size() + 1) return CL_INVALID_VALUE; memcpy(out, v.c_str(), v.size() + 1); } return CL_SUCCESS; }
static void err(cl_int* e, cl_int v) { if (e) *e = v; }

extern "C" {
cl_int clGetPlatformIDs(cl_uint n, cl_platform_id* p, cl_uint* c) { if (p && n) *p = &g_platform; if (c) *c = 1; return CL_SUCCESS; }
cl_int clGetPlatformInfo(cl_platform_id, cl_platform_info i, size_t n, void* o, size_t* r) { return put_s(i == CL_PLATFORM_VERSION ? "OpenCL 3.0 clemu" : "Platform clemu, not a real GPU", n, o, r); }
cl_int clGetDeviceIDs(cl_platform_id, cl_device_type, cl_uint n, cl_device_id* d, cl_uint* c) { if (d && n) *d = &g_device; if (c) *c = 1; return CL_SUCCESS; }
cl_int clGetDeviceInfo(cl_device_id, cl_device_info i, size_t n, void* o, size_t* r) {
  switch (i) {
    case CL_DEVICE_NAME: return put_s(env("CLEMU_NAME") ? env("CLEMU_NAME") : "Mali-G710 (clemu)", n, o, r);
    case CL_DEVICE_VENDOR: return put_s("ARM", n, o, r);
    case CL_DEVICE_VERSION: return put_s("OpenCL 3.0 clemu", n, o, r);
    case CL_DEVICE_OPENCL_C_VERSION: return put_s("OpenCL C 3.0 clemu", n, o, r);
    case CL_DRIVER_VERSION: return put_s("clemu", n, o, r);
    case CL_DEVICE_EXTENSIONS: return put_s(std::string("cl_khr_global_int32_base_atomics cl_khr_byte_addressable_store ") + (env("CLEMU_NO_FP16") ? "" : "cl_khr_fp16 ") + (adreno() ? "cl_khr_subgroups cl_qcom_reqd_sub_group_size " : "") + (env("CLEMU_NO_DOT") ? "" : adreno() ? "cl_khr_integer_dot_product " : "cl_arm_integer_dot_product_accumulate_int8 "), n, o, r);  // no subgroups on purpose
    case CL_DEVICE_TYPE: return put<cl_device_type>(CL_DEVICE_TYPE_GPU, n, o, r);
    case CL_DEVICE_PLATFORM: return put<cl_platform_id>(&g_platform, n, o, r);
    case CL_DEVICE_GLOBAL_MEM_SIZE: return put<cl_ulong>(8ull << 30, n, o, r);
    case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return put<cl_ulong>((env("CLEMU_MAX_ALLOC") ? atoll(env("CLEMU_MAX_ALLOC")) : 2048) << 20, n, o, r);
    case CL_DEVICE_LOCAL_MEM_SIZE: return put<cl_ulong>(32768, n, o, r);
    case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return put<cl_uint>(1024, n, o, r);
    case CL_DEVICE_MAX_COMPUTE_UNITS: return put<cl_uint>(7, n, o, r);
    case CL_DEVICE_MAX_CLOCK_FREQUENCY: return put<cl_uint>(848, n, o, r);
    case CL_DEVICE_MAX_WORK_GROUP_SIZE: return put<size_t>(1024, n, o, r);
    case CL_DEVICE_SVM_CAPABILITIES: return put<cl_device_svm_capabilities>(0, n, o, r);
    case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: return put<cl_bool>(CL_FALSE, n, o, r);
    case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: case CL_DEVICE_IMAGE2D_MAX_WIDTH: case CL_DEVICE_IMAGE2D_MAX_HEIGHT: case CL_DEVICE_IMAGE3D_MAX_WIDTH: case CL_DEVICE_IMAGE3D_MAX_HEIGHT: case CL_DEVICE_IMAGE3D_MAX_DEPTH: return put<size_t>(i == CL_DEVICE_IMAGE_MAX_BUFFER_SIZE && adreno() ? 134217728 : 65536, n, o, r);
    default: return CL_INVALID_VALUE;
  }
}
cl_context clCreateContext(const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, size_t, void*), void*, cl_int* e) { err(e, 0); return &g_context; }
cl_command_queue clCreateCommandQueue(cl_context, cl_device_id, cl_command_queue_properties, cl_int* e) { err(e, 0); return &g_queue; }

cl_mem clCreateBuffer(cl_context, cl_mem_flags, size_t size, void* host, cl_int* e) {
  if (!size || size > (size_t)(env("CLEMU_MAX_ALLOC") ? atoll(env("CLEMU_MAX_ALLOC")) : 2048) << 20) { err(e, CL_INVALID_BUFFER_SIZE); return nullptr; }
  // The buffer ends at a page that cannot be read: running over the end stops the program.
  const size_t page = 16384, body = (size + 127) & ~size_t(127), pages = (body + page - 1) / page * page;
  auto* m = new _cl_mem;
  m->map_size = pages + page; m->map = mmap(nullptr, m->map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (m->map == MAP_FAILED) { delete m; err(e, CL_MEM_OBJECT_ALLOCATION_FAILURE); return nullptr; }
  mprotect((char*)m->map + pages, page, PROT_NONE);
  m->p = (char*)m->map + pages - body; m->size = size;
  if (host) memcpy(m->p, host, size);
  err(e, 0); return m;
}
cl_mem clCreateBufferWithProperties(cl_context c, const cl_mem_properties*, cl_mem_flags f, size_t s, void* h, cl_int* e) { return clCreateBuffer(c, f, s, h, e); }
cl_mem clCreateSubBuffer(cl_mem b, cl_mem_flags, cl_buffer_create_type, const void* i, cl_int* e) {
  auto* r = (const cl_buffer_region*)i;
  if (r->origin % 128) { err(e, CL_MISALIGNED_SUB_BUFFER_OFFSET); return nullptr; }
  if (b->parent || r->origin + r->size > b->size) { err(e, CL_INVALID_VALUE); return nullptr; }
  auto* m = new _cl_mem; m->p = b->p + r->origin; m->size = r->size; m->parent = b; ++b->refs; err(e, 0); return m;
}
cl_int clReleaseMemObject(cl_mem m) { if (--m->refs == 0) { if (m->parent) clReleaseMemObject(m->parent); else munmap(m->map, m->map_size); delete m; } return CL_SUCCESS; }
cl_mem clCreateImage(cl_context, cl_mem_flags, const cl_image_format* f, const cl_image_desc* d, void*, cl_int* e) {
  if (adreno() && d->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER && f->image_channel_order == CL_RGBA && d->buffer) {
    const int type = f->image_channel_data_type == CL_UNSIGNED_INT32 ? 0 : f->image_channel_data_type == CL_FLOAT ? 1 : f->image_channel_data_type == CL_HALF_FLOAT ? 2 : -1;
    if (type < 0 || !d->image_width || d->image_width * (type == 2 ? 8 : 16) > d->buffer->size) { err(e, CL_INVALID_IMAGE_SIZE); return nullptr; }
    auto* m = new _cl_mem; m->p = d->buffer->p; m->size = d->buffer->size; m->parent = d->buffer; ++d->buffer->refs; m->image = {m->p, d->image_width, type}; err(e, 0); return m;
  }
  fprintf(stderr, "clemu: an image is wanted\n"); err(e, CL_INVALID_OPERATION); return nullptr; }

cl_program clCreateProgramWithSource(cl_context, cl_uint n, const char** s, const size_t* len, cl_int* e) { auto* p = new _cl_program; for (cl_uint i = 0; i < n; ++i) p->src.append(s[i], len && len[i] ? len[i] : strlen(s[i])); err(e, 0); return p; }
cl_program clCreateProgramWithBinary(cl_context, cl_uint, const cl_device_id*, const size_t* n, const unsigned char** b, cl_int* st, cl_int* e) { auto* p = new _cl_program; p->src.assign((const char*)b[0], n[0]); err(st, 0); err(e, 0); return p; }
cl_int clBuildProgram(cl_program p, cl_uint, const cl_device_id*, const char* o, void (*)(cl_program, void*), void*) {
  p->opts = o ? o : "";
  if (const char* f = env("CLEMU_FAIL_BUILD")) if (p->src.find(f) != std::string::npos) { p->log = "clemu: this program fails on request"; return CL_BUILD_PROGRAM_FAILURE; }
  const std::string dir = env("CLEMU_CACHE") ? env("CLEMU_CACHE") : "/tmp", base = dir + "/" + std::to_string(std::hash<std::string>()(p->src + '\0' + p->opts)), lib = base + ".dylib";
  if (access(lib.c_str(), R_OK)) {
    const std::string own = base + "." + std::to_string(getpid());  // several programs may compile the same at once
    std::ofstream(own + ".cl") << p->src;
    const std::string cmd = "python3 '" + std::string(env("CLEMU_COMPILE")) + "' '" + own + ".cl' '" + p->opts + "' '" + own + ".tmp.dylib' '" + env("CLEMU_CLANG") + "' > '" + own + ".log' 2>&1 && mv '" + own + ".tmp.dylib' '" + lib + "'";
    if (system(cmd.c_str())) { std::ifstream f(own + ".log"); p->log.assign(std::istreambuf_iterator<char>(f), {}); return CL_BUILD_PROGRAM_FAILURE; }
  }
  for (int t = 0; t < kWorkers; ++t) {
    const std::string copy = base + "." + std::to_string(getpid()) + "." + std::to_string(t) + ".dylib";
    { std::ifstream i(lib, std::ios::binary); std::ofstream(copy, std::ios::binary) << i.rdbuf(); }
    Copy& c = p->copy[t];
    c.dl = dlopen(copy.c_str(), RTLD_NOW | RTLD_LOCAL); unlink(copy.c_str());
    if (!c.dl) { p->log = dlerror(); return CL_BUILD_PROGRAM_FAILURE; }
    int i = 0; for (const char* n : {"clemu_gid", "clemu_lid", "clemu_grp", "clemu_lsz", "clemu_gsz", "clemu_ngrp"}) c.v[i++] = (int*)dlsym(c.dl, n);
  }
  return CL_SUCCESS;
}
cl_int clGetProgramBuildInfo(cl_program p, cl_device_id, cl_program_build_info, size_t n, void* o, size_t* r) { return put_s(p->log, n, o, r); }
cl_int clGetProgramInfo(cl_program p, cl_program_info i, size_t n, void* o, size_t* r) {
  if (i == CL_PROGRAM_NUM_DEVICES) return put<cl_uint>(1, n, o, r);
  if (i == CL_PROGRAM_BINARY_SIZES) return put<size_t>(p->src.size(), n, o, r);
  if (i == CL_PROGRAM_BINARIES) { memcpy(*(char**)o, p->src.data(), p->src.size()); return CL_SUCCESS; }
  return CL_INVALID_VALUE;
}
cl_int clReleaseProgram(cl_program p) { --p->refs; return CL_SUCCESS; }
cl_kernel clCreateKernel(cl_program p, const char* name, cl_int* e) {
  auto* kinds = (const char*)dlsym(p->copy[0].dl, (std::string("clemu_kinds_") + name).c_str());
  if (!kinds) { err(e, CL_INVALID_KERNEL_NAME); return nullptr; }
  auto* k = new _cl_kernel; k->prog = p; ++p->refs; k->name = name; k->kinds = kinds; k->args.resize(k->kinds.size());
  for (int t = 0; t < kWorkers; ++t) k->fn[t] = (void (*)(uint64_t*))dlsym(p->copy[t].dl, (std::string("clemu_call_") + name).c_str());
  err(e, 0); return k;
}
cl_int clReleaseKernel(cl_kernel k) { if (--k->refs == 0) { clReleaseProgram(k->prog); delete k; } return CL_SUCCESS; }
cl_int clSetKernelArg(cl_kernel k, cl_uint i, size_t n, const void* v) {
  if (i >= k->args.size()) return CL_INVALID_ARG_INDEX;
  Arg& a = k->args[i];
  a = Arg{true, 0, n, nullptr};
  if (k->kinds[i] == 'l') return v ? CL_INVALID_ARG_VALUE : CL_SUCCESS;
  if (k->kinds[i] == 'i' && (n != sizeof(cl_mem) || !v || !(*(const cl_mem*)v)->image.p)) { fprintf(stderr, "clemu: %s: argument %u must be an image\n", k->name.c_str(), i); return CL_INVALID_ARG_VALUE; }
  if (k->kinds[i] != 'i' && n == sizeof(cl_mem) && k->kinds[i] != 's' && v && *(const cl_mem*)v && (*(const cl_mem*)v)->image.p) return CL_INVALID_ARG_VALUE;
  if (strchr("gci", k->kinds[i])) { if (n != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE; a.mem = v ? *(const cl_mem*)v : nullptr; return CL_SUCCESS; }
  if (!v || n > 8) return CL_INVALID_ARG_SIZE;
  memcpy(&a.value, v, n); return CL_SUCCESS;
}
cl_int clGetKernelInfo(cl_kernel k, cl_kernel_info, size_t n, void* o, size_t* r) { return put_s(k->name, n, o, r); }
// CLEMU_KERNEL_WG=<n>: the attention kernels allow only work-groups up to n
static size_t max_wg(cl_kernel k) { const char* e = getenv("CLEMU_KERNEL_WG"); return e && !k->name.compare(0, 3, "fa_") ? atoi(e) : 1024; }
cl_int clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id, cl_kernel_work_group_info i, size_t n, void* o, size_t* r) { return i == CL_KERNEL_WORK_GROUP_SIZE ? put<size_t>(max_wg(k), n, o, r) : i == CL_KERNEL_LOCAL_MEM_SIZE ? put<cl_ulong>(0, n, o, r) : i == CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE ? put<size_t>(16, n, o, r) : put<cl_ulong>(0, n, o, r); }
cl_int clGetKernelSubGroupInfo(cl_kernel, cl_device_id, cl_kernel_sub_group_info, size_t, const void*, size_t, void*, size_t*) { return CL_INVALID_OPERATION; }
cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel k, cl_uint d, const size_t*, const size_t* g, const size_t* l, cl_uint, const cl_event*, cl_event* ev) { 
  if (l) { size_t n = 1; for (cl_uint i = 0; i < d; ++i) n *= l[i]; if (n > max_wg(k)) return CL_INVALID_WORK_GROUP_SIZE; }
  const cl_int r = launch(k, d, g, l);
  if (ev) *ev = r ? nullptr : new _cl_event{g_start, g_end};
  return r; }
cl_int clEnqueueReadBuffer(cl_command_queue, cl_mem m, cl_bool, size_t off, size_t n, void* p, cl_uint, const cl_event*, cl_event* ev) { if (off + n > m->size) return CL_INVALID_VALUE; memcpy(p, m->p + off, n); if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem m, cl_bool, size_t off, size_t n, const void* p, cl_uint, const cl_event*, cl_event* ev) { if (off + n > m->size) return CL_INVALID_VALUE; memcpy(m->p + off, p, n); if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clEnqueueCopyBuffer(cl_command_queue, cl_mem a, cl_mem b, size_t x, size_t y, size_t n, cl_uint, const cl_event*, cl_event* ev) { if (x + n > a->size || y + n > b->size) return CL_INVALID_VALUE; memmove(b->p + y, a->p + x, n); if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clEnqueueFillBuffer(cl_command_queue, cl_mem m, const void* v, size_t vs, size_t off, size_t n, cl_uint, const cl_event*, cl_event*) { for (size_t i = 0; i < n; i += vs) memcpy(m->p + off + i, v, vs); return CL_SUCCESS; }
void* clEnqueueMapBuffer(cl_command_queue, cl_mem m, cl_bool, cl_map_flags, size_t off, size_t, cl_uint, const cl_event*, cl_event*, cl_int* e) { err(e, 0); return m->p + off; }
cl_int clEnqueueUnmapMemObject(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event* ev) { if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clEnqueueBarrierWithWaitList(cl_command_queue, cl_uint, const cl_event*, cl_event* ev) { if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clEnqueueMarkerWithWaitList(cl_command_queue, cl_uint, const cl_event*, cl_event* ev) { if (ev) *ev = &g_event; return CL_SUCCESS; }
cl_int clWaitForEvents(cl_uint, const cl_event*) { return g_aborted ? CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST : CL_SUCCESS; }
cl_int clGetEventInfo(cl_event, cl_event_info, size_t n, void* o, size_t* r) { return put<cl_int>(CL_COMPLETE, n, o, r); }
cl_int clReleaseEvent(cl_event e) { if (e != &g_event) delete e; return CL_SUCCESS; }
cl_int clGetEventProfilingInfo(cl_event e, cl_profiling_info i, size_t n, void* o, size_t* r) { return put<cl_ulong>(i == CL_PROFILING_COMMAND_END ? e->end : e->start, n, o, r); }
cl_int clFinish(cl_command_queue) { return CL_SUCCESS; }
cl_int clFlush(cl_command_queue) { return CL_SUCCESS; }
}
