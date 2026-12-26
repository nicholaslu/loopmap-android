#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "cpu_backend.h"
#include "gpu_check.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#ifdef LOOPMAP_METAL
#include "ggml-metal.h"
#endif
#ifdef LOOPMAP_OPENCL
#include "ggml-opencl.h"
#include "opencl_shim.h"
#endif
#ifdef LOOPMAP_VULKAN
#include <sys/stat.h>
#include "ggml-vulkan.h"
#include "vulkan_shim.h"
#endif

namespace lm {
#ifdef LOOPMAP_ATTENTION_TEST
ggml_tensor* test_attention(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, float, bool, const std::string&);  // host/attention_cpu.cc
#endif
namespace {
constexpr int64_t C = 1024;  // width of encoder and trunk
constexpr double kAheadWork = 1e11;  // multiplications: about 0.5 s on a Mali-G710
constexpr int kLargeScores = 15;  // the layer of the trunk whose attention between images has large scores: about 430, see docs/mali_fast.md
// Up to so many keys the attention is always exact (flash_attn_mali.cpp).
const int64_t kShortList = getenv("GGML_OPENCL_MALI_FA_SHORT") ? atoi(getenv("GGML_OPENCL_MALI_FA_SHORT")) : 2048;
constexpr int kLayers = 24, kSpecial = 17, kEncPrefix = 5;

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }
struct InputError : std::runtime_error { using std::runtime_error::runtime_error; };  // no other processor would help
[[noreturn]] void bad_input(const std::string& m) { throw InputError(m); }

// ggml's messages go to stderr as before; the last warning or error is kept, to say why a GPU was not used.
class Log {
 public:
  void start() {
    static std::once_flag once;
    std::call_once(once, [this] { ggml_log_set([](ggml_log_level l, const char* t, void* p) { ((Log*)p)->add(l, t); }, this); });
    std::lock_guard<std::mutex> g(mu_);
    last_.clear(); first_error_.clear();
  }
  std::string first_error() { std::lock_guard<std::mutex> g(mu_); return first_error_; }
  std::string last() { std::lock_guard<std::mutex> g(mu_); return last_; }
 private:
  void add(ggml_log_level l, const char* t) {
    if (l == GGML_LOG_LEVEL_DEBUG) return;
    fputs(t, stderr);
    fflush(stderr);
    if (l != GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_ERROR) return;
    std::string v;
    for (const char* c = t; *c && v.size() < 400; ++c) v += (unsigned char)*c < 32 ? ' ' : *c;
    while (!v.empty() && v.back() == ' ') v.pop_back();
    std::lock_guard<std::mutex> g(mu_);
    if (!v.empty() && v.find("drop unsupported device") == std::string::npos) last_ = v;
    if (l == GGML_LOG_LEVEL_ERROR && first_error_.empty()) first_error_ = v;
  }
  std::mutex mu_;
  std::string last_, first_error_;  // the first error usually names the cause, e.g. what the compiler said
} g_log;
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class T, void (*F)(T*)> struct Del { void operator()(T* p) const { F(p); } };
using Ctx = std::unique_ptr<ggml_context, Del<ggml_context, ggml_free>>;
using Buf = std::unique_ptr<ggml_backend_buffer, Del<ggml_backend_buffer, ggml_backend_buffer_free>>;
using Backend = std::unique_ptr<ggml_backend, Del<ggml_backend, ggml_backend_free>>;
using Sched = std::unique_ptr<ggml_backend_sched, Del<ggml_backend_sched, ggml_backend_sched_free>>;
using Gguf = std::unique_ptr<gguf_context, Del<gguf_context, gguf_free>>;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;

// A tensor that outlives a graph, in its own buffer.
struct State {
  Ctx ctx; Buf buf; ggml_tensor* t = nullptr;
  void reset() { buf.reset(); ctx.reset(); t = nullptr; }
};

struct Block {
  ggml_tensor *n1w, *n1b, *qw, *qb, *kvw, *kvb, *qnw, *qnb, *knw, *knb, *pw, *pb, *ls1, *n2w, *n2b, *f1w, *f1b, *f2w, *f2b, *ls2;
};
struct Rope { State cos, sin; };

class Engine {
 public:
  Engine(const Options& o, const std::atomic<bool>& cancel, const Progress& progress, Info* info, const Tap& tap)
      : o_(o), cancel_(cancel), progress_(progress), info_(*info), tap_(tap), file_(nullptr, fclose) {}

  std::vector<Pose> run(const std::vector<Rgb>& images);
  void with_gpu(const std::function<void(ggml_backend_t, ggml_backend_t)>& f) { g_log.start(); open_backends(); if (gpu_) f(gpu_.get(), cpu_.get()); }
  void check_gpu(int only, const std::function<void(const GpuCheck&)>& done) { g_log.start(); open_backends(); if (gpu_) gpu_check(gpu_.get(), cpu_.get(), only, done); }

 private:
  // --- setup
  void open_model();
  void open_backends();
  void load(const std::string& prefix);  // weights whose name starts with prefix, replacing the loaded ones
  ggml_tensor* w(const std::string& name, bool optional = false) {
    auto it = weights_.find(name);
    if (it == weights_.end()) { if (optional) return nullptr; fail("the model lacks " + name); }
    return it->second;
  }
  Block block(const std::string& p) {
    auto g = [&](const char* n, bool opt = false) { return w(p + n, opt); };
    return {g(".norm1.weight"), g(".norm1.bias"), g(".q.weight"), g(".q.bias", true), g(".kv.weight"), g(".kv.bias", true),
            g(".q_norm.weight", true), g(".q_norm.bias", true), g(".k_norm.weight", true), g(".k_norm.bias", true),
            g(".proj.weight"), g(".proj.bias"), g(".ls1"), g(".norm2.weight"), g(".norm2.bias"),
            g(".fc1.weight"), g(".fc1.bias"), g(".fc2.weight"), g(".fc2.bias"), g(".ls2")};
  }
  State state(ggml_type type, int64_t a, int64_t b, int64_t c = 1);
  Rope rope(const std::string& periods, int prefix, int gh, int gw);

  // --- graphs: begin(), build with c_, end() runs it
  void begin();
  void write(ggml_tensor* value, ggml_tensor* target) { ggml_build_forward_expand(graph_, ggml_cpy(c_, value, target)); }
  void end();
  void tap(const std::string& name, ggml_tensor* t, std::vector<int64_t> shape);        // inside a graph
  void tap_state(const std::string& name, ggml_tensor* t, std::vector<int64_t> shape);  // a State
  void check() { if (cancel_) throw Cancelled{}; }
  void step(const char* stage, double work) { done_ += work; if (progress_) progress_(stage, std::min(1.0, done_ / total_)); }

  // --- layers
  ggml_tensor* rows(ggml_tensor* t, int64_t first, int64_t n) { return ggml_view_2d(c_, t, t->ne[0], n, t->nb[1], first * t->nb[1]); }
  ggml_tensor* norm(ggml_tensor* x, ggml_tensor* wt, ggml_tensor* b) { return ggml_add(c_, ggml_mul(c_, ggml_norm(c_, x, 1e-5f), wt), b); }
  ggml_tensor* linear(ggml_tensor* x, ggml_tensor* wt, ggml_tensor* b) { auto* y = ggml_mul_mat(c_, wt, x); return b ? ggml_add(c_, y, b) : y; }
  ggml_tensor* rotate(ggml_tensor* t, const Rope& r);
  // q, k, v: head size, tokens, heads, batch. exact: its scores are large, no fp16 or int8.
  ggml_tensor* attend(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, bool exact) {
    const float scale = 1.f / std::sqrt((float)q->ne[0]);
#ifdef LOOPMAP_ATTENTION_TEST
    if (auto* t = test_attention(c_, q, k, v, scale, exact, where_)) return t;
#endif
    ggml_tensor* a = ggml_flash_attn_ext(c_, q, k, v, nullptr, scale, 0.f, 0.f);
    if (exact) ggml_set_name(a, "large scores");  // looked for in flash_attn_mali.cpp
    return a;
  }
  ggml_tensor* finish(const Block& b, ggml_tensor* x, ggml_tensor* attended, const std::string& name);
  void self_block(const Block& b, ggml_tensor* x, int64_t first, int64_t n, int64_t batch, const Rope* r, const std::string& name, bool exact = false);
  void token_block(const Block& b, ggml_tensor* x, ggml_tensor* query, const std::string& name, bool exact = false);

  void between(const Block& b, ggml_tensor* x, ggml_tensor* query, const std::string& name, int layer, const std::function<void()>& again);
  void encode(const std::vector<Rgb>& images);
  void trunk_pass(int pass, bool last);
  std::vector<Pose> head();

  const Options& o_;
  const std::atomic<bool>& cancel_;
  const Progress& progress_;
  Info& info_;
  const Tap& tap_;
  Gguf gguf_;
  Ctx meta_;
  File file_;
  Backend gpu_, cpu_;
  ggml_threadpool_t pool_ = nullptr;
  void (*pool_free_)(ggml_threadpool_t) = nullptr;
  ggml_backend_buffer_type_t repack_ = nullptr;
  Sched sched_;
  std::vector<uint8_t> graph_mem_;
  Ctx graph_ctx_;
  ggml_context* c_ = nullptr;
  ggml_cgraph* graph_ = nullptr;
  std::vector<std::tuple<std::string, ggml_tensor*, std::vector<int64_t>>> taps_;
  Ctx weight_ctx_;
  std::vector<Buf> weight_bufs_;
  std::map<std::string, ggml_tensor*> weights_;
  Rope rope_;
  State x0_, x_, before_, after_, k_, v_;
  int64_t F_ = 0, P_ = 0, T_ = 0;
  int gh_ = 0, gw_ = 0;
  double done_ = 0, total_ = 1;
  std::string where_;  // layer of the trunk, for messages
  int ahead_most_ = 0, ahead_ = 0;  // graphs that need not be, and that were not waited for
  double ahead_work_ = 0;
  void finish_ahead() { if (ahead_) ggml_backend_sched_synchronize(sched_.get()); ahead_ = 0; ahead_work_ = 0; }
  static double work(ggml_cgraph* g) {  // multiplications of matmuls and attention
    double n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
      const ggml_tensor *t = ggml_graph_node(g, i), *a = t->src[0], *b = t->src[1];
      if (t->op == GGML_OP_MUL_MAT) n += (double)a->ne[0] * a->ne[1] * ggml_nrows(b);
      if (t->op == GGML_OP_FLASH_ATTN_EXT) n += (double)ggml_nrows(a) * b->ne[1] * 2 * a->ne[0];
    }
    return n;
  }
  std::set<int> exact_;  // layers of the trunk whose scores turned out too large for fp16 or int8
  State save_;

 public:
  ~Engine() {
    sched_.reset();
    cpu_.reset();
    if (pool_ && pool_free_) pool_free_(pool_);
  }
};

void Engine::open_model() {
  ggml_context* m = nullptr;
  gguf_.reset(gguf_init_from_file(o_.model.c_str(), {true, &m}));
  if (!gguf_) bad_input("cannot read the model " + o_.model);
  meta_.reset(m);
  auto str = [&](const char* k) { auto i = gguf_find_key(gguf_.get(), k); return i < 0 || gguf_get_kv_type(gguf_.get(), i) != GGUF_TYPE_STRING ? std::string() : gguf_get_val_str(gguf_.get(), i); };
  if (str("general.architecture") != "loopmap-poses") bad_input("not a LoopMap poses model: " + o_.model);
  auto v = gguf_find_key(gguf_.get(), "loopmap.format");
  if (v < 0 || gguf_get_kv_type(gguf_.get(), v) != GGUF_TYPE_UINT32 || gguf_get_val_u32(gguf_.get(), v) != 1) bad_input("unknown model format");
  info_.weight_type = str("loopmap.weight_type");
  file_.reset(fopen(o_.model.c_str(), "rb"));
  if (!file_) bad_input("cannot open the model");
  // A truncated copy must not run.
  uint64_t need = 0;
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf_.get()); ++i)
    need = std::max<uint64_t>(need, gguf_get_data_offset(gguf_.get()) + gguf_get_tensor_offset(gguf_.get(), i) + gguf_get_tensor_size(gguf_.get(), i));
  if (fseeko(file_.get(), 0, SEEK_END) || (uint64_t)ftello(file_.get()) < need) bad_input("the model file is incomplete");
}

void Engine::open_backends() {
  const double t0 = now();
  const char* variant = "";
  ggml_backend_reg_t reg = cpu_reg(&variant);
  ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
  cpu_.reset(ggml_backend_dev_init(dev, nullptr));
  if (!cpu_) fail("cannot start ggml's CPU backend");
  info_.cpu = variant;
  info_.threads = o_.threads > 0 ? o_.threads : default_threads();
  auto proc = [&](const char* n) { return ggml_backend_reg_get_proc_address(reg, n); };
  if (auto f = (ggml_backend_set_n_threads_t)proc("ggml_backend_set_n_threads")) f(cpu_.get(), info_.threads);
  if (auto f = (ggml_backend_set_abort_callback_t)proc("ggml_backend_set_abort_callback"))
    f(cpu_.get(), [](void* d) { return ((const std::atomic<bool>*)d)->load(std::memory_order_relaxed); }, (void*)&cancel_);
  auto pool_new = (ggml_threadpool_t(*)(ggml_threadpool_params*))proc("ggml_threadpool_new");
  auto pool_set = (void (*)(ggml_backend_t, ggml_threadpool_t))proc("ggml_backend_cpu_set_threadpool");
  pool_free_ = (void (*)(ggml_threadpool_t))proc("ggml_threadpool_free");
  if (pool_new && pool_set && pool_free_) {
    auto p = ggml_threadpool_params_default(info_.threads);
    if ((pool_ = pool_new(&p))) pool_set(cpu_.get(), pool_);
  }
  if (o_.gpu) {
#if defined(LOOPMAP_METAL)
    gpu_.reset(ggml_backend_metal_init());
#else
    std::string why = "the library was built without " + o_.backend;
#ifdef LOOPMAP_OPENCL
    if (o_.backend == "opencl") {
      why.clear();
      // Compiled GPU programs are kept only in the folder the caller names.
      if (!o_.adreno.empty()) setenv("GGML_OPENCL_ADRENO", o_.adreno.c_str(), 1);
      if (!o_.mali_mm.empty()) setenv("GGML_OPENCL_MALI_MM", o_.mali_mm.c_str(), 1);
      if (!o_.mali_fa.empty()) setenv("GGML_OPENCL_MALI_FA", o_.mali_fa.c_str(), 1);
      if (o_.mali_fuse >= 0) setenv("GGML_OPENCL_MALI_FUSE", o_.mali_fuse ? "1" : "0", 1);
      setenv("GGML_OPENCL_KERNEL_CACHE_DIR", o_.gpu_cache.empty() ? "off" : o_.gpu_cache.c_str(), 1);
      if (auto r = open_opencl(&why) ? ggml_backend_opencl_reg() : nullptr) {
        if (ggml_backend_reg_dev_count(r) > 0) gpu_.reset(ggml_backend_dev_init(ggml_backend_reg_dev_get(r, 0), nullptr));
        else why = g_log.last();
      }
    }
#endif
#ifdef LOOPMAP_VULKAN
    if (o_.backend == "vulkan") {
      why.clear();
      if (o_.gpu_cache.empty()) unsetenv("GGML_VK_CACHE_DIR");
      else {
        for (size_t p = 1; (p = o_.gpu_cache.find('/', p)) != std::string::npos; ++p) mkdir(o_.gpu_cache.substr(0, p).c_str(), 0700);
        mkdir(o_.gpu_cache.c_str(), 0700);
        setenv("GGML_VK_CACHE_DIR", o_.gpu_cache.c_str(), 1);
      }
      // Without these ggml multiplies in fp16, and the 4-bit weights with activations rounded to 8 bits, where the GPU can do it.
      for (const char* v : {"GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_DOT2"})
        if (o_.vk_fast) unsetenv(v); else setenv(v, "1", 1);
      if (auto r = open_vulkan(&why) ? ggml_backend_vk_reg() : nullptr) {
        if (ggml_backend_reg_dev_count(r) > 0) gpu_.reset(ggml_backend_dev_init(ggml_backend_reg_dev_get(r, 0), nullptr));
        else why = "no Vulkan GPU with 16-bit storage";
      } else if (why.empty()) why = g_log.last();
    }
#endif
    if (!gpu_ && o_.must_have_gpu) fail("no usable GPU (" + why + ")");
    if (!gpu_ && !why.empty()) info_.note = "no usable GPU (" + why + "), ran on the CPU";
#endif
    if (!gpu_ && info_.note.empty()) info_.note = "no usable GPU, ran on the CPU";
  }
  info_.device = gpu_ ? ggml_backend_dev_description(ggml_backend_get_device(gpu_.get())) : "CPU";
#ifdef LOOPMAP_METAL
  info_.backend = gpu_ ? "Metal" : "CPU";
#else
  info_.backend = !gpu_ ? "CPU" : o_.backend == "vulkan" ? "Vulkan" : "OpenCL";
#endif
#ifdef LOOPMAP_OPENCL
  if (info_.backend == "OpenCL" && *ggml_backend_opencl_mali_form(gpu_.get(), 0)) {
    info_.mali_mm = ggml_backend_opencl_mali_form(gpu_.get(), 0);
    info_.mali_fa = ggml_backend_opencl_mali_form(gpu_.get(), 1);
    ahead_most_ = 8;
  }
  if (info_.backend == "OpenCL" && o_.gpu_ahead >= 0) ahead_most_ = o_.gpu_ahead;
#endif
  if (!gpu_ && o_.repack)
    if (auto f = (ggml_backend_dev_get_extra_bufts_t)proc("ggml_backend_dev_get_extra_bufts")) repack_ = f(dev)[0];
  ggml_backend_t b[2] = {gpu_ ? gpu_.get() : cpu_.get(), cpu_.get()};
  sched_.reset(ggml_backend_sched_new(b, nullptr, gpu_ ? 2 : 1, 512, false, false));
  if (!sched_) fail("cannot create ggml's scheduler");
  // OpenCL compiles its programs at the first allocation: do it here, so that it is not hidden elsewhere.
  if (gpu_) Buf(ggml_backend_alloc_buffer(gpu_.get(), 1));
  if (gpu_ && (o_.gpu_check > 0 || (o_.gpu_check < 0 && (info_.device.find("Adreno") == std::string::npos || info_.backend == "Vulkan" || !info_.mali_mm.empty()) && info_.device.find("Apple") == std::string::npos))) {
    const double t1 = now();
    double worst = 0, over = 0, limit = kGpuLimit; std::string name; int n = 0, cpu = 0;  // over: relative to the limit
    for (auto& c : gpu_check(gpu_.get(), cpu_.get())) {
      check();
      if (!c.on_gpu) { ++cpu; continue; }
      ++n;
      if (!(c.relative / c.limit <= over)) { over = c.relative / c.limit; worst = c.relative; limit = c.limit; name = c.name; }
    }
    char b[200];
    snprintf(b, sizeof b, "%d operations in %.1f s, largest relative error %.1e (%s%s), %d left to the CPU", n, now() - t1, worst, name.c_str(), limit > kGpuLimit ? (", limit " + std::to_string(limit).substr(0, 6)).c_str() : "", cpu);
    info_.check = b;
#ifdef LOOPMAP_OPENCL
    if (!info_.mali_fa.empty()) {
      info_.mali_fa = ggml_backend_opencl_mali_form(gpu_.get(), 1);  // it may have been replaced
      ggml_backend_opencl_mali_largest_score(gpu_.get());            // that of the check does not count
    }
#endif
    if (!(over <= 1)) fail("wrong results in the check: " + info_.check);
  }
  info_.start_s = now() - t0;
  graph_mem_.resize(ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false));
}

State Engine::state(ggml_type type, int64_t a, int64_t b, int64_t c) {
  State s;
  s.ctx.reset(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}));
  s.t = ggml_new_tensor_3d(s.ctx.get(), type, a, b, c);
  s.buf.reset(ggml_backend_alloc_ctx_tensors(s.ctx.get(), gpu_ ? gpu_.get() : cpu_.get()));
  if (!s.buf) fail("out of memory (" + std::to_string(ggml_nbytes(s.t) >> 20) + " MB)");
  return s;
}

void Engine::load(const std::string& prefix) {
  const double t0 = now();
  finish_ahead();  // they use the old weights
  weights_.clear(); weight_bufs_.clear(); weight_ctx_.reset();
  weight_ctx_.reset(ggml_init({ggml_tensor_overhead() * (size_t)(gguf_get_n_tensors(gguf_.get()) * 2 + 4), nullptr, true}));
  ggml_backend_buffer_type_t plain = ggml_backend_get_default_buffer_type(gpu_ ? gpu_.get() : cpu_.get());
  std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor*>> groups;
  Buf probe;
  if (repack_) probe.reset(ggml_backend_buft_alloc_buffer(repack_, 0));
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf_.get()); ++i) {
    const char* name = gguf_get_tensor_name(gguf_.get(), i);
    if (strncmp(name, prefix.c_str(), prefix.size())) continue;
    ggml_tensor* t = ggml_dup_tensor(weight_ctx_.get(), ggml_get_tensor(meta_.get(), name));
    ggml_set_name(t, name);
    bool fast = false;
    if (probe && ggml_is_quantized(t->type)) {  // does the fast layout exist for this type and shape?
      Ctx tmp(ggml_init({ggml_tensor_overhead() * 4, nullptr, true}));
      ggml_tensor* op = ggml_mul_mat(tmp.get(), t, ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F32, t->ne[0], 512));
      t->buffer = probe.get();
      fast = ggml_backend_dev_supports_op(ggml_backend_get_device(cpu_.get()), op);
      t->buffer = nullptr;
    }
    groups[fast ? repack_ : plain].push_back(t);
    weights_[name] = t;
  }
  std::vector<uint8_t> tmp;
  // A driver may limit a single allocation: then the weights go to several buffers.
  std::vector<std::pair<ggml_backend_buffer_type_t, std::vector<ggml_tensor*>>> parts;
  for (auto& [buft, ts] : groups) {
    const size_t align = ggml_backend_buft_get_alignment(buft), most = ggml_backend_buft_get_max_size(buft);
    size_t size = 0;
    parts.emplace_back(buft, std::vector<ggml_tensor*>());
    for (auto* t : ts) {
      const size_t n = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
      if (size && size + n > most - align) { parts.emplace_back(buft, std::vector<ggml_tensor*>()); size = 0; }
      parts.back().second.push_back(t);
      size += n;
    }
  }
  for (auto& [buft, ts] : parts) {
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (auto* t : ts) size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    Buf buf(ggml_backend_buft_alloc_buffer(buft, size + align));
    if (!buf) fail("out of memory for the weights (" + std::to_string(size >> 20) + " MB)");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_tallocr al = ggml_tallocr_new(buf.get());
    for (auto* t : ts) {
      check();
      if (ggml_tallocr_alloc(&al, t) != GGML_STATUS_SUCCESS) fail("cannot place the weights");
      const size_t n = ggml_nbytes(t);
      tmp.resize(n);
      const auto off = gguf_get_data_offset(gguf_.get()) + gguf_get_tensor_offset(gguf_.get(), gguf_find_tensor(gguf_.get(), t->name));
      if (fseeko(file_.get(), (off_t)off, SEEK_SET) || fread(tmp.data(), 1, n, file_.get()) != n) fail("cannot read the model");
      ggml_backend_tensor_set(t, tmp.data(), 0, n);
    }
    weight_bufs_.push_back(std::move(buf));
  }
  info_.load_s += now() - t0;
}

Rope Engine::rope(const std::string& periods, int prefix, int gh, int gw) {
  ggml_tensor* p = w(periods);
  std::vector<float> per(p->ne[0]);
  ggml_backend_tensor_get(p, per.data(), 0, ggml_nbytes(p));
  const int64_t D = 64, H = D / 2, Q = D / 4, n = prefix + gh * gw;
  std::vector<float> cs(D * n, 1.f), sn(D * n, 0.f);  // prefix tokens: cos 1, sin 0 = not rotated
  const double m = std::max(gh, gw);
  for (int y = 0; y < gh; ++y)
    for (int x = 0; x < gw; ++x)
      for (int64_t i = 0; i < H; ++i) {
        const double c = 2 * ((i < Q ? y : x) + 0.5) / m - 1, a = 2 * M_PI * c / per[i % Q];
        float *pc = &cs[(prefix + y * gw + x) * D], *ps = &sn[(prefix + y * gw + x) * D];
        pc[i] = pc[i + H] = (float)std::cos(a);
        ps[i] = (float)-std::sin(a);  // the first half gets minus the second half
        ps[i + H] = (float)std::sin(a);
      }
  Rope r{state(GGML_TYPE_F32, D, 1, n), state(GGML_TYPE_F32, D, 1, n)};
  ggml_backend_tensor_set(r.cos.t, cs.data(), 0, ggml_nbytes(r.cos.t));
  ggml_backend_tensor_set(r.sin.t, sn.data(), 0, ggml_nbytes(r.sin.t));
  return r;
}

void Engine::begin() {
  check();
  taps_.clear();
  graph_ctx_.reset(ggml_init({graph_mem_.size(), graph_mem_.data(), true}));
  c_ = graph_ctx_.get();
  graph_ = ggml_new_graph_custom(c_, 512, false);
}

void Engine::end() {
  ggml_backend_sched_reset(sched_.get());
  if (!ggml_backend_sched_alloc_graph(sched_.get(), graph_)) fail("out of memory for a graph");
  // Mali: the next graph is prepared while the GPU works. It has one queue, in order: a later graph may use the same memory, and reading
  // a result back waits for everything before it. How much may be waiting is limited by its work, so that cancelling stays fast.
  ahead_work_ += work(graph_);
  const bool wait = ++ahead_ >= ahead_most_ || ahead_work_ >= kAheadWork || !taps_.empty();
  const auto s = ggml_backend_sched_graph_compute_async(sched_.get(), graph_);
  if (wait) finish_ahead();
  check();
  if (s != GGML_STATUS_SUCCESS) fail(std::string("ggml: ") + ggml_status_to_string(s));
  for (auto& [name, t, shape] : taps_) tap_state(name, t, shape);
}

void Engine::tap(const std::string& name, ggml_tensor* t, std::vector<int64_t> shape) {
  if (!tap_ || name.empty()) return;
  t = ggml_cont(c_, t);
  ggml_set_output(t);
  ggml_build_forward_expand(graph_, t);
  taps_.emplace_back(name, t, std::move(shape));
}

void Engine::tap_state(const std::string& name, ggml_tensor* t, std::vector<int64_t> shape) {
  if (!tap_) return;
  std::vector<float> v(ggml_nelements(t));
  ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
  tap_(name, shape, v);
}

ggml_tensor* Engine::rotate(ggml_tensor* t, const Rope& r) {  // t: 64, heads, tokens, batch
  const int64_t H = t->ne[0] / 2;
  auto half = [&](int64_t i) { return ggml_view_4d(c_, t, H, t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], i * H * t->nb[0]); };
  ggml_tensor* swapped = ggml_concat(c_, half(1), half(0), 0);
  return ggml_add(c_, ggml_mul(c_, t, r.cos.t), ggml_mul(c_, swapped, r.sin.t));
}

// Projection, residual, MLP. x and attended: width, tokens.
ggml_tensor* Engine::finish(const Block& b, ggml_tensor* x, ggml_tensor* a, const std::string& name) {
  if (!name.empty()) tap(name + ".attn", a, {a->ne[1], a->ne[0]});
  x = ggml_add(c_, x, ggml_mul(c_, linear(a, b.pw, b.pb), b.ls1));
  if (!name.empty()) tap(name + ".mid", x, {x->ne[1], x->ne[0]});
  ggml_tensor* m = ggml_gelu_erf(c_, linear(norm(x, b.n2w, b.n2b), b.f1w, b.f1b));
  return ggml_add(c_, x, ggml_mul(c_, linear(m, b.f2w, b.f2b), b.ls2));
}

// One whole block on `batch` separate sequences of n tokens, in place, as one graph.
void Engine::self_block(const Block& b, ggml_tensor* state, int64_t first, int64_t n, int64_t batch, const Rope* r, const std::string& name, bool exact) {
  begin();
  const int64_t W = state->ne[0], heads = 16, D = W / heads, N = n * batch;
  ggml_tensor* x = rows(state, first, N);
  ggml_tensor* h = norm(x, b.n1w, b.n1b);
  if (!name.empty()) tap(name + ".norm1", h, {N, W});
  ggml_tensor *q = linear(h, b.qw, b.qb), *kv = linear(h, b.kvw, b.kvb);
  if (!name.empty()) { tap(name + ".q_lin", q, {N, W}); tap(name + ".kv_lin", kv, {N, 2 * W}); }
  q = ggml_reshape_4d(c_, q, D, heads, n, batch);
  auto part = [&](int i) { return ggml_view_4d(c_, kv, D, heads, n, batch, D * kv->nb[0], kv->nb[1], n * kv->nb[1], i * W * kv->nb[0]); };
  ggml_tensor *k = part(0), *v = part(1);
  if (b.qnw) { q = norm(q, b.qnw, b.qnb); k = norm(k, b.knw, b.knb); }
  if (r) { q = rotate(q, *r); k = rotate(k, *r); }
  q = ggml_permute(c_, q, 0, 2, 1, 3); k = ggml_permute(c_, k, 0, 2, 1, 3); v = ggml_permute(c_, v, 0, 2, 1, 3);
  if (!name.empty()) { tap(name + ".q", q, {batch, heads, n, D}); tap(name + ".k", k, {batch, heads, n, D}); }
  ggml_tensor* a = attend(q, k, v, exact);
  write(finish(b, x, ggml_reshape_2d(c_, a, W, N), name), x);
  end();
}

// One block on a single long sequence x. Its result goes to `query`: x itself, or the tokens whose
// result is needed. Long sequences run in pieces: first all keys and values, then the queries.
// exact: its attention scores are large, forms of the attention with fp16 or int8 scores must not be used (mali_fa).
void Engine::token_block(const Block& b, ggml_tensor* x, ggml_tensor* query, const std::string& name, bool exact) {
  const int64_t W = x->ne[0], N = x->ne[1], heads = 16, D = W / heads;
  if (N <= o_.chunk && query == x) return self_block(b, x, 0, N, 1, nullptr, name, exact);
  const ggml_type kt = o_.kv_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
  if (!k_.t || k_.t->ne[0] != D || k_.t->ne[2] != N) { k_.reset(); v_.reset(); k_ = state(kt, D, heads, N); v_ = state(kt, D, heads, N); }
  for (int64_t s = 0; s < N; s += o_.chunk) {
    begin();
    const int64_t n = std::min<int64_t>(o_.chunk, N - s);
    ggml_tensor* kv = linear(norm(rows(x, s, n), b.n1w, b.n1b), b.kvw, b.kvb);
    auto part = [&](int i) { return ggml_view_3d(c_, kv, D, heads, n, D * kv->nb[0], kv->nb[1], i * W * kv->nb[0]); };
    auto put = [&](State& t) { return ggml_view_3d(c_, t.t, D, heads, n, t.t->nb[1], t.t->nb[2], s * t.t->nb[2]); };
    ggml_tensor* k = part(0);
    if (b.knw) k = norm(k, b.knw, b.knb);
    write(k, put(k_));
    write(part(1), put(v_));
    end();
  }
  for (int64_t s = 0; s < query->ne[1]; s += o_.chunk) {
    begin();
    const int64_t n = std::min<int64_t>(o_.chunk, query->ne[1] - s);
    ggml_tensor* y = rows(query, s, n);
    ggml_tensor* q = ggml_reshape_3d(c_, linear(norm(y, b.n1w, b.n1b), b.qw, b.qb), D, heads, n);
    if (b.qnw) q = norm(q, b.qnw, b.qnb);
    ggml_tensor* a = attend(ggml_permute(c_, q, 0, 2, 1, 3), ggml_permute(c_, k_.t, 0, 2, 1, 3), ggml_permute(c_, v_.t, 0, 2, 1, 3), exact);
    write(finish(b, y, ggml_reshape_2d(c_, a, W, n), ""), y);
    end();
  }
}

// Attention between images. Where it is computed in fp16 or int8 its largest score is looked at. If that is too large, the layer is
// computed once more in float32, and also in the next pass. again: brings query (which the block overwrote) back.
void Engine::between(const Block& b, ggml_tensor* x, ggml_tensor* query, const std::string& name, int layer, const std::function<void()>& again) {
  const bool exact = layer == kLargeScores || exact_.count(layer);
  token_block(b, x, query, name, exact);
#ifdef LOOPMAP_OPENCL
  if (exact || info_.mali_fa.empty() || info_.mali_fa == "ff" || x->ne[1] <= kShortList) return;
  finish_ahead();
  const float score = ggml_backend_opencl_mali_largest_score(gpu_.get());
  const char* most = getenv("LOOPMAP_LARGEST_SCORE");  // tests
  if (score <= (most ? atof(most) : kLargestScore)) { info_.largest_score = std::max(info_.largest_score, (double)score); return; }
  exact_.insert(layer);
  info_.exact_layers += (info_.exact_layers.empty() ? "" : " ") + std::to_string(layer);
  again();
  token_block(b, x, query, name, true);
#else
  (void)again;
#endif
}

void Engine::encode(const std::vector<Rgb>& images) {
  load("enc.");
  const double t0 = now();
  static const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
  const int64_t Te = kEncPrefix + P_, per = std::max<int64_t>(1, o_.chunk / Te);
  Rope r = rope("enc.periods", kEncPrefix, gh_, gw_);
  std::vector<float> prefix(C * kEncPrefix), px;
  ggml_backend_tensor_get(w("enc.cls"), prefix.data(), 0, C * 4);
  ggml_backend_tensor_get(w("enc.storage"), prefix.data() + C, 0, C * 4 * 4);
  std::vector<Block> blocks;
  for (int i = 0; i < kLayers; ++i) blocks.push_back(block("enc." + std::to_string(i)));
  State x = state(GGML_TYPE_F32, C, Te * std::min(per, F_)), patches = state(GGML_TYPE_F32, 768, P_ * std::min(per, F_));
  for (int64_t f = 0; f < F_; f += per) {
    const int64_t B = std::min(per, F_ - f);
    px.resize(768 * P_ * B);
    float* d = px.data();
    for (int64_t b = 0; b < B; ++b)
      for (int64_t p = 0; p < P_; ++p)
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < 16; ++y)
            for (int xx = 0; xx < 16; ++xx) {
              const Rgb& im = images[f + b];
              *d++ = (im.px[((p / gw_ * 16 + y) * (size_t)im.w + p % gw_ * 16 + xx) * 3 + c] / 255.f - mean[c]) / sd[c];
            }
    ggml_backend_tensor_set(patches.t, px.data(), 0, px.size() * 4);
    for (int64_t b = 0; b < B; ++b) ggml_backend_tensor_set(x.t, prefix.data(), b * Te * C * 4, prefix.size() * 4);
    auto body = [&](ggml_tensor* t, int64_t T, int64_t skip, int64_t at) { return ggml_view_3d(c_, t, C, P_, B, t->nb[1], T * t->nb[1], (at * T + skip) * t->nb[1]); };
    begin();
    ggml_tensor* e = linear(rows(patches.t, 0, P_ * B), w("enc.patch.weight"), w("enc.patch.bias"));
    if (B == F_) tap("03_patch_embed", e, {B, P_, C});
    write(ggml_reshape_3d(c_, e, C, P_, B), body(x.t, Te, kEncPrefix, 0));
    end();
    for (int i = 0; i < kLayers; ++i) {
      char n[32]; snprintf(n, sizeof n, "10_enc_%02d", i);
      self_block(blocks[i], x.t, 0, Te, B, &r, tap_ && i == 0 && B == F_ ? n : "");
      if (tap_ && B == F_) tap_state(n, x.t, {F_, Te, C});
      step("encoder", B * Te);
    }
    begin();
    write(norm(ggml_cont(c_, body(x.t, Te, kEncPrefix, 0)), w("enc.norm.weight"), w("enc.norm.bias")), body(x0_.t, T_, kSpecial, f));
    end();
  }
  info_.encoder_s = now() - t0;
}

void Engine::trunk_pass(int pass, bool last) {
  const std::string pre = "p" + std::to_string(pass) + "_";
  const int64_t N = F_ * T_, S = kSpecial * F_;
  auto special = [&] { return ggml_view_3d(c_, x_.t, C, kSpecial, F_, x_.t->nb[1], T_ * x_.t->nb[1], 0); };
  auto gather = [&](State& to) { begin(); write(ggml_cont(c_, special()), ggml_reshape_3d(c_, to.t, C, kSpecial, F_)); end(); };
  if (pass > 1) {
    for (int64_t s = 0; s < N; s += o_.chunk) {
      begin();
      const int64_t n = std::min<int64_t>(o_.chunk, N - s);
      ggml_tensor* z = rows(x_.t, s, n);
      write(linear(ggml_concat(c_, rows(x0_.t, s, n), z, 0), w("trunk.fusion.weight"), w("trunk.fusion.bias")), z);
      end();
    }
    tap_state(pre + "fused", x_.t, {1, F_, T_, C});
  }
  if (last) x0_.reset();
  const int64_t per = std::max<int64_t>(1, o_.chunk / T_);
  for (int i = 0; i < kLayers; ++i) {
    const std::string l = "trunk." + std::to_string(i);
    char n[32]; snprintf(n, sizeof n, "%02d", i);
    where_ = pre + n;
    const bool detail = tap_ && pass == 1 && F_ <= per;
    const Block fb = block(l + ".frame"), ib = block(l + ".inter");
    for (int64_t f = 0; f < F_; f += per)
      self_block(fb, x_.t, f * T_, T_, std::min(per, F_ - f), &rope_, detail && i == 0 ? pre + n + "a_frame" : "");
    tap_state(pre + n + "a_frame", x_.t, {F_, T_, C});
    step("trunk", N);
    if (i == 2 || i == 6 || i == 9 || i == 14 || i == 20) {
      gather(after_);
      between(ib, after_.t, after_.t, detail && i == 2 ? pre + n + "b_register" : "", i, [&] { gather(after_); });
      tap_state(pre + n + "b_register", after_.t, {F_, kSpecial, C});
      begin();
      write(ggml_reshape_3d(c_, after_.t, C, kSpecial, F_), special());
      end();
      step("trunk", S);
    } else if (last && i == kLayers - 1) {  // only the special tokens are needed
      gather(before_);
      gather(after_);
      between(ib, x_.t, after_.t, "", i, [&] { gather(after_); });
      step("trunk", N * (1 + N / 6144.0));
    } else {
      const auto copy = [&](State& from, State& to) { begin(); write(from.t, to.t); end(); };
      const bool watched = !info_.mali_fa.empty() && info_.mali_fa != "ff" && N > kShortList && i != kLargeScores && !exact_.count(i);
      if (watched && !save_.t) save_ = state(GGML_TYPE_F32, C, N);
      if (watched) copy(x_, save_);
      between(ib, x_.t, x_.t, detail && i == 0 && N <= o_.chunk ? pre + n + "b_global" : "", i, [&] { copy(save_, x_); });
      tap_state(pre + n + "b_global", x_.t, {F_, T_, C});
      step("trunk", N * (1 + N / 6144.0));
    }
  }
}

std::vector<Pose> Engine::head() {
  load("head.");
  const double t0 = now();
  const int64_t S = kSpecial * F_, W = 2 * C;
  State h = state(GGML_TYPE_F32, W, S);
  begin();
  ggml_tensor* in = ggml_concat(c_, before_.t, after_.t, 0);
  tap("20_head_in", in, {1, F_, kSpecial, W});
  write(norm(in, w("head.token_norm.weight"), w("head.token_norm.bias")), h.t);
  end();
  before_.reset(); after_.reset();
  tap_state("21_head_norm", h.t, {1, S, W});
  for (int i = 0; i < 4; ++i) {
    token_block(block("head." + std::to_string(i)), h.t, h.t, "");
    tap_state("22_head_block_" + std::to_string(i), h.t, {1, S, W});
    step("head", 4 * S);
  }
  State out = state(GGML_TYPE_F32, 9, F_);
  begin();
  ggml_tensor* cam = ggml_cont(c_, ggml_view_2d(c_, h.t, W, F_, kSpecial * h.t->nb[1], 0));
  cam = norm(cam, w("head.trunk_norm.weight"), w("head.trunk_norm.bias"));
  tap("23_head_trunk_norm", cam, {1, F_, W});
  write(linear(ggml_gelu_erf(c_, linear(cam, w("head.branch1.weight"), w("head.branch1.bias"))), w("head.branch2.weight"), w("head.branch2.bias")), out.t);
  end();
  std::vector<float> raw(9 * F_);
  ggml_backend_tensor_get(out.t, raw.data(), 0, raw.size() * 4);
  if (tap_) tap_("24_head_raw", {1, F_, 9}, raw);
  // World-to-camera of every image, then relative to the first: Ti * T0^-1.
  std::vector<Pose> r(F_);
  for (int64_t f = 0; f < F_; ++f) {
    const float* v = &raw[9 * f];
    for (int i = 0; i < 9; ++i) if (!std::isfinite(v[i])) fail("the network gave a value that is not finite");
    const double a = v[3], b = v[4], c = v[5], d = v[6], n = a * a + b * b + c * c + d * d;
    if (!(n > 0)) fail("the network gave a zero rotation");
    const double s = 2 / n;
    const double R[9] = {1 - s * (b * b + c * c), s * (a * b - c * d), s * (a * c + b * d), s * (a * b + c * d), 1 - s * (a * a + c * c), s * (b * c - a * d),
                         s * (a * c - b * d), s * (b * c + a * d), 1 - s * (a * a + b * b)};
    std::copy(R, R + 9, r[f].r);
    std::copy(v, v + 3, r[f].t);
  }
  const Pose o = r[0];
  for (auto& p : r) {
    Pose q;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) { q.r[3 * i + j] = 0; for (int k = 0; k < 3; ++k) q.r[3 * i + j] += p.r[3 * i + k] * o.r[3 * j + k]; }
    for (int i = 0; i < 3; ++i) { q.t[i] = p.t[i]; for (int k = 0; k < 3; ++k) q.t[i] -= q.r[3 * i + k] * o.t[k]; }
    p = q;
  }
  r[0] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}};
  info_.head_s = now() - t0;
  return r;
}

std::vector<Pose> Engine::run(const std::vector<Rgb>& images) {
  if (images.empty()) bad_input("no images");
  const int W = images[0].w, H = images[0].h;
  for (auto& i : images) if (i.w != W || i.h != H || i.px.size() != (size_t)W * H * 3) bad_input("images differ in size");
  if (W % 16 || H % 16 || !W || !H) bad_input("image size is not a multiple of 16");
  if (o_.passes < 1 || o_.passes > 32) bad_input("passes must be 1 to 32");
  if (o_.chunk < 64) bad_input("chunk must be at least 64");
  gw_ = W / 16; gh_ = H / 16; P_ = gw_ * gh_; T_ = kSpecial + P_; F_ = (int64_t)images.size();
  const double N = F_ * T_;
  total_ = kLayers * F_ * (double)(kEncPrefix + P_) + o_.passes * (kLayers * N + 19 * N * (1 + N / 6144.0) + 5.0 * kSpecial * F_) + 16.0 * kSpecial * F_;
  g_log.start();
  open_model();
  open_backends();
  x0_ = state(GGML_TYPE_F32, C, F_ * T_);
  encode(images);
  load("trunk.");
  const double t0 = now();
  std::vector<float> cam(2 * C), reg(32 * C), sp(kSpecial * C);
  ggml_backend_tensor_get(w("trunk.camera_token"), cam.data(), 0, cam.size() * 4);
  ggml_backend_tensor_get(w("trunk.register_token"), reg.data(), 0, reg.size() * 4);
  for (int64_t f = 0; f < F_; ++f) {
    const int k = f ? 1 : 0;
    std::copy_n(&cam[k * C], C, sp.data());
    std::copy_n(&reg[k * 16 * C], 16 * C, &sp[C]);
    ggml_backend_tensor_set(x0_.t, sp.data(), f * T_ * C * 4, sp.size() * 4);
  }
  tap_state("11_x0", x0_.t, {1, F_, T_, C});
  rope_ = rope("trunk.periods", kSpecial, gh_, gw_);
  before_ = state(GGML_TYPE_F32, C, kSpecial * F_);
  after_ = state(GGML_TYPE_F32, C, kSpecial * F_);
  if (o_.passes == 1) x_ = std::move(x0_);
  else {
    x_ = state(GGML_TYPE_F32, C, F_ * T_);
    ggml_backend_tensor_copy(x0_.t, x_.t);
  }
  for (int p = 1; p <= o_.passes; ++p) trunk_pass(p, p == o_.passes);
  finish_ahead();
  save_.reset();
  x_.reset(); k_.reset(); v_.reset(); rope_ = {};
  info_.trunk_s = now() - t0;
  return head();
}
}  // namespace

// GPU programs since the start of the process: time, compiled, from the cache
static void build_stats(const std::string& backend, double* s, int* compiled, int* cached) {
  *s = 0; *compiled = *cached = 0;
#ifdef LOOPMAP_OPENCL
  if (backend == "opencl") ggml_backend_opencl_build_stats(s, compiled, cached);
#endif
#ifdef LOOPMAP_VULKAN
  if (backend == "vulkan") ggml_backend_vk_build_stats(s, compiled, cached);
#endif
  (void)backend;
}

static std::vector<Pose> run_once(const std::vector<Rgb>& images, const Options& o, const std::atomic<bool>& cancel, const Progress& progress, Info* info, const Tap& tap) {
  double s0, s1; int n0, n1, c0, c1;
  build_stats(o.backend, &s0, &n0, &c0);
  auto poses = Engine(o, cancel, progress, info, tap).run(images);
  build_stats(o.backend, &s1, &n1, &c1);
  if (o.gpu) { info->compile_s = s1 - s0; info->compiled = n1 - n0; info->cached = c1 - c0; }
  return poses;
}

std::vector<Pose> run(const std::vector<Rgb>& images, const Options& o, const std::atomic<bool>& cancel, const Progress& progress, Info* info, const Tap& tap) {
  Info local;
  if (!info) info = &local;
  if (!o.gpu) return run_once(images, o, cancel, progress, info, tap);
  // Anything that goes wrong with the GPU: start again, with the other interface or on the CPU. A driver that failed is not
  // trusted again in this process.
  static std::mutex mu;
  static std::map<std::string, std::string> broken;
  std::string all;
  for (const std::string backend : o.backend == "auto" ? std::vector<std::string>{"opencl", "vulkan"} : std::vector<std::string>{o.backend}) {
    std::string why;
    { std::lock_guard<std::mutex> l(mu); why = broken[backend]; }
    if (why.empty()) {
      Options g = o;
      g.backend = backend;
      g.must_have_gpu = o.backend == "auto" && backend == "opencl";
      *info = Info{};
      try {
        auto poses = run_once(images, g, cancel, progress, info, tap);
        // "no usable GPU" is no error, the CPU did it; with auto that happens only after the last interface
        if (!all.empty()) info->note = "without " + all + (info->note.empty() ? "" : "; " + info->note);
        return poses;
      } catch (const InputError&) {
        throw;
      } catch (const std::exception& e) {
        // Cancelling also ends the CPU's part of the GPU check, which then fails. That says nothing about the GPU.
        if (cancel) throw Cancelled{};
        why = e.what();
        const std::string log = g_log.first_error();
        if (!log.empty() && log.find(why) == std::string::npos) why += "; " + log;
        std::lock_guard<std::mutex> l(mu);
        broken[backend] = why;
      }
    }
    all += (all.empty() ? "" : "; ") + backend + " (" + why.substr(0, 600) + ")";
  }
  Options c = o;
  c.gpu = false;
  *info = Info{};
  auto poses = run_once(images, c, cancel, progress, info, tap);
  info->note = "the GPU failed: " + all + ", ran on the CPU";
  return poses;
}

std::string probe(const Options& o) {
  std::string out = "\"cpu_threads\": " + std::to_string(default_threads()), info = gpu_info();
  if (!info.empty()) out += ", \"opencl\": {" + info + "}";
  if (!(info = vulkan_info()).empty()) out += ", \"vulkan\": {" + info + "}";
  out += ", \"backend\": \"" + o.backend + "\"";
  auto text = [](std::string v) { std::string r; for (char c : v) { if (c == '"' || c == '\\') r += '\\'; if ((unsigned char)c >= 32) r += c; } return "\"" + r + "\""; };
  std::string rows, error;
  Info i;
  bool ok = true;
  try {
    const std::atomic<bool> cancel{false};
    Options g = o;
    g.gpu = true; g.gpu_check = 0;
    Engine(g, cancel, nullptr, &i, nullptr).check_gpu(-1, [&](const GpuCheck& r) {
      char b[200];
      const bool good = !r.on_gpu || r.relative <= r.limit;
      ok &= good;
      snprintf(b, sizeof b, "%s{\"operation\": \"%s\", \"on_gpu\": %s, \"relative\": %.2e, \"largest\": %.2e, \"ok\": %s}", rows.empty() ? "" : ", ", r.name.c_str(), r.on_gpu ? "true" : "false",
               std::isfinite(r.relative) ? r.relative : 1e30, std::isfinite(r.largest) ? r.largest : 1e30, good ? "true" : "false");
      rows += b;
    });
  } catch (const std::exception& e) { error = std::string(e.what()) + "; " + g_log.last(); }  // the operations before it stay in the list
  out += ", \"device\": " + text(i.device) + ", \"start_seconds\": " + std::to_string(i.start_s);
  if (!i.note.empty()) out += ", \"note\": " + text(i.note);
  out += ", \"limit\": " + std::to_string(kGpuLimit) + ", \"check\": [" + rows + "], \"passed\": " + (ok && error.empty() && !rows.empty() ? "true" : "false");
  if (!error.empty()) out += ", \"error\": " + text(error);
  return out;
}

GpuCheck probe_one(const Options& o, int operation, std::string* device) {
  const std::atomic<bool> cancel{false};
  Options g = o;
  g.gpu = true; g.gpu_check = 0;
  Info i;
  GpuCheck r{"", 0, 0, false};
  Engine(g, cancel, nullptr, &i, nullptr).check_gpu(operation, [&](const GpuCheck& c) { r = c; });
  *device = i.device;
  if (!i.note.empty()) fail(i.note);
  return r;
}

void with_gpu(const Options& o, const std::function<void(ggml_backend*, ggml_backend*)>& f) {
  const std::atomic<bool> cancel{false};
  Options g = o;
  g.gpu = true; g.gpu_check = 0;
  Info i;
  Engine(g, cancel, nullptr, &i, nullptr).with_gpu(f);
}

int default_threads() {
#ifdef __linux__
  // Leave out clearly slower cores: ggml waits for the slowest thread at every step.
  std::vector<long> f;
  for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) {
    long v = 0;
    if (FILE* p = fopen(("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq").c_str(), "r")) { if (fscanf(p, "%ld", &v) != 1) v = 0; fclose(p); }
    if (v > 0) f.push_back(v);
  }
  if (!f.empty()) {
    const long top = *std::max_element(f.begin(), f.end());
    return std::max(1, (int)std::count_if(f.begin(), f.end(), [&](long v) { return v >= 0.7 * top; }));
  }
#endif
  return std::max(1, (int)std::thread::hardware_concurrency() - 2);
}
}  // namespace lm
