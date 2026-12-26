#include "gpu_check.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

#include "ggml.h"
#ifdef LOOPMAP_OPENCL
#include "ggml-opencl.h"
#endif

namespace lm {
namespace {
struct Input { ggml_type type; std::vector<int64_t> ne; double size; };  // random values of about this size
struct Case { const char* name; std::vector<Input> in; std::function<ggml_tensor*(ggml_context*, std::vector<ggml_tensor*>&)> op; };
using Ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buf = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

// Runs a case on one backend. exact: all inputs as float32, with the values the original type holds.
bool run(const Case& c, ggml_backend_t be, bool exact, std::vector<float>& out, double* seconds = nullptr) {
  Ctx ctx(ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true}), ggml_free);
  std::vector<ggml_tensor*> in;
  for (auto& i : c.in) in.push_back(ggml_new_tensor(ctx.get(), exact ? GGML_TYPE_F32 : i.type, (int)i.ne.size(), i.ne.data()));
  ggml_tensor* r = c.op(ctx.get(), in);
  ggml_cgraph* g = ggml_new_graph(ctx.get());
  ggml_build_forward_expand(g, r);
  for (int i = 0; i < ggml_graph_n_nodes(g); ++i) if (!ggml_backend_supports_op(be, ggml_graph_node(g, i))) return false;
  Buf buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be), ggml_backend_buffer_free);
  if (!buf) throw std::runtime_error("out of memory in the GPU check");
  std::mt19937 rng(1);
  for (size_t k = 0; k < in.size(); ++k) {
    std::normal_distribution<float> d(0, (float)c.in[k].size);
    std::vector<float> v(ggml_nelements(in[k]));
    for (float& x : v) x = d(rng);
    const ggml_type t = c.in[k].type;
    if (t != GGML_TYPE_F32) {
      std::vector<uint8_t> q(ggml_row_size(t, (int64_t)v.size()));
      const int64_t w = c.in[k].ne[0];
      ggml_quantize_chunk(t, v.data(), q.data(), 0, (int64_t)v.size() / w, w, nullptr);
      if (!exact) { ggml_backend_tensor_set(in[k], q.data(), 0, q.size()); continue; }
      if (t == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t*)q.data(), v.data(), (int64_t)v.size());
      else ggml_get_type_traits(t)->to_float(q.data(), v.data(), (int64_t)v.size());
    }
    ggml_backend_tensor_set(in[k], v.data(), 0, v.size() * 4);
  }
  if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("the GPU check could not run");
  if (seconds) {
    *seconds = 1e9;
    for (int i = 0; i < 3; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("the GPU check could not run");
      ggml_backend_synchronize(be);
      *seconds = std::min(*seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  }
  out.resize(ggml_nelements(r));
  if (r->type == GGML_TYPE_F16) {
    std::vector<ggml_fp16_t> h(out.size());
    ggml_backend_tensor_get(r, h.data(), 0, h.size() * 2);
    ggml_fp16_to_fp32_row(h.data(), out.data(), (int64_t)out.size());
  } else ggml_backend_tensor_get(r, out.data(), 0, out.size() * 4);
  return true;
}
double difference(const std::vector<float>& a, const std::vector<float>& b, double* largest = nullptr) {
  double d2 = 0, r2 = 0, mx = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs((double)a[i] - b[i]);
    if (!std::isfinite(a[i])) { d2 = mx = INFINITY; break; }
    d2 += d * d; r2 += (double)b[i] * b[i]; mx = std::max(mx, d);
  }
  if (largest) *largest = mx;
  return r2 > 0 ? std::sqrt(d2 / r2) : INFINITY;
}
// The forms the OpenCL code uses on a Mali, "" on any other GPU.
struct Forms { std::string matmul, attention; };
Forms forms_of(ggml_backend_t gpu) {
#ifdef LOOPMAP_OPENCL
  if (!strcmp(ggml_backend_name(gpu), "OpenCL")) return {ggml_backend_opencl_mali_form(gpu, 0), ggml_backend_opencl_mali_form(gpu, 1)};
#endif
  (void)gpu;
  return {};
}
bool between_images(const Case& c) {  // the attention that may be in fp16 or int8
  const char* e = getenv("GGML_OPENCL_MALI_FA_SHORT");
  return !strncmp(c.name, "attention", 9) && c.in[0].ne[0] == 64 && c.in[1].ne[2] > (e ? atoi(e) : 2048);
}
// What rounding queries and keys (scores) and weights and values (sums) to int8 costs, as in kernels/flash_attn_block.cl but computed in
// float32, for the first head and at most 256 queries: the result, and its error against exact arithmetic.
struct Int8 { double error = 0; std::vector<float> out; };
const Int8& int8_scheme(const Case& c) {
  static std::map<std::string, Int8> known;  // it takes a second or two on a phone
  Int8& result = known[c.name];
  if (result.error > 0) return result;
  const int64_t D = c.in[0].ne[0], H = c.in[0].ne[1], Nq = c.in[0].ne[2], Nk = c.in[1].ne[2];
  std::vector<float> x[3];
  std::mt19937 rng(1);
  for (int i = 0; i < 3; ++i) {  // the numbers of run()
    const int64_t n = i ? Nk : Nq;
    std::normal_distribution<float> d(0, (float)c.in[i].size);
    x[i].resize(D * n);
    for (int64_t r = 0; r < c.in[i].ne[3] * n; ++r) for (int64_t h = 0; h < H; ++h) for (int64_t e = 0; e < D; ++e) { const float v = d(rng); if (!h && r < n) x[i][r * D + e] = c.in[i].type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)) : v; }
  }
  auto round8 = [](const float* p, int64_t n, std::vector<float>& out) {
    float m = 0;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs(p[i]));
    out.resize(n);
    for (int64_t i = 0; i < n; ++i) out[i] = m > 0 ? std::rint(p[i] * (127 / m)) * (m / 127) : 0;
  };
  std::vector<float> q8, k8, v8, row;
  for (int i = 0; i < 2; ++i) for (int64_t r = 0; r < (i ? Nk : Nq); ++r) { round8(&x[i][r * D], D, row); (i ? k8 : q8).insert((i ? k8 : q8).end(), row.begin(), row.end()); }
  for (int64_t b = 0; b < Nk; b += 64) { round8(&x[2][b * D], std::min<int64_t>(64, Nk - b) * D, row); v8.insert(v8.end(), row.begin(), row.end()); }
  double d2 = 0, r2 = 0;
  const float f = 1 / std::sqrt((float)D);
  std::vector<float> s(Nk);
  for (int64_t r = 0; r < std::min<int64_t>(Nq, 256); ++r) {
    std::vector<double> o[2];
    for (int t = 0; t < 2; ++t) {
      const float *q = t ? &q8[r * D] : &x[0][r * D], *k = t ? k8.data() : x[1].data(), *v = t ? v8.data() : x[2].data();
      float m = -INFINITY;
      for (int64_t j = 0; j < Nk; ++j) { float a = 0; for (int64_t e = 0; e < D; ++e) a += q[e] * k[j * D + e]; m = std::max(m, s[j] = a * f); }
      o[t].assign(D, 0);
      double l = 0;
      for (int64_t b = 0; b < Nk; b += 64) {
        const int64_t e1 = std::min(b + 64, Nk);
        const float mb = *std::max_element(&s[b], &s[b] + (e1 - b)), g = std::exp(mb - m);
        for (int64_t j = b; j < e1; ++j) {
          const float p = std::exp(s[j] - mb), w = t ? std::rint(p * 127) / 127 : p;
          l += p * g;
          for (int64_t e = 0; e < D; ++e) o[t][e] += (double)w * g * v[j * D + e];
        }
      }
      for (double& y : o[t]) y /= l;
    }
    result.out.insert(result.out.end(), o[1].begin(), o[1].end());
    for (int64_t e = 0; e < D; ++e) { d2 += (o[1][e] - o[0][e]) * (o[1][e] - o[0][e]); r2 += o[0][e] * o[0][e]; }
  }
  result.error = std::sqrt(d2 / r2);
  return result;
}
// With int8 the error against exact arithmetic is large on random numbers and would hide a small fault. So the first head is also compared
// with the int8 result computed here: they must agree within kHalfLimit (the scores are kept in fp16).
double against_scheme(const Case& c, const std::vector<float>& got) {
  const auto& want = int8_scheme(c).out;
  std::vector<float> first;
  for (size_t r = 0; r < want.size() / 64; ++r) first.insert(first.end(), &got[r * c.in[0].ne[1] * 64], &got[r * c.in[0].ne[1] * 64] + 64);
  return difference(first, want);
}
double limit_of(const Case& c, const Forms& f, ggml_backend_t cpu, const std::vector<float>& exact) {
  if (c.in[0].type == GGML_TYPE_Q4_0 && f.matmul == "i8") {  // what the CPU's own 4-bit matmul, with tokens rounded to 8 bits, differs from exact arithmetic
    std::vector<float> v;
    run(c, cpu, false, v);
    return std::max(kGpuLimit, 1.25 * difference(v, exact));
  }
  if (between_images(c) && f.attention == "ii") return 1.25 * int8_scheme(c).error;
  if (between_images(c) && f.attention == "pp") return kHalfLimit;
  return kGpuLimit;
}
const std::vector<Case>& cases(size_t* regular) {
  const ggml_type F = GGML_TYPE_F32, H = GGML_TYPE_F16, Q = GGML_TYPE_Q4_0;
  using V = std::vector<ggml_tensor*>;
  auto mm = [](ggml_context* c, V& t) { return ggml_mul_mat(c, t[0], t[1]); };
  auto attention = [](ggml_context* c, V& t) {  // head size, heads, tokens, batch
    auto p = [&](ggml_tensor* x) { return ggml_permute(c, x, 0, 2, 1, 3); };
    return ggml_flash_attn_ext(c, p(t[0]), p(t[1]), p(t[2]), nullptr, 1.f / std::sqrt((float)t[0]->ne[0]), 0.f, 0.f);
  };
  static const std::vector<Case> all = {
      {"matmul q4_0, 1024 tokens", {{Q, {1024, 1024}, .05}, {F, {1024, 1024}, 1}}, mm},
      {"matmul q4_0, 161 tokens", {{Q, {1024, 4096}, .05}, {F, {1024, 161}, 1}}, mm},
      {"matmul q4_0, 7 tokens", {{Q, {4096, 1024}, .05}, {F, {4096, 7}, 1}}, mm},
      {"matmul q4_0, 1 token", {{Q, {1024, 2048}, .05}, {F, {1024, 1}, 1}}, mm},
      {"matmul f32, 100 tokens", {{F, {2048, 1024}, .05}, {F, {2048, 100}, 1}}, mm},
      {"matmul f32, 9 rows", {{F, {1024, 9}, .05}, {F, {1024, 4}, 1}}, mm},
      {"norm, residual stream", {{F, {1024, 300}, 3e4}}, [](ggml_context* c, V& t) { return ggml_norm(c, t[0], 1e-5f); }},
      {"norm of keys", {{F, {2048, 200}, 1}}, [](ggml_context* c, V& t) { return ggml_norm(c, ggml_view_3d(c, t[0], 64, 16, 200, 256, t[0]->nb[1], 0), 1e-5f); }},
      {"gelu", {{F, {4096, 100}, 3}}, [](ggml_context* c, V& t) { return ggml_gelu_erf(c, t[0]); }},
      // separately, or an error in the small terms drowns in the large residual stream
      {"scale and bias", {{F, {1024, 60}, 1}, {F, {1024}, 1}, {F, {1024}, 1}}, [](ggml_context* c, V& t) { return ggml_add(c, ggml_mul(c, t[0], t[1]), t[2]); }},
      {"norm, scale and bias together", {{F, {1024, 300}, 3e4}, {F, {1024}, 1}, {F, {1024}, 1}},  // one kernel with mali_fuse
       [](ggml_context* c, V& t) { return ggml_add(c, ggml_mul(c, ggml_norm(c, t[0], 1e-5f), t[1]), t[2]); }},
      {"add to the residual stream", {{F, {1024, 60}, 1e4}, {F, {1024, 60}, 1e4}}, [](ggml_context* c, V& t) { return ggml_add(c, t[0], t[1]); }},
      {"copy to the residual stream", {{F, {1024, 60}, 1e4}, {F, {1024, 60}, 0}}, [](ggml_context* c, V& t) { return ggml_cpy(c, t[0], t[1]); }},
      {"rotary position", {{F, {64, 16, 161, 3}, 1}, {F, {64, 1, 161}, 1}, {F, {64, 1, 161}, 1}},
       [](ggml_context* c, V& t) {
         auto half = [&](int64_t i) { return ggml_view_4d(c, t[0], 32, 16, 161, 3, t[0]->nb[1], t[0]->nb[2], t[0]->nb[3], i * 32 * t[0]->nb[0]); };
         return ggml_add(c, ggml_mul(c, t[0], t[1]), ggml_mul(c, ggml_concat(c, half(1), half(0), 0), t[2]));
       }},
      {"join rows", {{F, {1024, 70}, 1}, {F, {1024, 70}, 1}}, [](ggml_context* c, V& t) { return ggml_concat(c, t[0], t[1], 0); }},
      {"gather tokens", {{F, {1024, 161, 5}, 1}}, [](ggml_context* c, V& t) { return ggml_cont(c, ggml_view_3d(c, t[0], 1024, 17, 5, t[0]->nb[1], t[0]->nb[2], 0)); }},
      {"keys to fp16", {{F, {2048, 90}, 1}, {H, {64, 16, 90}, 0}},
       [](ggml_context* c, V& t) { return ggml_cpy(c, ggml_view_3d(c, t[0], 64, 16, 90, 256, t[0]->nb[1], 4096), t[1]); }},
      {"attention, 161 tokens, f32", {{F, {64, 16, 161, 3}, 1.5}, {F, {64, 16, 161, 3}, 1.5}, {F, {64, 16, 161, 3}, 1}}, attention},
      {"attention, sharp, f32", {{F, {64, 16, 85, 1}, 12}, {F, {64, 16, 85, 1}, 12}, {F, {64, 16, 85, 1}, 1}}, attention},
      {"attention, 2254 keys, fp16", {{F, {64, 16, 300, 1}, 1.5}, {H, {64, 16, 2254, 1}, 1.5}, {H, {64, 16, 2254, 1}, 1}}, attention},
      {"attention, 45 keys, fp16", {{F, {64, 16, 85, 1}, 1.5}, {H, {64, 16, 45, 1}, 1.5}, {H, {64, 16, 45, 1}, 1}}, attention},  // the short last tile
      {"attention, wide, f32", {{F, {128, 16, 68, 1}, 1.5}, {F, {128, 16, 68, 1}, 1.5}, {F, {128, 16, 68, 1}, 1}}, attention},
      {"attention, wide, fp16", {{F, {128, 16, 90, 1}, 1.5}, {H, {128, 16, 1100, 1}, 1.5}, {H, {128, 16, 1100, 1}, 1}}, attention},
      // only for diagnosis: from very short to as long as with 50 images
      {"attention, 4 x 4, f32", {{F, {64, 1, 4, 1}, 1.5}, {F, {64, 1, 4, 1}, 1.5}, {F, {64, 1, 4, 1}, 1}}, attention},
      {"attention, 64 x 64, f32", {{F, {64, 16, 64, 1}, 1.5}, {F, {64, 16, 64, 1}, 1.5}, {F, {64, 16, 64, 1}, 1}}, attention},
      {"attention, 64 x 64, fp16", {{F, {64, 16, 64, 1}, 1.5}, {H, {64, 16, 64, 1}, 1.5}, {H, {64, 16, 64, 1}, 1}}, attention},
      {"attention, 1024 x 1024, f32", {{F, {64, 16, 1024, 1}, 1.5}, {F, {64, 16, 1024, 1}, 1.5}, {F, {64, 16, 1024, 1}, 1}}, attention},
      {"attention, 1024 x 8050, fp16", {{F, {64, 16, 1024, 1}, 1.5}, {H, {64, 16, 8050, 1}, 1.5}, {H, {64, 16, 8050, 1}, 1}}, attention},
  };
  *regular = all.size() - 5;
  return all;
}
}  // namespace

std::vector<std::string> gpu_check_names(int* regular) {
  size_t n; std::vector<std::string> r;
  for (auto& c : cases(&n)) r.push_back(c.name);
  if (regular) *regular = (int)n;
  return r;
}

std::vector<GpuCheck> gpu_check(ggml_backend_t gpu, ggml_backend_t cpu, int only, const std::function<void(const GpuCheck&)>& done) {
  std::vector<GpuCheck> r;
  size_t regular;
  const auto& all = cases(&regular);
  for (size_t n = only < 0 ? 0 : (size_t)only; n < (only < 0 ? regular : std::min(all.size(), (size_t)only + 1)); ++n) {
    const Case& c = all[n];
    try {
    auto add = [&](GpuCheck g) { r.push_back(g); if (done) done(g); };
    std::vector<float> a, b;
    double seconds = 0;
    if (!run(c, gpu, false, a, only < 0 ? nullptr : &seconds)) { add({c.name, 0, 0, false}); continue; }
    if (!run(c, cpu, true, b)) throw std::runtime_error(std::string("the CPU cannot run ") + c.name);
    double mx;
    const double rel = difference(a, b, &mx);
    const Forms forms = forms_of(gpu);  // after the run: a form the driver does not allow was replaced by then
    const double limit = limit_of(c, forms, cpu, b);
    const double other = between_images(c) && forms.attention == "ii" ? against_scheme(c, a) : 0;
    if (other > kHalfLimit && rel <= limit) add({c.name, other, mx, true, seconds, kHalfLimit});
    else add({c.name, rel, mx, true, seconds, limit});
    } catch (const std::exception& e) { throw std::runtime_error(c.name + std::string(": ") + e.what()); }
  }
  return r;
}

void gpu_outputs(ggml_backend_t gpu, const std::string& file) {
  std::ofstream f(file, std::ios::binary);
  size_t regular;
  for (auto& c : cases(&regular)) {
    std::vector<float> v;
    if (run(c, gpu, false, v)) { f << c.name << "\n"; f.write((const char*)v.data(), (std::streamsize)(v.size() * 4)); }
  }
  if (!f) throw std::runtime_error("cannot write " + file);
}

}  // namespace lm
