// Tests on the Mac: the Mali kernel "block" (kernels/flash_attn_block.cl) with the same arithmetic on the CPU, fast enough for whole
// sets of images. LOOPMAP_ATTENTION=ii (int8) or pp (fp16) replaces the attention for more than LOOPMAP_ATTENTION_SHORT (2048)
// keys, except where the engine wants it exact. The largest score of every operation goes to stderr at the end: "score <layer> <value>".
#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

namespace lm {
namespace {
using half = float16_t;
struct Op { std::string label; float scale; int mode; std::atomic<int> peak{0}; };  // mode 0 float32, 1 fp16, 2 int8
struct All : std::deque<Op> { ~All() { for (auto& o : *this) fprintf(stderr, "score %s %.2f\n", o.label.c_str(), o.peak / 64.0); } } g_ops;

struct In { const char* p; size_t row; bool f16; };
void get(const In& t, int64_t i, float* out) {
  if (t.f16) { const half* h = (const half*)(t.p + i * t.row); for (int e = 0; e < 64; ++e) out[e] = h[e]; }
  else memcpy(out, t.p + i * t.row, 256);
}
float to_int8(const float* x, int64_t n, int8_t* out) {
  float m = 0;
  for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  const float id = m > 0 ? 127.f / m : 0;
  for (int64_t i = 0; i < n; ++i) out[i] = (int8_t)std::rint(x[i] * id);
  return m / 127.f;
}

void part(Op& op, In q, In k, In v, int64_t q0, int64_t q1, int64_t nk, char* o, size_t o_row) {
  const int64_t nq = q1 - q0, nk64 = (nk + 63) / 64 * 64, blocks = nk64 / 64;
  float x[64];
  std::vector<float> qf(nq * 64), kf, vf, fq(nq), fk, fv;
  std::vector<int8_t> q8, k8, v8;
  std::vector<half> kh, vh;
  for (int64_t i = 0; i < nq; ++i) get(q, q0 + i, &qf[i * 64]);
  if (op.mode == 2) {
    q8.resize(nq * 64); k8.resize(nk64 * 64); fk.resize(nk64); v8.resize(nk64 * 64); fv.resize(blocks);
    for (int64_t i = 0; i < nq; ++i) fq[i] = to_int8(&qf[i * 64], 64, &q8[i * 64]) * op.scale;
    for (int64_t i = 0; i < nk; ++i) { get(k, i, x); fk[i] = to_int8(x, 64, &k8[i * 64]); }
    std::vector<float> b(4096); std::vector<int8_t> c(4096);
    for (int64_t a = 0; a < blocks; ++a) {
      for (int j = 0; j < 64; ++j) get(v, std::min(a * 64 + j, nk - 1), &b[j * 64]);
      fv[a] = to_int8(b.data(), 4096, c.data());
      for (int j = 0; j < 64; ++j) for (int e = 0; e < 64; ++e) v8[a * 4096 + (j / 4) * 256 + e * 4 + j % 4] = c[j * 64 + e];  // 4 keys next to each other
    }
  } else if (op.mode == 1) {
    kh.resize(nk64 * 64); vh.resize(nk64 * 64);
    for (int64_t i = 0; i < nk64; ++i) {
      get(k, std::min(i, nk - 1), x); for (int e = 0; e < 64; ++e) kh[i / 8 * 512 + e * 8 + i % 8] = (half)x[e];  // 8 keys next to each other
      get(v, std::min(i, nk - 1), x); for (int e = 0; e < 64; ++e) vh[i * 64 + e] = (half)x[e];
    }
  } else {
    kf.resize(nk64 * 64); vf.resize(nk64 * 64);
    for (int64_t i = 0; i < nk; ++i) { get(k, i, &kf[i * 64]); get(v, i, &vf[i * 64]); }
  }
  float top = 0;
  for (int64_t r = 0; r < nq; ++r) {
    float acc[64] = {}, s[64], m = -3e38f, l = 0;
    half qh[64];
    for (int e = 0; e < 64; ++e) qh[e] = (half)qf[r * 64 + e];
    for (int64_t a = 0; a < blocks; ++a) {
      const int64_t n = std::min<int64_t>(64, nk - a * 64);
      if (op.mode == 2) {
        const int8_t* y = &q8[r * 64];
        for (int j = 0; j < n; ++j) {
          const int8_t* z = &k8[(a * 64 + j) * 64];
          int32x4_t t = vdupq_n_s32(0);
          for (int e = 0; e < 64; e += 16) t = vdotq_s32(t, vld1q_s8(y + e), vld1q_s8(z + e));
          s[j] = (half)((float)vaddvq_s32(t) * (fk[a * 64 + j] * fq[r]));
        }
      } else if (op.mode == 1) {
        for (int j = 0; j < 64; j += 8) {
          const half* z = &kh[(a * 64 + j) / 8 * 512];
          float32x4_t lo = vdupq_n_f32(0), hi = lo;
          for (int e = 0; e < 64; e += 16) {
            float16x8_t t = vdupq_n_f16(0);
            for (int g = e; g < e + 16; g += 4) {
              float16x8_t d = vmulq_n_f16(vld1q_f16(z + g * 8), qh[g]);
              for (int h = 1; h < 4; ++h) d = vaddq_f16(d, vmulq_n_f16(vld1q_f16(z + (g + h) * 8), qh[g + h]));
              t = vaddq_f16(t, d);
            }
            lo = vaddq_f32(lo, vcvt_f32_f16(vget_low_f16(t))); hi = vaddq_f32(hi, vcvt_f32_f16(vget_high_f16(t)));
          }
          float u[8]; vst1q_f32(u, vmulq_n_f32(lo, op.scale)); vst1q_f32(u + 4, vmulq_n_f32(hi, op.scale));
          for (int h = 0; h < 8; ++h) s[j + h] = (half)u[h];
        }
      } else {
        for (int j = 0; j < n; ++j) {
          float32x4_t t = vdupq_n_f32(0);
          for (int e = 0; e < 64; e += 4) t = vfmaq_f32(t, vld1q_f32(&qf[r * 64 + e]), vld1q_f32(&kf[(a * 64 + j) * 64 + e]));
          s[j] = vaddvq_f32(t) * op.scale;
        }
      }
      float mb = -3e38f, sum = 0;
      for (int j = 0; j < n; ++j) mb = std::max(mb, s[j]);
      const float m2 = std::max(m, mb), old = std::exp(std::max(m - m2, -100.f)), base = op.mode == 2 ? mb : m2, g = op.mode == 2 ? std::exp(std::max(mb - m2, -100.f)) : 1;
      float p[64] = {};
      for (int j = 0; j < n; ++j) sum += p[j] = std::exp(std::max(s[j] - base, -100.f));
      m = m2;
      l = l * old + sum * g;
      if (op.mode == 2) {
        int8_t w[64];
        for (int j = 0; j < 64; ++j) w[j] = (int8_t)std::rint(p[j] * 127.f);
        int32x4_t t[16];
        for (auto& e : t) e = vdupq_n_s32(0);
        for (int j = 0; j < 16; ++j) {
          int32_t w4; memcpy(&w4, w + j * 4, 4);
          const int8x16_t y = vreinterpretq_s8_s32(vdupq_n_s32(w4));
          for (int e = 0; e < 16; ++e) t[e] = vdotq_s32(t[e], vld1q_s8(&v8[a * 4096 + j * 256 + e * 16]), y);
        }
        const float gg = g * (fv[a] * (1.f / 127.f));
        for (int e = 0; e < 16; ++e) vst1q_f32(acc + e * 4, vaddq_f32(vmulq_n_f32(vld1q_f32(acc + e * 4), old), vmulq_n_f32(vcvtq_f32_s32(t[e]), gg)));
      } else if (op.mode == 1) {
        float16x8_t t[8];
        for (auto& e : t) e = vdupq_n_f16(0);
        for (int j = 0; j < 64; j += 4) {
          const half* z = &vh[(a * 64 + j) * 64];
          for (int e = 0; e < 8; ++e) {
            float16x8_t d = vmulq_n_f16(vld1q_f16(z + e * 8), (half)p[j]);
            for (int h = 1; h < 4; ++h) d = vaddq_f16(d, vmulq_n_f16(vld1q_f16(z + h * 64 + e * 8), (half)p[j + h]));
            t[e] = vaddq_f16(t[e], d);
          }
        }
        for (int e = 0; e < 8; ++e) {
          vst1q_f32(acc + e * 8, vaddq_f32(vmulq_n_f32(vld1q_f32(acc + e * 8), old), vcvt_f32_f16(vget_low_f16(t[e]))));
          vst1q_f32(acc + e * 8 + 4, vaddq_f32(vmulq_n_f32(vld1q_f32(acc + e * 8 + 4), old), vcvt_f32_f16(vget_high_f16(t[e]))));
        }
      } else {
        for (float& e : acc) e *= old;
        for (int j = 0; j < n; ++j) for (int e = 0; e < 64; e += 4) vst1q_f32(acc + e, vfmaq_n_f32(vld1q_f32(acc + e), vld1q_f32(&vf[(a * 64 + j) * 64 + e]), p[j]));
      }
    }
    top = std::max(top, m);
    float* to = (float*)(o + (q0 + r) * o_row);
    for (int e = 0; e < 64; ++e) to[e] = acc[e] * (1.f / l);
  }
  const int t = (int)(top * 64);
  for (int old = op.peak; old < t && !op.peak.compare_exchange_weak(old, t);) {}
}

void compute(ggml_tensor* dst, int ith, int nth, void* user) {
  const ggml_tensor *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
  const int64_t nq = q->ne[1], heads = q->ne[2], batch = q->ne[3], step = 64, parts = (nq + step - 1) / step;
  for (int64_t u = ith; u < parts * heads * batch; u += nth) {
    const int64_t c = u % parts, h = u / parts % heads, b = u / parts / heads;
    auto in = [&](const ggml_tensor* t) { return In{(const char*)t->data + h * t->nb[2] + b * t->nb[3], t->nb[1], t->type == GGML_TYPE_F16}; };
    part(*(Op*)user, in(q), in(k), in(v), c * step, std::min(nq, (c + 1) * step), k->ne[1], (char*)dst->data + h * dst->nb[1] + b * dst->nb[3], dst->nb[2]);
  }
}
}  // namespace

// nullptr: the usual attention
ggml_tensor* test_attention(ggml_context* c, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale, bool exact, const std::string& label) {
  static const char* form = getenv("LOOPMAP_ATTENTION");
  static const char* few = getenv("LOOPMAP_ATTENTION_SHORT");
  if (!form || q->ne[0] != 64 || k->ne[1] <= (few ? atoi(few) : 2048)) return nullptr;
  Op& op = g_ops.emplace_back();
  op.label = label; op.scale = scale; op.mode = exact ? 0 : !strcmp(form, "ii") ? 2 : !strcmp(form, "pp") ? 1 : 0;
  ggml_tensor* a[3] = {q, k, v};
  return ggml_custom_4d(c, GGML_TYPE_F32, 64, q->ne[2], q->ne[1], q->ne[3], a, 3, compute, GGML_N_TASKS_MAX, &op);
}

// Is it the same arithmetic? One operation on the same numbers, here and on the (emulated) GPU: how far apart are the two, and how far is
// each from exact arithmetic?  stage_test equal
int equal_to_gpu(ggml_backend_t gpu, ggml_backend_t cpu) {
  using Vec = std::vector<float>;
  auto rel = [](const Vec& a, const Vec& b) { double d = 0, r = 0; for (size_t i = 0; i < a.size(); ++i) { d += (a[i] - b[i]) * (double)(a[i] - b[i]); r += (double)b[i] * b[i]; } return std::sqrt(d / r); };
  std::mt19937 rng(7);
  auto numbers = [&](int64_t n, float mean, float sd) { std::normal_distribution<float> d(mean, sd); Vec v(n); for (float& x : v) x = d(rng); return v; };
  int bad = 0;
  auto run = [&](ggml_backend_t be, std::vector<std::pair<ggml_type, std::vector<int64_t>>> in, const std::vector<Vec>& data, bool f32, const std::function<ggml_tensor*(ggml_context*, std::vector<ggml_tensor*>&)>& op) {
    ggml_context* c = ggml_init({1 << 20, nullptr, true});
    std::vector<ggml_tensor*> t;
    for (auto& [ty, ne] : in) t.push_back(ggml_new_tensor(c, f32 ? GGML_TYPE_F32 : ty, (int)ne.size(), ne.data()));
    ggml_tensor* r = op(c, t);
    ggml_cgraph* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, r);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
    for (size_t i = 0; i < t.size(); ++i) {
      const ggml_type ty = in[i].first;
      const int64_t w = in[i].second[0];
      std::vector<uint8_t> q(ggml_row_size(ty, (int64_t)data[i].size()));
      ggml_quantize_chunk(ty, data[i].data(), q.data(), 0, (int64_t)data[i].size() / w, w, nullptr);
      Vec back(data[i].size());
      if (f32) { if (ty == GGML_TYPE_F32) back = data[i]; else if (ty == GGML_TYPE_F16) ggml_fp16_to_fp32_row((ggml_fp16_t*)q.data(), back.data(), back.size()); else ggml_get_type_traits(ty)->to_float(q.data(), back.data(), back.size()); }
      ggml_backend_tensor_set(t[i], f32 ? (void*)back.data() : q.data(), 0, ggml_nbytes(t[i]));
    }
    ggml_backend_graph_compute(be, g);
    Vec out(ggml_nelements(r));
    ggml_backend_tensor_get(r, out.data(), 0, out.size() * 4);
    ggml_backend_buffer_free(b); ggml_free(c);
    return out;
  };
  auto show = [&](const char* name, const Vec& mine, const Vec& theirs, const Vec& exact, bool fp16 = false) {
    const double a = rel(mine, theirs), b = rel(mine, exact), c = rel(theirs, exact);
    // The same rounding, not just as much of it. In fp16 that cannot be: the compiler, also the phone's, may choose the order of a sum. There only
    // the size of the error can be compared.
    const bool ok = fp16 ? c < 2 * b && b < 2 * c : a < 0.1 * c;
    bad += !ok;
    printf("%s %-46s %s; apart %.1e; from exact: CPU version %.2e, GPU %.2e\n", !ok ? "FAIL" : "ok  ", name, fp16 ? "error of similar size" : "the same", a, b, c);
  };
  {
    const auto op = [](ggml_context* c, std::vector<ggml_tensor*>& t) { return ggml_mul_mat(c, t[0], t[1]); };
    const std::vector<std::pair<ggml_type, std::vector<int64_t>>> in = {{GGML_TYPE_Q4_0, {1024, 1024}}, {GGML_TYPE_F32, {1024, 256}}};
    const std::vector<Vec> d = {numbers(1024 * 1024, 0, .05f), numbers(1024 * 256, 0, 1)};
    show("matmul q4_0", run(cpu, in, d, false, op), run(gpu, in, d, false, op), run(cpu, in, d, true, op));
  }
  const char* form = getenv("LOOPMAP_ATTENTION");
  for (float mean : {0.f, 1.f}) for (int64_t keys : {2254, 8050}) {
    const std::vector<std::pair<ggml_type, std::vector<int64_t>>> in = {{GGML_TYPE_F32, {64, 16, 130}}, {GGML_TYPE_F16, {64, 16, keys}}, {GGML_TYPE_F16, {64, 16, keys}}};
    const std::vector<Vec> d = {numbers(64 * 16 * 130, 0, 1.5f), numbers(64 * 16 * keys, 0, 1.5f), numbers(64 * 16 * keys, mean, 1)};
    auto p = [](ggml_context* c, ggml_tensor* t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    const auto usual = [&](ggml_context* c, std::vector<ggml_tensor*>& t) { return ggml_flash_attn_ext(c, p(c, t[0]), p(c, t[1]), p(c, t[2]), nullptr, .125f, 0, 0); };
    const auto mine = [&](ggml_context* c, std::vector<ggml_tensor*>& t) { return test_attention(c, p(c, t[0]), p(c, t[1]), p(c, t[2]), .125f, false, "test"); };
    const std::string name = std::string("attention ") + form + ", " + std::to_string(keys) + " keys, values " + (mean ? "around 1" : "around 0");
    show(name.c_str(), run(cpu, in, d, false, mine), run(gpu, in, d, false, usual), run(cpu, in, d, true, usual), !strcmp(form, "pp"));
  }
  return bad;
}
}  // namespace lm
