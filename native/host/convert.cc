// LoopMap model.safetensors -> GGUF for the camera poses (no depth head).
//   convert <model.safetensors> <out.gguf> <f32|f16|q4_0|q4_k|q4_1>
// The matrices of the transformer blocks and of the camera head's first layer get the given type; all
// the rest stays float32 (about 12 MB). qkv is split into q and kv, its bias is multiplied by bias_mask.
// The result is a derivative of LoopMap: FAIR Noncommercial Research License.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "gguf.h"

struct Entry { std::vector<int64_t> shape; const float* data; int64_t n; };
static void fail(const std::string& m) { throw std::runtime_error(m); }

// Reads the header of a safetensors file: a flat JSON object of {"dtype","shape","data_offsets"}.
static std::map<std::string, Entry> read_safetensors(const char* path) {
  int fd = open(path, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st)) fail(std::string("cannot open ") + path);
  auto* base = (const char*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (base == MAP_FAILED || st.st_size < 8) fail("cannot map the model");
  uint64_t hl;
  memcpy(&hl, base, 8);
  if (hl > (uint64_t)st.st_size - 8) fail("bad header length");
  const char *p = base + 8, *end = p + hl, *data = end;
  const size_t data_size = st.st_size - 8 - hl;
  auto skip = [&] { while (p < end && strchr(" \n\r\t,:", *p)) ++p; };
  auto need = [&](char c) { skip(); if (p >= end || *p != c) fail("bad header"); ++p; };
  auto str = [&] { need('"'); std::string s; while (p < end && *p != '"') { if (*p == '\\') fail("escape in header"); s += *p++; } ++p; return s; };
  auto nums = [&] { std::vector<int64_t> v; need('['); for (skip(); p < end && *p != ']'; skip()) { char* e; v.push_back(strtoll(p, &e, 10)); if (e == p) fail("bad number"); p = e; } ++p; return v; };
  std::map<std::string, Entry> out;
  need('{');
  for (skip(); p < end && *p != '}'; skip()) {
    std::string name = str(), dtype;
    std::vector<int64_t> shape, off;
    need('{');
    for (skip(); p < end && *p != '}'; skip()) {
      std::string k = str();
      if (k == "shape") shape = nums();
      else if (k == "data_offsets") off = nums();
      else { std::string v = str(); if (k == "dtype") dtype = v; }
    }
    ++p;
    if (name == "__metadata__") continue;
    int64_t n = 1;
    for (auto s : shape) n *= s;
    if (dtype != "F32" || off.size() != 2 || off[1] - off[0] != n * 4 || off[0] < 0 || (size_t)off[1] > data_size) fail("unexpected tensor " + name);
    out[name] = {shape, (const float*)(data + off[0]), n};
  }
  return out;
}

int main(int argc, char** argv) try {
  if (argc != 4) { fprintf(stderr, "usage: %s <model.safetensors> <out.gguf> <f32|f16|q4_0|q4_k|q4_1>\n", argv[0]); return 2; }
  const std::map<std::string, ggml_type> types{{"f32", GGML_TYPE_F32}, {"f16", GGML_TYPE_F16}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_k", GGML_TYPE_Q4_K}, {"q4_1", GGML_TYPE_Q4_1}};
  if (!types.count(argv[3])) fail("unknown type");
  const ggml_type big = types.at(argv[3]);
  auto src = read_safetensors(argv[1]);
  std::map<std::string, bool> used;
  auto get = [&](const std::string& n, std::vector<int64_t> shape) -> const float* {
    auto it = src.find(n);
    if (it == src.end()) fail("missing " + n);
    if (it->second.shape != shape) fail("unexpected shape of " + n);
    used[n] = true;
    return it->second.data;
  };

  struct Out { std::string name; ggml_type type; int64_t ne0, ne1; const float* data; std::vector<float> own; };
  std::vector<Out> outs;
  auto add = [&](const std::string& name, const std::string& from, std::vector<int64_t> shape, int64_t ne0, int64_t ne1, ggml_type t = GGML_TYPE_F32) {
    outs.push_back({name, t, ne0, ne1, get(from, shape), {}});
  };
  auto linear = [&](const std::string& name, const std::string& from, int64_t o, int64_t i) {
    add(name + ".weight", from + ".weight", {o, i}, i, o, big);
    add(name + ".bias", from + ".bias", {o}, o, 1);
  };
  auto norm = [&](const std::string& name, const std::string& from, int64_t n) {
    add(name + ".weight", from + ".weight", {n}, n, 1);
    add(name + ".bias", from + ".bias", {n}, n, 1);
  };
  auto block = [&](const std::string& name, const std::string& from, int64_t w, bool qk_norm) {
    norm(name + ".norm1", from + ".norm1", w);
    const float* qkv = get(from + ".attn.qkv.weight", {3 * w, w});
    outs.push_back({name + ".q.weight", big, w, w, qkv, {}});
    outs.push_back({name + ".kv.weight", big, w, 2 * w, qkv + w * w, {}});
    const float *b = get(from + ".attn.qkv.bias", {3 * w}), *m = get(from + ".attn.qkv.bias_mask", {3 * w});
    std::vector<float> mb(3 * w);
    bool any = false;
    for (int64_t i = 0; i < 3 * w; ++i) {
      if (m[i] != 0.f && m[i] != 1.f) fail("bias_mask is not 0 or 1 in " + from);
      mb[i] = b[i] * m[i];
      any |= mb[i] != 0.f;
    }
    if (any) {
      outs.push_back({name + ".q.bias", GGML_TYPE_F32, w, 1, nullptr, std::vector<float>(mb.begin(), mb.begin() + w)});
      outs.push_back({name + ".kv.bias", GGML_TYPE_F32, 2 * w, 1, nullptr, std::vector<float>(mb.begin() + w, mb.end())});
    }
    if (qk_norm) { norm(name + ".q_norm", from + ".attn.q_norm", 64); norm(name + ".k_norm", from + ".attn.k_norm", 64); }
    linear(name + ".proj", from + ".attn.proj", w, w);
    add(name + ".ls1", from + ".ls1.gamma", {w}, w, 1);
    norm(name + ".norm2", from + ".norm2", w);
    linear(name + ".fc1", from + ".mlp.fc1", 4 * w, w);
    linear(name + ".fc2", from + ".mlp.fc2", w, 4 * w);
    add(name + ".ls2", from + ".ls2.gamma", {w}, w, 1);
  };
  const std::string e = "image_encoder.patch_embed.";
  add("enc.patch.weight", e + "patch_embed.proj.weight", {1024, 3, 16, 16}, 768, 1024);
  add("enc.patch.bias", e + "patch_embed.proj.bias", {1024}, 1024, 1);
  add("enc.cls", e + "cls_token", {1, 1, 1024}, 1024, 1);
  add("enc.storage", e + "storage_tokens", {1, 4, 1024}, 1024, 4);
  add("enc.periods", e + "rope_embed.periods", {16}, 16, 1);
  for (int i = 0; i < 24; ++i) block("enc." + std::to_string(i), e + "blocks." + std::to_string(i), 1024, false);
  norm("enc.norm", e + "norm", 1024);
  add("trunk.camera_token", "camera_token", {1, 2, 1, 1024}, 1024, 2);
  add("trunk.register_token", "register_token", {1, 2, 16, 1024}, 1024, 32);
  add("trunk.fusion.weight", "token_fusion.weight", {1024, 2048}, 2048, 1024);
  add("trunk.fusion.bias", "token_fusion.bias", {1024}, 1024, 1);
  add("trunk.periods", "aggregator.rope_embed.periods", {16}, 16, 1);
  for (int i = 0; i < 24; ++i) {
    block("trunk." + std::to_string(i) + ".frame", "aggregator.frame_blocks." + std::to_string(i), 1024, true);
    block("trunk." + std::to_string(i) + ".inter", "aggregator.inter_frame_blocks." + std::to_string(i), 1024, true);
  }
  norm("head.token_norm", "camera_head.token_norm", 2048);
  for (int i = 0; i < 4; ++i) block("head." + std::to_string(i), "camera_head.trunk." + std::to_string(i), 2048, false);
  norm("head.trunk_norm", "camera_head.trunk_norm", 2048);
  linear("head.branch1", "camera_head.camera_branch.0", 1024, 2048);
  add("head.branch2.weight", "camera_head.camera_branch.2.weight", {9, 1024}, 1024, 9);
  add("head.branch2.bias", "camera_head.camera_branch.2.bias", {9}, 9, 1);
  for (auto& [n, t] : src)
    if (!used[n] && n.rfind("dense_head.", 0) && n != e + "mask_token") fail("tensor not handled: " + n);

  ggml_context* ctx = ggml_init({ggml_tensor_overhead() * (outs.size() + 1), nullptr, true});
  gguf_context* g = gguf_init_empty();
  gguf_set_val_str(g, "general.architecture", "loopmap-poses");
  gguf_set_val_str(g, "general.name", "LoopMap, camera poses only");
  gguf_set_val_str(g, "general.license", "FAIR Noncommercial Research License");
  gguf_set_val_str(g, "loopmap.weight_type", argv[3]);
  gguf_set_val_u32(g, "loopmap.format", 1);
  for (auto& o : outs) {
    ggml_tensor* t = ggml_new_tensor_2d(ctx, o.type, o.ne0, o.ne1);
    ggml_set_name(t, o.name.c_str());
    gguf_add_tensor(g, t);
  }
  FILE* f = fopen(argv[2], "wb");
  if (!f) fail("cannot write the output");
  std::vector<uint8_t> meta(gguf_get_meta_size(g));
  gguf_get_meta_data(g, meta.data());
  auto put = [&](const void* d, size_t n) { if (n && fwrite(d, 1, n, f) != n) fail("write failed (disk full?)"); };
  put(meta.data(), meta.size());
  const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  std::map<ggml_type, std::pair<double, double>> err;
  for (size_t i = 0; i < outs.size(); ++i) {
    const auto& o = outs[i];
    const float* d = o.data ? o.data : o.own.data();
    for (int64_t j = 0; j < o.ne0 * o.ne1; ++j) if (!std::isfinite(d[j])) fail("not finite: " + o.name);
    const size_t row = ggml_row_size(o.type, o.ne0), size = row * o.ne1;
    std::vector<uint8_t> buf(size);
    ggml_quantize_init(o.type);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < nt; ++k)
      th.emplace_back([&, k] {
        int64_t a = o.ne1 * k / nt, b = o.ne1 * (k + 1) / nt;
        if (a == b) return;
        if (o.type == GGML_TYPE_F32) memcpy(buf.data() + a * row, d + a * o.ne0, (b - a) * row);
        else ggml_quantize_chunk(o.type, d, buf.data(), a * o.ne0, b - a, o.ne0, nullptr);
      });
    for (auto& t : th) t.join();
    if (o.type != GGML_TYPE_F32) {  // relative error of the weights
      std::vector<float> r(o.ne0);
      auto& [num, den] = err[o.type];
      for (int64_t y = 0; y < o.ne1; ++y) {
        if (o.type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t*)(buf.data() + y * row), r.data(), o.ne0);
        else ggml_get_type_traits(o.type)->to_float(buf.data() + y * row, r.data(), o.ne0);
        for (int64_t x = 0; x < o.ne0; ++x) { double a = d[y * o.ne0 + x]; num += (a - r[x]) * (a - r[x]); den += a * a; }
      }
    }
    put(buf.data(), size);
    std::vector<uint8_t> pad(GGML_PAD(size, gguf_get_alignment(g)) - size);
    put(pad.data(), pad.size());
  }
  if (fclose(f)) fail("write failed");
  printf("%zu tensors -> %s\n", outs.size(), argv[2]);
  for (auto& [t, e] : err) printf("%s: relative error of the weights %.3e\n", ggml_type_name(t), std::sqrt(e.first / e.second));
  return 0;
} catch (const std::exception& ex) {
  fprintf(stderr, "convert: %s\n", ex.what());
  return 1;
}
