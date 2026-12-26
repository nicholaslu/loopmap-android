// dequant <in.gguf> <out.gguf>: the same weights as float32, one tensor at a time. A model for references: what a
// quantized file gives with exact arithmetic.
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "ggml.h"
#include "gguf.h"
int main(int argc, char** argv) try {
  if (argc != 3) return 2;
  ggml_context* m = nullptr;
  gguf_context* in = gguf_init_from_file(argv[1], {true, &m});
  if (!in) throw std::runtime_error("cannot read the model");
  gguf_context* out = gguf_init_empty();
  gguf_set_kv(out, in);
  ggml_context* c = ggml_init({ggml_tensor_overhead() * (size_t)(gguf_get_n_tensors(in) + 1), nullptr, true});
  std::vector<ggml_tensor*> t;
  for (ggml_tensor* a = ggml_get_first_tensor(m); a; a = ggml_get_next_tensor(m, a)) {
    ggml_tensor* b = ggml_new_tensor(c, GGML_TYPE_F32, GGML_MAX_DIMS, a->ne);
    ggml_set_name(b, a->name); gguf_add_tensor(out, b); t.push_back(b);
  }
  if (!gguf_write_to_file(out, argv[2], true)) throw std::runtime_error("cannot write");
  FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "ab");
  for (ggml_tensor* b : t) {
    const int64_t id = gguf_find_tensor(in, b->name);
    ggml_tensor* a = ggml_get_tensor(m, b->name);
    std::vector<char> raw(ggml_nbytes(a));
    std::vector<float> v(ggml_nelements(a));
    if (fseeko(fi, (off_t)(gguf_get_data_offset(in) + gguf_get_tensor_offset(in, id)), SEEK_SET) || fread(raw.data(), 1, raw.size(), fi) != raw.size()) throw std::runtime_error("cannot read a tensor");
    if (a->type == GGML_TYPE_F32) memcpy(v.data(), raw.data(), raw.size()); else ggml_get_type_traits(a->type)->to_float(raw.data(), v.data(), (int64_t)v.size());
    fwrite(v.data(), 4, v.size(), fo);
    for (size_t n = v.size() * 4; n % GGUF_DEFAULT_ALIGNMENT; ++n) fputc(0, fo);
  }
  if (fclose(fo)) throw std::runtime_error("cannot write");
  return 0;
} catch (const std::exception& e) { fprintf(stderr, "dequant: %s\n", e.what()); return 1; }
