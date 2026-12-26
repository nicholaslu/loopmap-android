#include "image.h"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <jpeglib.h>
#include <jerror.h>

namespace lm {
namespace {
struct Err { jpeg_error_mgr mgr; jmp_buf jump; char text[JMSG_LENGTH_MAX]; };
void on_error(j_common_ptr c) {
  auto* e = reinterpret_cast<Err*>(c->err);
  e->mgr.format_message(c, e->text);
  longjmp(e->jump, 1);
}
void on_message(j_common_ptr) {}

// EXIF tag 0x0112 of an APP1 segment, 1 if absent.
int orientation(const uint8_t* d, size_t n) {
  if (n < 14 || memcmp(d, "Exif\0\0", 6)) return 1;
  d += 6; n -= 6;
  const bool le = d[0] == 'I';
  auto u16 = [&](size_t o) -> uint32_t { return o + 2 > n ? 0 : le ? d[o] | d[o + 1] << 8 : d[o] << 8 | d[o + 1]; };
  auto u32 = [&](size_t o) -> uint32_t { return le ? u16(o) | u16(o + 2) << 16 : u16(o) << 16 | u16(o + 2); };
  const size_t ifd = u32(4), count = u16(ifd);
  for (size_t i = 0, o = ifd + 2; i < count && o + 12 <= n; ++i, o += 12)
    if (u16(o) == 0x0112) { int v = (int)u16(o + 8); return v >= 1 && v <= 8 ? v : 1; }
  return 1;
}

// The C part, without C++ objects that longjmp would skip.
int decode(FILE* f, Err* e, Rgb* out, int* orient) {
  jpeg_decompress_struct c;
  c.err = jpeg_std_error(&e->mgr);
  e->mgr.error_exit = on_error;
  e->mgr.output_message = on_message;
  if (setjmp(e->jump)) { jpeg_destroy_decompress(&c); return 1; }
  jpeg_create_decompress(&c);
  jpeg_save_markers(&c, JPEG_APP0 + 1, 0xFFFF);
  jpeg_stdio_src(&c, f);
  jpeg_read_header(&c, TRUE);
  for (auto* m = c.marker_list; m; m = m->next)
    if (*orient == 1) *orient = orientation(m->data, m->data_length);
  c.out_color_space = JCS_RGB;  // libjpeg refuses CMYK here
  jpeg_start_decompress(&c);
  if (c.output_width > 20000 || c.output_height > 20000) { snprintf(e->text, sizeof e->text, "image too large"); jpeg_destroy_decompress(&c); return 1; }
  out->w = (int)c.output_width; out->h = (int)c.output_height;
  out->px.resize((size_t)out->w * out->h * 3);
  while (c.output_scanline < c.output_height) {
    JSAMPROW row = out->px.data() + (size_t)c.output_scanline * out->w * 3;
    jpeg_read_scanlines(&c, &row, 1);
  }
  jpeg_finish_decompress(&c);
  const bool damaged = c.err->num_warnings > 0;
  if (damaged) c.err->format_message((j_common_ptr)&c, e->text);
  jpeg_destroy_decompress(&c);
  return damaged;
}

Rgb orient_image(Rgb in, int o) {
  if (o == 1) return in;
  Rgb r;
  r.w = o >= 5 ? in.h : in.w; r.h = o >= 5 ? in.w : in.h;
  r.px.resize(in.px.size());
  for (int y = 0; y < r.h; ++y)
    for (int x = 0; x < r.w; ++x) {
      int sx = x, sy = y;
      const int W = in.w - 1, H = in.h - 1;
      switch (o) {
        case 2: sx = W - x; break;
        case 3: sx = W - x; sy = H - y; break;
        case 4: sy = H - y; break;
        case 5: sx = y; sy = x; break;
        case 6: sx = y; sy = H - x; break;
        case 7: sx = W - y; sy = H - x; break;
        case 8: sx = W - y; sy = x; break;
      }
      for (int c = 0; c < 3; ++c) r.px[((size_t)y * r.w + x) * 3 + c] = in.px[((size_t)sy * in.w + sx) * 3 + c];
    }
  return r;
}

double bicubic(double x) {
  const double a = -0.5;
  x = std::fabs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

struct Kernel { std::vector<int> first, count, k; int size; };
constexpr int kBits = 32 - 8 - 2;

Kernel kernel(int in, int out) {
  const double scale = (double)in / out, fs = std::max(scale, 1.0), support = 2.0 * fs;
  Kernel r;
  r.size = (int)std::ceil(support) * 2 + 1;
  r.first.resize(out); r.count.resize(out); r.k.assign((size_t)out * r.size, 0);
  std::vector<double> w(r.size);
  for (int i = 0; i < out; ++i) {
    const double center = (i + 0.5) * scale;
    const int lo = std::max(0, (int)(center - support + 0.5)), hi = std::min(in, (int)(center + support + 0.5));
    double sum = 0;
    for (int j = lo; j < hi; ++j) sum += w[j - lo] = bicubic((j - center + 0.5) / fs);
    for (int j = 0; j < hi - lo; ++j) {
      const double v = (sum != 0 ? w[j] / sum : w[j]) * (1 << kBits);
      r.k[(size_t)i * r.size + j] = (int)(v < 0 ? v - 0.5 : v + 0.5);
    }
    r.first[i] = lo; r.count[i] = hi - lo;
  }
  return r;
}
uint8_t clip(int v) { return (uint8_t)std::clamp(v >> kBits, 0, 255); }
}  // namespace

Rgb load_jpeg(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  Err e{};
  Rgb img;
  int o = 1;
  const int rc = decode(f, &e, &img, &o);
  fclose(f);
  if (rc) throw std::runtime_error("cannot decode " + path + ": " + e.text);
  return orient_image(std::move(img), o);
}

Rgb resize_bicubic(const Rgb& in, int w, int h) {
  const Rgb* src = &in;
  Rgb a, b;
  if (w != in.w) {
    const Kernel k = kernel(in.w, w);
    a.w = w; a.h = in.h; a.px.resize((size_t)w * in.h * 3);
    for (int y = 0; y < in.h; ++y)
      for (int x = 0; x < w; ++x) {
        int s[3] = {1 << (kBits - 1), 1 << (kBits - 1), 1 << (kBits - 1)};
        const uint8_t* p = &in.px[((size_t)y * in.w + k.first[x]) * 3];
        const int* c = &k.k[(size_t)x * k.size];
        for (int j = 0; j < k.count[x]; ++j, p += 3) { s[0] += p[0] * c[j]; s[1] += p[1] * c[j]; s[2] += p[2] * c[j]; }
        for (int j = 0; j < 3; ++j) a.px[((size_t)y * w + x) * 3 + j] = clip(s[j]);
      }
    src = &a;
  }
  if (h == src->h) return *src;
  const Kernel k = kernel(src->h, h);
  const size_t stride = (size_t)src->w * 3;
  b.w = src->w; b.h = h; b.px.resize(stride * h);
  std::vector<int> s(stride);
  for (int y = 0; y < h; ++y) {
    std::fill(s.begin(), s.end(), 1 << (kBits - 1));
    for (int j = 0; j < k.count[y]; ++j) {
      const uint8_t* p = &src->px[(size_t)(k.first[y] + j) * stride];
      const int c = k.k[(size_t)y * k.size + j];
      for (size_t x = 0; x < stride; ++x) s[x] += p[x] * c;
    }
    for (size_t x = 0; x < stride; ++x) b.px[y * stride + x] = clip(s[x]);
  }
  return b;
}

void network_size(int w, int h, int long_side, int* nw, int* nh) {
  const double s = (double)long_side / std::max(w, h);
  *nw = std::max(16, (int)std::floor(w * s / 16 + 0.5) * 16);
  *nh = std::max(16, (int)std::floor(h * s / 16 + 0.5) * 16);
}
}  // namespace lm
