// Compares every stage of the engine with the fixtures of tools/dump_reference.py.
//   stage_test <fixtures dir> <image folder> <model.gguf> [chunk] [gpu 0/1] [kv_f32 0/1] [limit] [repack 0/1]
//              [dump folder: write the stages there instead, as a new set of fixtures]
// A file SUBSET in the fixtures means that not every stage is there. Prints the errors per stage; exit code 1 if a stage is over the limit (relative L2, default 1e-3).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <map>
#include <set>
#include <fstream>
#include <atomic>
#include <chrono>
#include <thread>
#include "../src/engine.h"
#include "../src/gpu_check.h"
namespace fs = std::filesystem;
struct Npy { std::vector<int64_t> shape; std::vector<float> f; std::vector<uint8_t> u; };
static bool load(const std::string& p, Npy* n) {
  std::ifstream s(p, std::ios::binary);
  char h[10];
  if (!s.read(h, 10)) return false;
  std::string head((uint8_t)h[8] | (uint8_t)h[9] << 8, 0);
  s.read(&head[0], head.size());
  int64_t c = 1;
  for (const char* q = strchr(head.c_str(), '(') + 1; *q && *q != ')';) { char* e; long long v = strtoll(q, &e, 10); if (e == q) { ++q; continue; } n->shape.push_back(v); c *= v; q = e; }
  if (head.find("<f4") != std::string::npos) { n->f.resize(c); s.read((char*)n->f.data(), c * 4); }
  else { n->u.resize(c); s.read((char*)n->u.data(), c); }
  return (bool)s;
}
static void save(const std::string& p, const std::vector<float>& v) {
  std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(v.size()) + ",), }";
  h.resize((10 + h.size() + 1 + 63) / 64 * 64 - 10 - 1, ' '); h += '\n';
  std::ofstream f(p, std::ios::binary);
  const char m[10] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0, (char)(h.size() & 255), (char)(h.size() >> 8)};
  f.write(m, 10); f << h; f.write((const char*)v.data(), (std::streamsize)v.size() * 4);
}
// stage_test score <images.txt> <reference images.txt>: errors after a least-squares similarity fit (Horn).
struct P { double q[4], t[3], c[3]; };
static void rot(const double* q, double* R) {
  const double w = q[0], x = q[1], y = q[2], z = q[3], n = 2 / (w * w + x * x + y * y + z * z);
  const double r[9] = {1 - n * (y * y + z * z), n * (x * y - z * w), n * (x * z + y * w), n * (x * y + z * w), 1 - n * (x * x + z * z), n * (y * z - x * w), n * (x * z - y * w), n * (y * z + x * w), 1 - n * (x * x + y * y)};
  std::copy_n(r, 9, R);
}
static std::map<std::string, P> poses_of(const char* path) {
  std::map<std::string, P> m;
  std::ifstream f(path);
  if (!f) throw std::runtime_error(std::string("cannot read ") + path);
  for (std::string l; std::getline(f, l);) {
    P p; int id, cam; char name[512];
    if (l.empty() || l[0] == '#' || sscanf(l.c_str(), "%d %lf %lf %lf %lf %lf %lf %lf %d %511s", &id, p.q, p.q + 1, p.q + 2, p.q + 3, p.t, p.t + 1, p.t + 2, &cam, name) != 10) continue;
    double R[9]; rot(p.q, R);
    for (int i = 0; i < 3; ++i) p.c[i] = -(R[i] * p.t[0] + R[3 + i] * p.t[1] + R[6 + i] * p.t[2]);
    m[name] = p;
  }
  return m;
}
static int score(const char* est, const char* ref) {
  auto E = poses_of(est), G = poses_of(ref);
  std::vector<std::pair<P, P>> v;
  for (auto& [n, p] : E) if (G.count(n)) v.emplace_back(p, G[n]);
  const double n = (double)v.size();
  if (n < 4) throw std::runtime_error("fewer than 4 images in both files");
  double me[3] = {}, mg[3] = {}, S[3][3] = {}, var = 0;
  for (auto& [a, b] : v) for (int i = 0; i < 3; ++i) { me[i] += a.c[i] / n; mg[i] += b.c[i] / n; }
  for (auto& [a, b] : v) for (int i = 0; i < 3; ++i) { var += std::pow(a.c[i] - me[i], 2); for (int j = 0; j < 3; ++j) S[i][j] += (a.c[i] - me[i]) * (b.c[j] - mg[j]); }
  const double N[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]}, {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                          {S[2][0] - S[0][2], S[0][1] + S[1][0], S[1][1] - S[0][0] - S[2][2], S[1][2] + S[2][1]}, {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], S[2][2] - S[0][0] - S[1][1]}};
  double shift = 0, M[4][4];
  for (auto& r : N) shift = std::max(shift, std::fabs(r[0]) + std::fabs(r[1]) + std::fabs(r[2]) + std::fabs(r[3]));
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = N[i][j] + (i == j ? shift : 0);
  for (int k = 0; k < 12; ++k) {  // repeated squaring leaves the eigenvector of the largest eigenvalue
    double Q[4][4] = {}, mx = 0;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { for (int l = 0; l < 4; ++l) Q[i][j] += M[i][l] * M[l][j]; mx = std::max(mx, std::fabs(Q[i][j])); }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = Q[i][j] / mx;
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (M[i][i] > M[best][best]) best = i;
  const double q[4] = {M[0][best], M[1][best], M[2][best], M[3][best]};
  double R[9], num = 0; rot(q, R);
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) num += R[3 * i + j] * S[j][i];
  const double s = num / var;
  std::vector<double> pos, ang;
  for (auto& [a, b] : v) {
    double d = 0, dr = 0, A[9], B[9]; rot(a.q, A); rot(b.q, B);
    for (int i = 0; i < 3; ++i) { double x = mg[i]; for (int j = 0; j < 3; ++j) x += s * R[3 * i + j] * (a.c[j] - me[j]); d += (x - b.c[i]) * (x - b.c[i]); }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double x = 0; for (int k = 0; k < 3; ++k) x += A[3 * i + k] * R[3 * j + k]; dr += std::pow(x - B[3 * i + j], 2); }
    pos.push_back(std::sqrt(d)); ang.push_back(2 * std::asin(std::min(1., std::sqrt(dr / 8))) * 180 / M_PI);
  }
  std::sort(pos.begin(), pos.end()); std::sort(ang.begin(), ang.end());
  auto med = [](const std::vector<double>& x) { return (x[x.size() / 2] + x[(x.size() - 1) / 2]) / 2; };
  printf("%zu of %zu images: position median %.2f mm, largest %.1f mm; rotation median %.3f deg, largest %.2f deg\n", v.size(), G.size(), 1000 * med(pos), 1000 * pos.back(), med(ang), ang.back());
  return 0;
}
#ifdef LOOPMAP_ATTENTION_TEST
namespace lm { int equal_to_gpu(ggml_backend* gpu, ggml_backend* cpu); }  // attention_cpu.cc
#endif
int run_op(int op, const char* cache);  // diagnose.cc
int diagnose(const char* program, const char* folder);
int main(int argc, char** argv) try {
  if (argc == 4 && !strcmp(argv[1], "op")) return run_op(atoi(argv[2]), argv[3]);
  if (argc >= 6 && !strcmp(argv[1], "cancel")) {  // cancel <images> <model> <folder for compiled programs> <seconds> ...   how long does it take to stop?
    std::vector<std::string> f;
    for (auto& e : fs::directory_iterator(argv[2])) if (e.path().extension() == ".jpg") f.push_back(e.path().string());
    std::sort(f.begin(), f.end());
    std::vector<lm::Rgb> im;
    for (auto& p : f) { lm::Rgb a = lm::load_jpeg(p); int w, h; lm::network_size(a.w, a.h, 256, &w, &h); im.push_back(lm::resize_bicubic(a, w, h)); }
    double worst = 0;
    for (int i = 5; i < argc; ++i) {
      using Clock = std::chrono::steady_clock;
      lm::Options o;
      o.model = argv[3]; o.gpu = true; o.gpu_cache = argv[4];
      std::atomic<bool> cancel{false};
      Clock::time_point asked;
      double at = 0;
      std::thread t([&] { std::this_thread::sleep_for(std::chrono::duration<double>(atof(argv[i]))); asked = Clock::now(); cancel = true; });
      lm::Info info;
      bool stopped = false;
      try { lm::run(im, o, cancel, [&](const char*, double f) { at = f; }, &info); } catch (const lm::Cancelled&) { stopped = true; }
      const auto now = Clock::now();
      t.join();
      const double s = stopped ? std::chrono::duration<double>(now - asked).count() : 1e9;
      worst = std::max(worst, s);
      printf("%s after %s s, at %.0f %%: stopped %.2f s later (%s)\n", s < 2 ? "ok  " : "FAIL", argv[i], 100 * at, s, info.device.c_str());
      fflush(stdout);
    }
    return worst < 2 ? 0 : 1;
  }
  if (argc == 4 && !strcmp(argv[1], "outputs")) {  // outputs <folder for compiled programs> <file>
    lm::Options o;
    o.gpu_cache = argv[2];
    lm::with_gpu(o, [&](ggml_backend* g, ggml_backend*) { lm::gpu_outputs(g, argv[3]); });
    return 0;
  }
#ifdef LOOPMAP_ATTENTION_TEST
  if (argc == 2 && !strcmp(argv[1], "equal")) {
    int bad = -1;
    lm::with_gpu(lm::Options(), [&](ggml_backend* g, ggml_backend* c) { bad = lm::equal_to_gpu(g, c); });
    return bad != 0;
  }
#endif
  if (argc == 3 && !strcmp(argv[1], "diagnose")) return diagnose(argv[0], argv[2]);
  if (argc == 4 && !strcmp(argv[1], "score")) return score(argv[2], argv[3]);
  if (argc < 4) return 2;
  const std::string dir = std::string(argv[1]) + "/";
  auto arg = [&](int i, const char* d) { return argc > i ? argv[i] : d; };
  const double limit = atof(arg(7, "1e-3"));
  lm::Options o;
  if (const char* b = getenv("LOOPMAP_BACKEND")) o.backend = b;  // opencl, vulkan
  o.vk_fast = getenv("LOOPMAP_VK_FAST") != nullptr;
  if (const char* b = getenv("GGML_OPENCL_ADRENO")) o.adreno = b;
  if (const char* b = getenv("GGML_OPENCL_MALI_FA")) o.mali_fa = b;
  if (const char* b = getenv("LOOPMAP_FUSE")) o.mali_fuse = atoi(b);
  if (const char* b = getenv("LOOPMAP_AHEAD")) o.gpu_ahead = atoi(b);
  o.model = argv[3]; o.chunk = atoi(arg(4, "1024")); o.gpu = atoi(arg(5, "0")); o.kv_f32 = atoi(arg(6, "0")); o.repack = atoi(arg(8, "1"));
  int bad = 0, count = 0;
  double worst = 0; std::string worst_name;
  auto report = [&](const std::string& name, const std::vector<float>& a, const std::vector<float>& r) {
    if (a.size() != r.size()) { printf("%-26s size %zu, expected %zu  FAIL\n", name.c_str(), a.size(), r.size()); ++bad; return; }
    double d2 = 0, r2 = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - r[i]; d2 += d * d; r2 += (double)r[i] * r[i]; mx = std::max(mx, std::fabs(d)); if (!std::isfinite(a[i])) mx = d2 = INFINITY; }
    const double rel = std::sqrt(d2 / r2);
    ++count;
    if (!(rel <= worst)) { worst = rel; worst_name = name; }
    const bool f = !(rel <= limit);
    bad += f;
    printf("%-26s max %.2e  relative %.2e%s\n", name.c_str(), mx, rel, f ? "  FAIL" : "");
  };
  // Images
  Npy full, small;
  if (!load(dir + "00_decoded_rgb_first.npy", &full) || !load(dir + "01_resized_rgb.npy", &small)) throw std::runtime_error("no fixtures in " + dir);
  std::vector<std::string> files;
  for (auto& e : fs::directory_iterator(argv[2])) if (e.path().extension() == ".jpg") files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  files.resize(small.shape[0]);
  std::vector<lm::Rgb> im;
  size_t diff = 0;
  for (size_t i = 0; i < files.size(); ++i) {
    lm::Rgb a = lm::load_jpeg(files[i]);
    if (!i) { size_t n = a.px.size() != full.u.size(); for (size_t j = 0; !n && j < a.px.size(); ++j) n += a.px[j] != full.u[j]; printf("%-26s %zu values differ%s\n", "00_decoded_rgb_first", n, n ? "  FAIL" : ""); bad += n > 0; }
    int w, h;
    lm::network_size(a.w, a.h, (int)std::max(small.shape[1], small.shape[2]), &w, &h);
    im.push_back(lm::resize_bicubic(a, w, h));
    const auto& p = im.back().px;
    for (size_t j = 0; j < p.size(); ++j) diff += p[j] != small.u[i * p.size() + j];
  }
  printf("%-26s %zu values differ%s\n", "01_resized_rgb", diff, diff ? "  FAIL" : "");
  bad += diff > 0;
  // Network
  const std::string dump = argc > 9 ? std::string(argv[9]) + "/" : "";
  const bool subset = fs::exists(dir + "SUBSET");
  std::vector<float> q;
  std::set<std::string> seen;
  std::atomic<bool> cancel{false};
  auto tap = [&](const std::string& name, const std::vector<int64_t>&, const std::vector<float>& v) {
    std::string n = name;
    std::vector<float> a = v;
    if (n.size() > 6 && n.substr(n.size() - 6) == ".q_lin") { q = v; return; }
    if (n.size() > 7 && n.substr(n.size() - 7) == ".kv_lin") {  // the reference has q, k, v in one row
      n = n.substr(0, n.size() - 7) + ".qkv";
      const size_t rows = q.size() / 1024, w = 1024;
      a.resize(rows * 3 * w);
      for (size_t i = 0; i < rows; ++i) { std::copy_n(&q[i * w], w, &a[i * 3 * w]); std::copy_n(&v[i * 2 * w], 2 * w, &a[i * 3 * w + w]); }
    }
    if (!dump.empty()) { save(dump + n + ".npy", a); return; }
    Npy r;
    if (subset && !fs::exists(dir + n + ".npy")) return;
    if (!load(dir + n + ".npy", &r)) { printf("%-26s no fixture  FAIL\n", n.c_str()); ++bad; return; }
    seen.insert(n);
    report(n, a, r.f);
    if (n == "24_head_raw") {
      for (size_t i = 0; i < a.size(); ++i) if (i % 9 >= 7) a[i] = std::max(a[i], 0.f) + 0.01f;
      if (load(dir + "25_pose_encoding.npy", &(r = Npy()))) { seen.insert("25_pose_encoding"); report("25_pose_encoding", a, r.f); }
    }
  };
  lm::Info info;
  o.gpu_cache = getenv("LOOPMAP_GPU_CACHE") ? getenv("LOOPMAP_GPU_CACHE") : "";
  auto poses = lm::run(im, o, cancel, nullptr, &info, tap);
  if (!dump.empty()) {
    std::vector<float> c(16 * poses.size(), 0.f);
    for (size_t i = 0; i < poses.size(); ++i) {
      float* m = &c[16 * i];
      for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { m[4 * b + a] = (float)poses[i].r[3 * a + b]; m[4 * b + 3] -= (float)(poses[i].r[3 * a + b] * poses[i].t[a]); }
      m[15] = 1;
    }
    save(dump + "26_camera_to_world.npy", c);
    for (const char* f : {"00_decoded_rgb_first.npy", "01_resized_rgb.npy"}) fs::copy_file(dir + f, dump + f, fs::copy_options::overwrite_existing);
    printf("written to %s\n", dump.c_str());
    return 0;
  }
  Npy ref;
  load(dir + "26_camera_to_world.npy", &ref);
  double rot = 0, pos = 0;
  for (size_t i = 0; i < poses.size(); ++i) {
    double dr = 0, c[3] = {0, 0, 0}, d = 0;
    const float* m = &ref.f[16 * i];
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { { const double e = poses[i].r[3 * a + b] - m[4 * b + a]; dr += e * e; } c[b] -= poses[i].r[3 * a + b] * poses[i].t[a]; }
    for (int b = 0; b < 3; ++b) d += (c[b] - m[4 * b + 3]) * (c[b] - m[4 * b + 3]);
    rot = std::max(rot, 2 * std::asin(std::min(1.0, std::sqrt(dr / 8))) * 180 / M_PI); pos = std::max(pos, std::sqrt(d));
  }
  int missing = 0;
  for (auto& e : fs::directory_iterator(dir)) {
    const std::string n = e.path().stem().string();
    if (e.path().extension() == ".npy" && !seen.count(n)) { printf("not compared: %s\n", n.c_str()); ++missing; }
  }
  printf("%s, %s, %d threads, weights %s\npose: rotation %.2e deg, centre %.2e at most\n%d stages compared, %d not; largest relative %.2e (%s), limit %.0e, %d failed\n",
         info.device.c_str(), info.cpu.c_str(), info.threads, info.weight_type.c_str(), rot, pos, count, missing, worst, worst_name.c_str(), limit, bad);
  if (!info.mali_mm.empty()) printf("Mali: matmul %s, attention %s, largest score %.1f, layers computed again: %s\n", info.mali_mm.c_str(), info.mali_fa.c_str(), info.largest_score, info.exact_layers.empty() ? "none" : info.exact_layers.c_str());
  if (!info.note.empty()) printf("%s\n", info.note.c_str());
  return bad ? 1 : 0;
} catch (const std::exception& e) { fprintf(stderr, "stage_test: %s\n", e.what()); return 1; }
