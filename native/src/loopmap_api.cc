#include "loopmap_api.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "engine.h"
#include "ggml.h"

namespace fs = std::filesystem;
struct loopmap_job { std::atomic<bool> cancel{false}; std::mutex running; std::string error, report = "{}"; };

namespace {
struct BadOption : std::runtime_error { using std::runtime_error::runtime_error; };
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double peak_mb() {  // of the whole process since its start
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  return u.ru_maxrss / 1e6;
#else
  return u.ru_maxrss * 1024 / 1e6;
#endif
}
std::string quote(const std::string& s) {
  std::string r = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { r += '\\'; r += (char)c; }
    else if (c < 32) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); r += b; }
    else r += (char)c;
  }
  return r + "\"";
}
std::map<std::string, std::string> parse(const char* text) {
  std::map<std::string, std::string> m;
  std::istringstream in(text ? text : "");
  for (std::string l; std::getline(in, l);) {
    if (!l.empty() && l.back() == '\r') l.pop_back();
    if (l.empty() || l[0] == '#') continue;
    const size_t e = l.find('=');
    if (e == std::string::npos) throw BadOption("not key=value: " + l);
    m[l.substr(0, e)] = l.substr(e + 1);
  }
  return m;
}

// Same file as write_images in LoopMap's trial: 9 decimals, w x y z, an empty line after each image.
void write_images(const std::string& path, const std::vector<std::string>& names, const std::vector<lm::Pose>& poses) {
  const std::string part = path + ".part";
  FILE* f = fopen(part.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + part);
  for (size_t i = 0; i < poses.size(); ++i) {
    const double* r = poses[i].r;
    double q[4];  // x y z w, by the largest component
    const double d[4] = {r[0], r[4], r[8], r[0] + r[4] + r[8]};
    const int c = (int)(std::max_element(d, d + 4) - d);
    if (c == 3) { q[0] = r[7] - r[5]; q[1] = r[2] - r[6]; q[2] = r[3] - r[1]; q[3] = 1 + d[3]; }
    else {
      const int a = c, b = (a + 1) % 3, e = (b + 1) % 3;
      q[a] = 1 - d[3] + 2 * r[4 * a]; q[b] = r[3 * b + a] + r[3 * a + b]; q[e] = r[3 * e + a] + r[3 * a + e]; q[3] = r[3 * e + b] - r[3 * b + e];
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const double* t = poses[i].t;
    fprintf(f, "%zu %.9f %.9f %.9f %.9f %.9f %.9f %.9f 1 %s\n\n", i + 1, q[3] / n, q[0] / n, q[1] / n, q[2] / n, t[0], t[1], t[2], names[i].c_str());
  }
  const bool ok = !ferror(f);
  if (fclose(f) || !ok) throw std::runtime_error("cannot write " + part);
  fs::rename(part, path);
}

// The programs of this version go to their own folder; folders of other versions are removed.
std::string cache_folder(const std::string& dir) {
  const std::string prefix = "loopmap-cl-", mine = prefix + LOOPMAP_VERSION;
  std::error_code ec;
  std::vector<fs::path> old;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    const std::string n = it->path().filename().string();
    if (n.compare(0, prefix.size(), prefix) == 0 && n != mine && it->is_directory(ec) && !it->is_symlink(ec)) old.push_back(it->path());
  }
  for (const auto& p : old) fs::remove_all(p, ec);
  return (fs::path(dir) / mine).string();
}

bool one_of(const std::string& v, std::initializer_list<const char*> all) { for (auto* x : all) if (v == x) return true; return false; }

void set_gpu(lm::Options& o, const std::string& v) {
  if (v != "0" && v != "1" && v != "opencl" && v != "vulkan" && v != "auto") throw BadOption("gpu must be 0, 1, opencl, vulkan or auto");
  o.gpu = v != "0";
  if (v != "0" && v != "1") o.backend = v;
}

void run_job(loopmap_job* job, const char* text, const lm::Progress& progress) {
  auto opt = parse(text);
  auto take = [&](const char* k, const char* d) { auto i = opt.find(k); if (i == opt.end()) return std::string(d ? d : ""); auto v = i->second; opt.erase(i); return v; };
  auto need = [&](const char* k) { auto v = take(k, nullptr); if (v.empty()) throw BadOption(std::string("missing option ") + k); return v; };
  auto num = [&](const char* k, const char* d, long lo, long hi) {
    const std::string v = take(k, d);
    char* e; const long n = strtol(v.c_str(), &e, 10);
    if (v.empty() || *e || n < lo || n > hi) throw BadOption(std::string(k) + " must be " + std::to_string(lo) + " to " + std::to_string(hi));
    return (int)n;
  };
  const std::string dir = need("image_dir"), out = need("output_dir");
  lm::Options o;
  o.model = need("model");
  o.gpu_cache = take("gpu_cache", "");
  if (o.gpu_cache.find_first_not_of('/') == std::string::npos && !o.gpu_cache.empty()) throw BadOption("gpu_cache must be a folder of its own");
  const int side = num("long_side", "256", 16, 1024), most = num("max_images", "100", 1, 1000);
  if (side % 16) throw BadOption("long_side must be a multiple of 16");
  o.passes = num("passes", "2", 1, 32); o.threads = num("threads", "0", 0, 64); set_gpu(o, take("gpu", "0")); o.vk_fast = num("vk_fast", "0", 0, 1); o.adreno = take("adreno", ""); o.mali_mm = take("mali_mm", ""); o.mali_fa = take("mali_fa", ""); o.mali_fuse = num("mali_fuse", "-1", -1, 1); o.gpu_ahead = num("gpu_ahead", "-1", -1, 64);
  if (!one_of(o.adreno, {"", "ggml", "own"})) throw BadOption("adreno must be ggml or own");
  if (!one_of(o.mali_mm, {"", "i8", "f32", "ggml"})) throw BadOption("mali_mm must be i8 or f32");
  if (!one_of(o.mali_fa, {"", "ii", "pp", "ff"})) throw BadOption("mali_fa must be ii, pp or ff"); o.gpu_check = num("gpu_check", "-1", -1, 1);
  o.chunk = num("chunk", "1024", 64, 65536); o.kv_f32 = num("kv_f32", "0", 0, 1); o.repack = num("repack", "1", 0, 1);
  if (!opt.empty()) throw BadOption("unknown option " + opt.begin()->first);

  const double t0 = now();
  std::error_code ec;
  std::vector<std::string> names;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::string n = it->path().filename().string(), x = it->path().extension().string();
    std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if ((x == ".jpg" || x == ".jpeg") && n[0] != '.') names.push_back(n);
  }
  if (ec) throw std::runtime_error("cannot read " + dir + ": " + ec.message());
  std::sort(names.begin(), names.end());
  if (names.size() < 2) throw std::runtime_error("need at least 2 .jpg images in " + dir);
  if ((int)names.size() > most) throw std::runtime_error(std::to_string(names.size()) + " images, max_images is " + std::to_string(most));
  fs::create_directories(out, ec);
  if (ec) throw std::runtime_error("cannot create " + out);
  for (const char* f : {"images.txt", "report.json"}) fs::remove(fs::path(out) / f, ec);  // no old result next to a failure

  // Decode and shrink; only the small images stay in memory.
  auto path = [&](size_t i) { return (fs::path(dir) / names[i]).string(); };
  std::vector<lm::Rgb> images(names.size());
  int w = 0, h = 0;
  double ratio = 0;
  {
    lm::Rgb a = lm::load_jpeg(path(0));
    ratio = (double)a.w / a.h;
    lm::network_size(a.w, a.h, side, &w, &h);
    images[0] = lm::resize_bicubic(a, w, h);
  }
  std::atomic<size_t> next{1};
  std::exception_ptr first;
  std::mutex mu;
  std::vector<std::thread> pool;
  for (int k = 0; k < std::min(4, o.threads ? o.threads : lm::default_threads()); ++k)
    pool.emplace_back([&] {
      try {
        for (size_t i; (i = next++) < names.size() && !job->cancel;) {
          lm::Rgb a = lm::load_jpeg(path(i));
          if (std::fabs((double)a.w / a.h / ratio - 1) > 0.01) throw std::runtime_error(names[i] + " has another aspect ratio than " + names[0]);
          images[i] = lm::resize_bicubic(a, w, h);
        }
      } catch (...) { std::lock_guard<std::mutex> l(mu); if (!first) first = std::current_exception(); next = names.size(); }
    });
  for (auto& t : pool) t.join();
  if (first) std::rethrow_exception(first);
  if (job->cancel) throw lm::Cancelled{};
  const double t1 = now();
  if (o.gpu && !o.gpu_cache.empty()) o.gpu_cache = cache_folder(o.gpu_cache);
  if (progress) progress("images", 0);
  lm::Info info;
  const auto poses = lm::run(images, o, job->cancel, progress, &info);
  const double t2 = now();
  write_images((fs::path(out) / "images.txt").string(), names, poses);
  char b[1536];
  snprintf(b, sizeof b,
           "\"images\": %zu, \"size\": [%d, %d], \"passes\": %d, \"threads\": %d, \"chunk\": %d, \"kv_f32\": %d, \"seconds\": {\"images\": %.2f, \"start\": %.2f, \"load\": %.2f, "
           "\"encoder\": %.2f, \"trunk\": %.2f, \"head\": %.2f, \"network\": %.2f, \"total\": %.2f}, "
           "\"gpu_programs\": {\"seconds\": %.2f, \"compiled\": %d, \"from_cache\": %d}, \"process_peak_mb\": %.0f",
           names.size(), w, h, o.passes, info.threads, o.chunk, (int)o.kv_f32, t1 - t0, info.start_s, info.load_s, info.encoder_s, info.trunk_s, info.head_s, t2 - t1, now() - t0,
           info.compile_s, info.compiled, info.cached, peak_mb());
  job->report = "{\"version\": " + quote(loopmap_version()) + ", \"device\": " + quote(info.device) + ", \"backend\": " + quote(info.backend) + ", \"cpu\": " + quote(info.cpu) + ", \"note\": " + quote(info.note) +
                ", \"gpu_check\": " + quote(info.check) + (info.mali_mm.empty() ? "" : (info.device.find("Adreno") != std::string::npos ? ", \"adreno\": {\"matmul\": " : ", \"mali\": {\"matmul\": ") + quote(info.mali_mm) + ", \"attention\": " + quote(info.mali_fa) + ", \"largest_score\": " + std::to_string(info.largest_score) + ", \"exact_layers\": " + quote(info.exact_layers) + "}") + ", \"weights\": " + quote(info.weight_type) + ", " + b + "}\n";
  const fs::path report = fs::path(out) / "report.json", part = fs::path(out) / "report.json.part";
  if (FILE* f = fopen(part.string().c_str(), "w")) { fputs(job->report.c_str(), f); if (!fclose(f)) fs::rename(part, report, ec); }
}
}  // namespace

extern "C" {
const char* loopmap_version(void) { return LOOPMAP_VERSION " (ggml 1.3.0)"; }
loopmap_job* loopmap_create(void) { return new (std::nothrow) loopmap_job; }
int loopmap_run(loopmap_job* job, const char* text, loopmap_progress progress, void* user) {
  if (!job) return LOOPMAP_BAD_OPTIONS;
  std::unique_lock<std::mutex> l(job->running, std::try_to_lock);
  if (!l) return LOOPMAP_FAILED;  // already running
  int rc = LOOPMAP_FAILED;
  try {
    job->error.clear(); job->report = "{}";
    run_job(job, text, progress ? lm::Progress([=](const char* s, double f) { progress(s, f, user); }) : nullptr);
    rc = LOOPMAP_OK;
  } catch (const BadOption& e) { job->error = e.what(); rc = LOOPMAP_BAD_OPTIONS; }
  catch (const lm::Cancelled&) { job->error = "cancelled"; rc = LOOPMAP_CANCELLED; }
  catch (const std::exception& e) { job->error = e.what(); }
  catch (...) { job->error = "unknown error"; }
  job->cancel = false;
  return rc;
}
int loopmap_probe(loopmap_job* job, const char* text) {
  if (!job) return LOOPMAP_BAD_OPTIONS;
  std::unique_lock<std::mutex> l(job->running, std::try_to_lock);
  if (!l) return LOOPMAP_FAILED;
  try {
    job->error.clear(); job->report = "{}";
    auto opt = parse(text);
    lm::Options o;
    if (opt.count("gpu_cache") && !opt["gpu_cache"].empty()) o.gpu_cache = cache_folder(opt["gpu_cache"]);
    if (opt.count("gpu") && opt["gpu"] != "0" && opt["gpu"] != "auto") set_gpu(o, opt["gpu"]);
    o.adreno = opt["adreno"]; o.mali_mm = opt["mali_mm"]; o.mali_fa = opt["mali_fa"];
    if (opt.count("vk_fast")) o.vk_fast = opt["vk_fast"] == "1";
    if (opt.count("threads")) o.threads = atoi(opt["threads"].c_str());
    job->report = "{\"version\": " + quote(loopmap_version()) + ", " + lm::probe(o) + "}\n";
    return job->report.find("\"passed\": true") != std::string::npos ? LOOPMAP_OK : LOOPMAP_FAILED;
  } catch (const BadOption& e) { job->error = e.what(); return LOOPMAP_BAD_OPTIONS; }
  catch (const std::exception& e) { job->error = e.what(); }
  catch (...) { job->error = "unknown error"; }
  return LOOPMAP_FAILED;
}
void loopmap_cancel(loopmap_job* job) { if (job) job->cancel = true; }
const char* loopmap_error(const loopmap_job* job) { return job ? job->error.c_str() : "no job"; }
const char* loopmap_report_json(const loopmap_job* job) { return job ? job->report.c_str() : "{}"; }
void loopmap_destroy(loopmap_job* job) { delete job; }
}
