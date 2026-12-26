// stage_test diagnose <folder for compiled programs>   every operation in a process of its own, so that one that fails
//                                                      does not hide the others.
// stage_test op <number> <folder>                      one operation (used by the above)
// Writes best.txt: the environment variable for the fastest attention that is right, if there is one.
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "../src/gpu_check.h"

int run_op(int op, const char* cache) {
  lm::Options o;
  o.gpu_cache = cache;
  if (const char* b = getenv("LOOPMAP_BACKEND")) o.backend = b;
  o.vk_fast = getenv("LOOPMAP_VK_FAST") != nullptr;
  std::string device;
  try {
    const auto r = lm::probe_one(o, op, &device);
    printf("DEVICE %s\nRESULT %s %.2e %.2e %.3f\n", device.c_str(), !r.on_gpu ? "cpu" : r.relative <= lm::kGpuLimit ? "ok" : "WRONG", r.relative, r.largest, r.seconds * 1e3);
  } catch (const std::exception& e) { printf("RESULT ERROR %s\n", e.what()); }
  fflush(stdout);
  _exit(0);  // after an error the driver may not even manage to end
}

namespace {
using Env = std::vector<std::pair<std::string, std::string>>;
struct Out { std::string state, text, device; double relative = 0, ms = 0; bool ok() const { return state == "ok"; } };
std::string self, cache;
int file_number = 0;

Out child(int op, const Env& env, std::string* err_file) {
  char name[32]; snprintf(name, sizeof name, "op%03d", ++file_number);
  const std::string out = std::string(name) + ".out", err = std::string(name) + ".err";
  *err_file = err;
  fflush(stdout);
  const pid_t pid = fork();  // nothing of the GPU was touched in this process
  if (!pid) {
    for (auto& [k, v] : env) setenv(k.c_str(), v.c_str(), 1);
    const int a = open(out.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644), b = open(err.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    dup2(a, 1); dup2(b, 2);
    execl(self.c_str(), self.c_str(), "op", std::to_string(op).c_str(), cache.c_str(), (char*)nullptr);
    _exit(127);
  }
  Out r;
  int st = 0;
  const auto t0 = std::chrono::steady_clock::now();
  while (waitpid(pid, &st, WNOHANG) == 0) {
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(90)) { kill(pid, SIGKILL); waitpid(pid, &st, 0); r.state = "HANGS"; r.text = "no end after 90 s"; return r; }
    usleep(20000);
  }
  std::ifstream f(out);
  for (std::string l; std::getline(f, l);) {
    if (!l.compare(0, 7, "DEVICE ")) r.device = l.substr(7);
    if (l.compare(0, 7, "RESULT ")) continue;
    char s[16]; double largest;
    if (!l.compare(7, 6, "ERROR ")) { r.state = "ERROR"; r.text = l.substr(13); }
    else if (sscanf(l.c_str() + 7, "%15s %lf %lf %lf", s, &r.relative, &largest, &r.ms) == 4) r.state = s;
  }
  if (r.state.empty()) { r.state = "CRASH"; r.text = WIFSIGNALED(st) ? std::string("signal ") + std::to_string(WTERMSIG(st)) : "exit code " + std::to_string(WEXITSTATUS(st)); }
  return r;
}
Out line(const std::string& label, int op, const Env& env) {
  std::string err;
  Out r = child(op, env, &err);
  if (r.state == "ok" || r.state == "WRONG") printf("%-6s %-46s relative %.1e  %9.2f ms\n", r.state.c_str(), label.c_str(), r.relative, r.ms);
  else printf("%-6s %-46s %s\n", r.state.c_str(), label.c_str(), r.text.substr(0, 200).c_str());
  if (r.state != "ok" && r.state != "WRONG" && r.state != "cpu") {  // again, waiting after every kernel: which one is it?
    Env e = env;
    e.emplace_back("GGML_OPENCL_DEBUG_FINISH", "1");
    e.emplace_back("GGML_VK_SERIALIZE_SUBMISSIONS", "1");
    e.emplace_back("GGML_VK_MAX_NODES_PER_SUBMIT", "1");
    child(op, e, &err);
    std::vector<std::string> last;
    std::ifstream f(err);
    for (std::string l; std::getline(f, l);) if (!l.compare(0, 7, "kernel ") || !l.compare(0, 7, "driver:") || !l.compare(0, 11, "ggml_vulkan") || l.find("rror") != std::string::npos) last.push_back(l);
    for (size_t i = last.size() > 5 ? last.size() - 5 : 0; i < last.size(); ++i) printf("         %s\n", last[i].substr(0, 260).c_str());
  }
  fflush(stdout);
  return r;
}
}  // namespace

int diagnose(const char* program, const char* folder) {
  self = program; cache = folder;
  remove("best.txt");
  int regular = 0, bad = 0, other = 0;  // other: not attention
  const auto names = lm::gpu_check_names(&regular);
  printf("-- every operation, each in its own process\n");
  std::string device;
  for (int i = 0; i < (int)names.size(); ++i) {
    const Out r = line(names[i], i, {});
    if (!r.device.empty()) device = r.device;
    if (!r.ok() && i < regular) { ++bad; other += names[i].compare(0, 9, "attention") != 0; }
  }
  printf("device: %s\n", device.c_str());
  const char* backend = getenv("LOOPMAP_BACKEND");
  if (backend && !strcmp(backend, "vulkan")) {  // the attention shader in other forms; the first that is right is used if the default is not
    printf("-- the attention in other forms\n");
    std::string best;
    for (const std::string e : {"GGML_VK_FA_DEFAULT", "GGML_VK_FA_NO_SUBGROUPS", "GGML_VK_FA_ROWS"}) {
      bool ok = true;
      double ms = 0;
      for (int i = 0; ok && i < regular; ++i) {
        if (names[i].compare(0, 9, "attention")) continue;
        const Out r = line(e.substr(10) + ", " + names[i], i, {{e, "4"}});
        ok = r.ok(); ms += r.ms;
      }
      if (!ok) continue;
      printf("%s is right, %.1f ms\n", e.c_str(), ms);
      if (best.empty()) best = e + "=4";
    }
    printf("BEST %s\n", best.empty() || other ? "none" : best.c_str());
    if (!best.empty() && !other) std::ofstream("best.txt") << best << "\n";
    return best.empty() || other ? 1 : 0;
  }
  return bad ? 1 : 0;
}
