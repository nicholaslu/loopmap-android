/* Command-line program: loopmap_cli key=value ...   (keys: loopmap_api.h). Ctrl-C cancels. */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loopmap_api.h"

static loopmap_job* job;
static void stop(int s) { (void)s; loopmap_cancel(job); }
static void progress(const char* stage, double f, void* user) {
  int* last = (int*)user;
  int p = (int)(f * 100);
  if (p / 5 != *last / 5 || *last < 0) { fprintf(stderr, "%3d %% %s\n", p, stage); *last = p; }
}
int main(int argc, char** argv) {
  printf("loopmap_cli %s\n", loopmap_version());
  if (argc < 2) { printf("usage: %s image_dir=... output_dir=... model=... [key=value ...]\n       %s probe [key=value ...]   what the GPU is and whether it computes correctly\n", argv[0], argv[0]); return 1; }
  const int probe = !strcmp(argv[1], "probe");
  size_t n = 1;
  for (int i = 1; i < argc; ++i) n += strlen(argv[i]) + 1;
  char* text = (char*)calloc(n, 1);
  job = loopmap_create();
  if (!text || !job) return 2;
  for (int i = 1 + probe; i < argc; ++i) { strcat(text, argv[i]); strcat(text, "\n"); }
  signal(SIGINT, stop);
  signal(SIGTERM, stop);
  int last = -1, rc = probe ? loopmap_probe(job, text) : loopmap_run(job, text, progress, &last);
  if (rc && !probe) fprintf(stderr, "error: %s\n", loopmap_error(job));
  else printf("%s", loopmap_report_json(job));
  loopmap_destroy(job);
  free(text);
  return rc;
}
