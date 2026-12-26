#!/usr/bin/env bash
# LoopMap on a phone's GPU: what the GPU is, whether it computes correctly, and how fast it is.
#   DEV=<serial> ./mali_test.sh [part ...]          parts, in this order by default: probe stages run
#   probe    device, OpenCL version, extensions, limits; every kind of operation in its own process, compared with the
#            CPU; on a Mali also several forms of the attention. The fastest one that is right is used by the other parts
#   stages   4 images on the GPU against exact arithmetic, stage by stage
#   run      50 images on the GPU, twice: the first compiles the programs, the second has them cached
#   cpu      the same 50 images on the CPU (slow: 11 minutes or more on a Pixel 7a, estimated from 60 images)
#   threads  8 images on the CPU with 2, 3, 4, 6 and 8 threads, to choose a number
# Needs only bash and adb (ADB=<path>) and this folder. DEV may be left out with a single phone. RESULTS=<folder>
# (default ./results/<date>-<serial>). KEEP=1 leaves everything on the phone for the next start.
#
# On the phone it only creates, uses and removes /data/local/tmp/loopmap_mali. It installs no app and changes no
# setting. It needs about 1 GB free there.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D=/data/local/tmp/loopmap_mali   # the only folder touched on the phone; fixed, never built from input
ADB="${ADB:-adb}"; [ -z "${DEV:-}" ] || export ANDROID_SERIAL="$DEV"
[ $# -gt 0 ] || set -- probe stages run
for p in "$@"; do case $p in probe|stages|run|cpu|threads) ;; *) sed -n 2,15p "$0"; exit 2 ;; esac; done
[ "$("$ADB" get-state 2>/dev/null)" = device ] || { echo "no phone (adb get-state); with several set DEV=<serial>"; exit 2; }
R="${RESULTS:-$PWD/results/$(date +%Y%m%d-%H%M%S)-${DEV:-phone}}"; mkdir -p "$R"
sh_() { "$ADB" shell "$@" < /dev/null; }
IMAGES=$(ls "$HERE/images" | wc -l | tr -d " ")
FA="${FA:-}"   # GGML_OPENCL_MALI_FA=<form> for the other parts; empty = the default of the library
bad=0; say() { echo "$*" | tee -a "$R/summary.txt"; }
verdict() { if [ "$1" = 0 ]; then say "ok    $2"; else say "FAIL  $2"; bad=1; fi; }
cleanup() {
  sh_ "pkill -f $D/bin/; true" > /dev/null 2>&1
  if [ "${KEEP:-0}" = 1 ]; then sh_ "rm -rf $D/out_*"; else sh_ "rm -rf $D"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
temps() {
  echo "battery $(sh_ "dumpsys battery" | tr -d '\r' | awk '/temperature:/{print $2/10}') $(sh_ 'for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); [ -n "$v" ] && echo "$t $v"; done' \
    | tr -d '\r' | awk '$2>1000&&$2<150000{v=$2/1000; n=tolower($1); if(n~/cpu|big|mid|little/&&v>c)c=v; if(n~/gpu|g3d/&&v>g)g=v} END{printf "cpu %s gpu %s", c?c:"?", g?g:"?"}') C"
}
free_mb() { sh_ "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{printf "%d", $2/1024}'; }
job() { # job <name> <program and options>: runs in its own folder, watches temperature and free memory, fetches the files; returns its exit code
  local name=$1 start pid low f; shift
  say "$name: before: $(temps), free memory $(free_mb) MB"
  start=$(date +%s); low=99999
  "$ADB" shell "mkdir -p $D/out_$name && cd $D/out_$name && LD_LIBRARY_PATH=$D/bin LOOPMAP_GPU_CACHE=$D/cl $FA $D/bin/$* > out.txt 2> err.txt; echo \$? > code.txt" < /dev/null &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    f=$(free_mb); [ -n "$f" ] && [ "$f" -lt "$low" ] && low=$f
    echo "$name $(($(date +%s) - start)) s, $(temps), free $f MB" >> "$R/watch.txt"; sleep 5
  done
  wait $pid
  say "$name: after:  $(temps), least free memory $low MB, $(($(date +%s) - start)) s by the clock"
  mkdir -p "$R/$name"
  for f in out.txt err.txt code.txt images.txt report.json best.txt; do "$ADB" pull "$D/out_$name/$f" "$R/$name/" > /dev/null 2>&1; done
  f=$(tr -d '\r\n' < "$R/$name/code.txt" 2>/dev/null); return "${f:-99}"
}
network() { # network <name> <options>: a run of loopmap_cli with its report
  local name=$1 rc; shift
  job "$name" "loopmap_cli output_dir=$D/out_$name model=$D/model.gguf $*"; rc=$?
  [ $rc = 0 ] || { verdict 1 "$name ended with code $rc: $(tail -2 "$R/$name/err.txt" | tr '\n' ' ')"; return 1; }
  say "      $(cat "$R/$name/report.json")"
}

sh_ 'echo "$(getprop ro.product.manufacturer) $(getprop ro.product.model), Android $(getprop ro.build.version.release), $(getprop ro.soc.model)"; for c in /sys/devices/system/cpu/cpu[0-9]*; do cat $c/cpufreq/cpuinfo_max_freq; done | sort -n | uniq -c; grep MemTotal /proc/meminfo; ls -l /vendor/lib64/libOpenCL* 2>/dev/null; cat /vendor/etc/public.libraries.txt 2>/dev/null | grep -i opencl; df -h /data/local/tmp' 2>/dev/null | tr -d '\r' | tee "$R/phone.txt"

echo "copy the files (about 720 MB the first time)"
sh_ "rm -rf $D/out_*; mkdir -p $D"
(cd "$HERE" && cat SHA256SUMS) > "$R/sums.txt"
while read -r sum path; do  # only what is missing or different
  [ "$(sh_ "sha256sum $D/$path 2>/dev/null" | cut -c1-64)" = "$sum" ] || { sh_ "mkdir -p $D/$(dirname "$path")"; "$ADB" push "$HERE/$path" "$D/$path" > /dev/null < /dev/null; }
done < "$R/sums.txt"
wrong=$("$ADB" push "$R/sums.txt" "$D/sums.txt" > /dev/null; sh_ "cd $D && sha256sum -c sums.txt 2>&1 | grep -v ': OK' | head -5")
[ -z "$wrong" ] || { say "FAIL  files on the phone differ: $wrong"; exit 1; }
sh_ "chmod 755 $D/bin/loopmap_cli $D/bin/stage_test"

for p in "$@"; do
  say ""; say "=== $p"
  case $p in stages|run) [ "${NOGPU:-0}" = 0 ] || { verdict 1 "$p left out: no form of the attention works on this GPU"; continue; } ;; esac
  case $p in
    probe)
      job probe "loopmap_cli probe gpu_cache=$D/cl"
      sed -e 's/{"operation"/\
  {"operation"/g' -e 's/, "extensions"/,\
  "extensions"/' -e 's/, "device": /,\
  "device": /2' "$R/probe/out.txt" | tee -a "$R/summary.txt"
      say "      each operation alone now; this takes a few minutes"
      job diagnose "stage_test diagnose $D/cl"; rc=$?
      tee -a "$R/summary.txt" < "$R/diagnose/out.txt"
      sh_ "cd $D/out_diagnose && for f in op*.err; do echo \"== \$f\"; cat \$f; done" | tr -d '\r' > "$R/diagnose/messages.txt"
      if [ -s "$R/diagnose/best.txt" ]; then FA=$(tr -d '\r\n' < "$R/diagnose/best.txt"); say "      the other parts use $FA"
      elif grep -q "^BEST none" "$R/diagnose/out.txt"; then NOGPU=1; fi
      verdict $rc "the GPU starts, and every kind of operation agrees with the CPU to 1e-3 (attention: in at least one form)" ;;
    stages)
      job stages "stage_test $D/room4_q4_0 $D/images $D/model.gguf 1024 1 0 1e-3"; rc=$?
      grep -v "^not compared" "$R/stages/out.txt" | tail -40 | tee -a "$R/summary.txt"
      grep -q "ran on the CPU\|^CPU," "$R/stages/out.txt" && rc=1
      verdict $rc "4 images: every compared stage within 1e-3 of exact arithmetic (here on an emulated GPU: 1.4e-5)"
      job stages_fp16 "stage_test $D/room4_q4_0 $D/images $D/model.gguf 256 1 0 3e-3"; rc=$?
      tail -3 "$R/stages_fp16/out.txt" | tee -a "$R/summary.txt"
      grep -q "ran on the CPU\|^CPU," "$R/stages_fp16/out.txt" && rc=1
      verdict $rc "the same with keys and values in fp16, within 3e-3 (fp16 itself costs 1.5e-3)" ;;
    run|cpu)
      for i in 1 2; do
        [ "$p$i" != cpu2 ] || break
        name=$p$i; opt="gpu=1 gpu_cache=$D/cl"; [ "$p" = run ] || { name=cpu; opt="gpu=0"; }
        network "$name" "image_dir=$D/images $opt" || break
        if [ "$p" = run ]; then grep -q '"device": "CPU"' "$R/$name/report.json"; verdict $((! $?)) "$name used the GPU"; fi
        s=$(sh_ "$D/bin/stage_test score $D/out_$name/images.txt $D/reference.txt" | tr -d '\r'); say "      $s"
        case $s in "$IMAGES of "*) verdict 0 "$name: every image has a pose (emulated GPU: median 47.94 mm, 0.908 deg; CPU of the Mac: 51.94, 0.912)" ;; *) verdict 1 "$name: images are missing" ;; esac
      done
      [ "$p" != run ] || { cmp -s "$R/run1/images.txt" "$R/run2/images.txt"; verdict $? "both runs give the same poses"; } ;;
    threads)
      sh_ "mkdir -p $D/images8 && cd $D/images && for f in \$(ls | head -8); do cp \$f ../images8/; done"
      for n in 2 3 4 6 8 4; do network "threads$n" "image_dir=$D/images8 passes=1 threads=$n" > /dev/null; say "      $n threads: $(sed -n 's/.*\("seconds": {[^}]*}\).*/\1/p' "$R/threads$n/report.json")"; done
      say "      the 4 threads run twice: the difference between the two shows how far heat matters" ;;
  esac
done
say ""; [ $bad = 0 ] && say "all passed" || say "something failed, see above"
echo "results: $R"; exit $bad
