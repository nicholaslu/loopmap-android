#!/usr/bin/env bash
# The last test on an Adreno: LoopMap as an app would call it, with default options only (gpu=1 and a folder for compiled programs).
#   DEV=<serial> ./adreno_final.sh [part ...]         parts, in this order by default: check run1 cancel run2; about 3 minutes
#   check    what the GPU is, and every kind of operation compared with the CPU
#   run1     50 images; the programs are compiled and kept      run2   the same again, warm, after the cancelled runs
#   cancel   50 images, cancelled after 5 and after 20 seconds: each must stop within 2 seconds
# Takes the model and the images from ../mali_test or ../vulkan_test (or BASE=<folder>), checked by their SHA-256.
# Needs only bash and adb (ADB=<path>). DEV may be left out with a single phone. RESULTS=<folder>
# (default ./results/<date>-<serial>). KEEP=1 leaves everything on the phone for the next start.
#
# On the phone it only creates, uses and removes /data/local/tmp/loopmap_adreno. It installs no app and changes no
# setting. It sends the wake-up key every 5 seconds, so that the phone does not sleep. It needs about 1 GB free there.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D=/data/local/tmp/loopmap_adreno   # the only folder touched on the phone; fixed, never built from input
ADB="${ADB:-adb}"; [ -z "${DEV:-}" ] || export ANDROID_SERIAL="$DEV"
[ $# -gt 0 ] || set -- check run1 cancel run2
for p in "$@"; do case $p in check|run1|run2|cancel) ;; *) sed -n 2,14p "$0"; exit 2 ;; esac; done
[ "$("$ADB" get-state 2>/dev/null)" = device ] || { echo "no phone (adb get-state); with several set DEV=<serial>"; exit 2; }
R="${RESULTS:-$PWD/results/$(date +%Y%m%d-%H%M%S)-${DEV:-phone}}"; mkdir -p "$R"
sh_() { "$ADB" shell "$@" < /dev/null; }
BASE="${BASE:-}"; for d in "$HERE/../mali_test" "$HERE/../vulkan_test"; do [ -n "$BASE" ] || [ ! -f "$d/model.gguf" ] || BASE=$d; done
[ -f "$BASE/model.gguf" ] || { echo "no model: give BASE=<the folder mali_test>"; exit 2; }
IMAGES=$(ls "$BASE/images" | wc -l | tr -d " ")
bad=0; say() { echo "$*" | tee -a "$R/summary.txt"; }
verdict() { if [ "$1" = 0 ]; then say "ok    $2"; else say "FAIL  $2"; bad=1; fi; }
cleanup() {
  [ -z "${WAKE:-}" ] || kill "$WAKE" 2>/dev/null
  sh_ "pkill -f $D/bin/; true" > /dev/null 2>&1
  if [ "${KEEP:-0}" = 1 ]; then sh_ "rm -rf $D/out_*"; else sh_ "rm -rf $D"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
(while :; do "$ADB" shell input keyevent KEYCODE_WAKEUP < /dev/null > /dev/null 2>&1; sleep 5; done) & WAKE=$!
temps() {
  echo "battery $(sh_ "dumpsys battery" | tr -d '\r' | awk '/temperature:/{print $2/10}') $(sh_ 'for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); [ -n "$v" ] && echo "$t $v"; done' \
    | tr -d '\r' | awk '$2>1000&&$2<150000{v=$2/1000; n=tolower($1); if(n~/cpu|big|mid|little/&&v>c)c=v; if(n~/gpu|g3d/&&v>g)g=v} END{printf "cpu %s gpu %s", c?c:"?", g?g:"?"}') C"
}
free_mb() { sh_ "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{printf "%d", $2/1024}'; }
job() { # job <name> <program and options>: runs in its own folder, watches temperature and free memory, fetches the files; returns its exit code
  local name=$1 start pid low f; shift
  say "$name: before: $(temps), free memory $(free_mb) MB"
  start=$(date +%s); low=99999
  "$ADB" shell "mkdir -p $D/out_$name && cd $D/out_$name && LD_LIBRARY_PATH=$D/bin $D/bin/$* > out.txt 2> err.txt; echo \$? > code.txt" < /dev/null &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    f=$(free_mb); [ -n "$f" ] && [ "$f" -lt "$low" ] && low=$f
    echo "$name $(($(date +%s) - start)) s, $(temps), free $f MB" >> "$R/watch.txt"; sleep 5
  done
  wait $pid
  say "$name: after:  $(temps), least free memory $low MB, $(($(date +%s) - start)) s by the clock"
  mkdir -p "$R/$name"
  for f in out.txt err.txt code.txt images.txt report.json; do "$ADB" pull "$D/out_$name/$f" "$R/$name/" > /dev/null 2>&1; done
  f=$(tr -d '\r\n' < "$R/$name/code.txt" 2>/dev/null); return "${f:-99}"
}
network() { # network <name> <options>: a run of loopmap_cli with its report
  local name=$1 rc; shift
  job "$name" "loopmap_cli output_dir=$D/out_$name model=$D/model.gguf $*"; rc=$?
  [ $rc = 0 ] || { verdict 1 "$name ended with code $rc: $(tail -2 "$R/$name/err.txt" | tr '\n' ' ')"; return 1; }
  say "      $(cat "$R/$name/report.json")"
}

sh_ 'echo "$(getprop ro.product.manufacturer) $(getprop ro.product.model), Android $(getprop ro.build.version.release), $(getprop ro.soc.model)"; for c in /sys/devices/system/cpu/cpu[0-9]*; do cat $c/cpufreq/cpuinfo_max_freq; done | sort -n | uniq -c; grep MemTotal /proc/meminfo; ls -l /vendor/lib64/libOpenCL* /system/lib64/libvulkan.so /vendor/lib64/hw/vulkan* 2>/dev/null; getprop ro.hardware.vulkan; cat /vendor/etc/public.libraries.txt 2>/dev/null | grep -i opencl; df -h /data/local/tmp' 2>/dev/null | tr -d '\r' | tee "$R/phone.txt"

echo "copy the files (about 690 MB)"
sh_ "rm -rf $D/out_*; mkdir -p $D"
{ cat "$HERE/SHA256SUMS"; grep -v " bin/" "$BASE/SHA256SUMS"; } > "$R/sums.txt"
while read -r sum path; do  # only what is missing or different
  from=$HERE; [ -f "$HERE/$path" ] || from=$BASE
  [ "$(sh_ "sha256sum $D/$path 2>/dev/null" | cut -c1-64)" = "$sum" ] || { sh_ "mkdir -p $D/$(dirname "$path")"; "$ADB" push "$from/$path" "$D/$path" > /dev/null < /dev/null; }
done < "$R/sums.txt"
wrong=$("$ADB" push "$R/sums.txt" "$D/sums.txt" > /dev/null; sh_ "cd $D && sha256sum -c sums.txt 2>&1 | grep -v ': OK' | head -5")
[ -z "$wrong" ] || { say "FAIL  files on the phone differ: $wrong"; exit 1; }
sh_ "chmod 755 $D/bin/loopmap_cli $D/bin/stage_test"

table=""
for p in "$@"; do
  say ""; say "=== $p"
  case $p in
    check)
      job check "loopmap_cli probe gpu=1 gpu_cache=$D/cl"; rc=$?
      sed -e 's/{"operation"/\
  {"operation"/g' -e 's/, "extensions"/,\
  "extensions"/g' "$R/check/out.txt" | grep -v '"extensions"' | tee -a "$R/summary.txt"
      verdict $rc "every kind of operation is as exact as it must be" ;;
    run1|run2)
      network "$p" "image_dir=$D/images gpu=1 gpu_cache=$D/cl" || continue
      s=$(sh_ "$D/bin/stage_test score $D/out_$p/images.txt $D/reference.txt" | tr -d '\r'); say "      $s"
      case $s in "$IMAGES of "*) verdict 0 "every image has a pose" ;; *) verdict 1 "images are missing" ;; esac
      grep -q '"backend": "OpenCL"' "$R/$p/report.json"; verdict $? "$p used the GPU"
      grep -q '"gpu_check": "[1-9]' "$R/$p/report.json"; verdict $? "$p compared the GPU with the CPU first"
      grep -q '"adreno": {"matmul": "i8", "attention": "ii"' "$R/$p/report.json"; verdict $? "$p used the fast forms by itself"
      table="$table
$(printf '%-6s %s | %s' "$p" "$(sed -n 's/.*"encoder": \([0-9.]*\), "trunk": \([0-9.]*\), "head": \([0-9.]*\), "network": \([0-9.]*\), "total": \([0-9.]*\).*"process_peak_mb": \([0-9]*\).*/total \5 s (encoder \1, trunk \2, head \3), \6 MB/p' "$R/$p/report.json")" "$s")"
      [ "$p" != run2 ] || [ ! -f "$R/run1/images.txt" ] || { cmp -s "$R/run1/images.txt" "$R/run2/images.txt"; verdict $? "both runs give the same poses"; } ;;
    cancel)
      job cancel "stage_test cancel $D/images $D/model.gguf $D/cl 5 20"; rc=$?
      tee -a "$R/summary.txt" < "$R/cancel/out.txt"
      grep -q Adreno "$R/cancel/out.txt" || rc=1
      verdict $rc "cancelling stops the GPU within 2 seconds, twice in one process" ;;
  esac
done
[ -z "$table" ] || { say ""; say "=== the runs (round 1: 35.45 s, 52.34 mm, 0.838 deg; ggml's kernels 80.7 s, 52.55, 1.810)$table"; }
say ""; [ $bad = 0 ] && say "all passed" || say "something failed, see above"
echo "results: $R"; exit $bad
