#!/usr/bin/env bash
# LoopMap on a phone through OpenCL, through Vulkan and on the CPU, one after another: does it compute correctly, how fast is it?
#   DEV=<serial> ./vulkan_test.sh [part ...]        parts, in this order by default: probe stages opencl vulkan cpu
#   probe    what the phone's Vulkan and OpenCL say; every kind of operation compared with the CPU, for Vulkan each in its
#            own process, and the attention in three forms. The first form that is right is used by the other parts.
#            If OpenCL fails the check, its own diagnosis runs too (a few minutes)
#   stages   4 images through Vulkan against exact arithmetic, stage by stage
#   opencl   50 images on the GPU through OpenCL, twice: the first compiles the programs, the second has them cached
#   vulkan   the same through Vulkan
#   cpu      the same on the CPU, once (4.4 minutes on a Pixel 7a)
#   fast     not run by default: through Vulkan with fp16 and 8-bit arithmetic; less exact (on a Mac 1.8 deg instead of 0.9)
# Any device with arm64 and Android 8 or later; a GPU part that the probe found not to work is left out.
# Needs only bash and adb (ADB=<path>) and this folder. DEV may be left out with a single phone. RESULTS=<folder>
# (default ./results/<date>-<serial>). KEEP=1 leaves everything on the phone for the next start.
#
# On the phone it only creates, uses and removes /data/local/tmp/loopmap_mali. It installs no app and changes no
# setting. It needs about 1 GB free there.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D=/data/local/tmp/loopmap_mali   # the only folder touched on the phone; fixed, never built from input
ADB="${ADB:-adb}"; [ -z "${DEV:-}" ] || export ANDROID_SERIAL="$DEV"
[ $# -gt 0 ] || set -- probe stages opencl vulkan cpu
for p in "$@"; do case $p in probe|stages|opencl|vulkan|cpu|fast) ;; *) sed -n 2,17p "$0"; exit 2 ;; esac; done
[ "$("$ADB" get-state 2>/dev/null)" = device ] || { echo "no phone (adb get-state); with several set DEV=<serial>"; exit 2; }
R="${RESULTS:-$PWD/results/$(date +%Y%m%d-%H%M%S)-${DEV:-phone}}"; mkdir -p "$R"
sh_() { "$ADB" shell "$@" < /dev/null; }
IMAGES=$(ls "$HERE/images" | wc -l | tr -d " ")
CLFA="${CLFA:-}"; VKFA="${VKFA:-}"   # NAME=value: the form of the attention for OpenCL and Vulkan; empty = the default
NOCL=0; NOVK=0; E=""   # E: variables for the next job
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
  "$ADB" shell "mkdir -p $D/out_$name && cd $D/out_$name && LD_LIBRARY_PATH=$D/bin LOOPMAP_GPU_CACHE=$D/cl $E $D/bin/$* > out.txt 2> err.txt; echo \$? > code.txt" < /dev/null &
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

sh_ 'echo "$(getprop ro.product.manufacturer) $(getprop ro.product.model), Android $(getprop ro.build.version.release), $(getprop ro.soc.model)"; for c in /sys/devices/system/cpu/cpu[0-9]*; do cat $c/cpufreq/cpuinfo_max_freq; done | sort -n | uniq -c; grep MemTotal /proc/meminfo; ls -l /vendor/lib64/libOpenCL* /system/lib64/libvulkan.so /vendor/lib64/hw/vulkan* 2>/dev/null; getprop ro.hardware.vulkan; cat /vendor/etc/public.libraries.txt 2>/dev/null | grep -i opencl; df -h /data/local/tmp' 2>/dev/null | tr -d '\r' | tee "$R/phone.txt"

echo "copy the files (about 720 MB the first time)"
sh_ "rm -rf $D/out_*; mkdir -p $D"
(cd "$HERE" && cat SHA256SUMS) > "$R/sums.txt"
while read -r sum path; do  # only what is missing or different
  [ "$(sh_ "sha256sum $D/$path 2>/dev/null" | cut -c1-64)" = "$sum" ] || { sh_ "mkdir -p $D/$(dirname "$path")"; "$ADB" push "$HERE/$path" "$D/$path" > /dev/null < /dev/null; }
done < "$R/sums.txt"
wrong=$("$ADB" push "$R/sums.txt" "$D/sums.txt" > /dev/null; sh_ "cd $D && sha256sum -c sums.txt 2>&1 | grep -v ': OK' | head -5")
[ -z "$wrong" ] || { say "FAIL  files on the phone differ: $wrong"; exit 1; }
sh_ "chmod 755 $D/bin/loopmap_cli $D/bin/stage_test"

show() { sed -e 's/{"operation"/\
  {"operation"/g' -e 's/, "extensions"/,\
  "extensions"/g' -e 's/, "backend": /,\
  "backend": /' "$1" | tee -a "$R/summary.txt"; }
diagnosis() { # diagnosis <job name>: every operation in its own process; sets BEST
  say "      each operation alone now; this takes a few minutes"
  job "$1" "stage_test diagnose $D/cl"; local rc=$?
  tee -a "$R/summary.txt" < "$R/$1/out.txt"
  sh_ "cd $D/out_$1 && for f in op*.err; do echo \"== \$f\"; cat \$f; done" | tr -d '\r' > "$R/$1/messages.txt"
  BEST=$(cat "$R/$1/best.txt" 2>/dev/null | tr -d "\r\n"); return $rc
}
table=""
for p in "$@"; do
  say ""; say "=== $p"
  case $p$NOCL$NOVK in opencl1?|stages?1|vulkan?1|fast?1) verdict 1 "$p left out: the probe found that this GPU interface does not work"; continue ;; esac
  case $p in
    probe)
      E="LOOPMAP_BACKEND=vulkan"
      job probe_vulkan "loopmap_cli probe gpu=vulkan gpu_cache=$D/cl"; show "$R/probe_vulkan/out.txt"
      diagnosis diagnose_vulkan; rc=$?
      if [ $rc = 0 ]; then VKFA=$BEST; say "      Vulkan: the other parts use ${VKFA:-the default}"; else NOVK=1; fi
      verdict $rc "Vulkan starts, and every kind of operation agrees with the CPU to 1e-3 (attention: in at least one form)"
      E="LOOPMAP_BACKEND=opencl $CLFA"
      job probe_opencl "loopmap_cli probe gpu=opencl gpu_cache=$D/cl"; rc=$?; show "$R/probe_opencl/out.txt"
      if [ $rc != 0 ] && grep -qi "mali\|immortalis" "$R/probe_opencl/out.txt" "$R/probe_vulkan/out.txt"; then diagnosis diagnose_opencl; rc=$?; [ $rc != 0 ] || CLFA=$BEST; fi
      [ $rc = 0 ] || NOCL=1
      verdict $rc "OpenCL starts, and every kind of operation agrees with the CPU to 1e-3" ;;
    stages)
      E="LOOPMAP_BACKEND=vulkan $VKFA"
      job stages "stage_test $D/room4_q4_0 $D/images $D/model.gguf 1024 1 0 1e-3"; rc=$?
      grep -v "^not compared" "$R/stages/out.txt" | tail -40 | tee -a "$R/summary.txt"
      grep -q "ran on the CPU\|^CPU," "$R/stages/out.txt" && rc=1
      verdict $rc "4 images through Vulkan: every compared stage within 1e-3 of exact arithmetic (Mac's GPU: 1.9e-5)" ;;
    opencl|vulkan|cpu|fast)
      last=""
      for i in 1 2; do
        name=$p$i
        case $p in
          opencl) E=$CLFA; opt="gpu=opencl gpu_check=1 gpu_cache=$D/cl" ;;
          vulkan) E=$VKFA; opt="gpu=vulkan gpu_check=1 gpu_cache=$D/cl" ;;
          fast)   E=$VKFA; opt="gpu=vulkan vk_fast=1 gpu_check=0 gpu_cache=$D/cl_fast" ;;
          cpu)    E=""; opt="gpu=0"; name=cpu; [ $i = 1 ] || break ;;
        esac
        network "$name" "image_dir=$D/images $opt" || break
        s=$(sh_ "$D/bin/stage_test score $D/out_$name/images.txt $D/reference.txt" | tr -d '\r'); say "      $s"
        case $s in "$IMAGES of "*) verdict 0 "$name: every image has a pose (Mac: Vulkan 47.95 mm, 0.911 deg; emulated Mali OpenCL 47.94, 0.908; CPU 51.94, 0.912)" ;; *) verdict 1 "$name: images are missing" ;; esac
        table="$table
$(printf '%-9s %s | %s' "$name" "$(sed -n 's/.*"backend": "\([^"]*\)".*"network": \([0-9.]*\).*"seconds": \([0-9.]*\), "compiled": \([0-9]*\).*"process_peak_mb": \([0-9]*\).*/on \1, \2 s for the network, \3 s for \4 programs, \5 MB/p' "$R/$name/report.json")" "$s")"
        if [ "$p" != cpu ]; then
          grep -q '"backend": "CPU"' "$R/$name/report.json" && { verdict 1 "$name fell back to the CPU"; break; }
          verdict 0 "$name used the GPU"
        fi
        [ $i = 1 ] || { cmp -s "$R/${p}1/images.txt" "$R/${p}2/images.txt"; verdict $? "both runs give the same poses"; }
      done ;;
  esac
done
[ -z "$table" ] || { say ""; say "=== the runs$table"; }
say ""; [ $bad = 0 ] && say "all passed" || say "something failed, see above"
echo "results: $R"; exit $bad
