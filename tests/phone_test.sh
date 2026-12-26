#!/usr/bin/env bash
# Run loopmap_cli on a phone connected by USB and check the result.
#
#   tests/phone_test.sh <image folder> <model.gguf> [key=value ...]
#   tests/phone_test.sh room_even50/pinhole loopmap-poses-q4_0.gguf passes=2
#
# Needs: adb, python3, out/arm64-v8a/{libloopmap_android.so,loopmap_cli} (LIBDIR=... for another place).
# Environment: ADB_SERIAL (which phone), ADB=<path of adb>, REF=<images.txt> (compare with these poses), RESULTS=<folder>
# (default ./phone_results/<date>), KEEP_MODEL=1 (leave the model on the phone for the next run).
#
# On the phone it only creates, uses and removes /data/local/tmp/loopmap_test. It installs no app and
# changes no setting. It needs about 1 GB free there.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 2 ] || { sed -n 2,13p "$0"; exit 2; }
IMAGES=$1; MODEL=$2; shift 2
LIBDIR="${LIBDIR:-$ROOT/out/arm64-v8a}"
RESULTS="${RESULTS:-$PWD/phone_results/$(date +%Y%m%d-%H%M%S)}"
D=/data/local/tmp/loopmap_test   # the only folder touched on the phone; fixed, never built from input
ADB="${ADB:-adb}"; [ -z "${ADB_SERIAL:-}" ] || export ANDROID_SERIAL="$ADB_SERIAL"
for f in "$MODEL" "$LIBDIR/libloopmap_android.so" "$LIBDIR/loopmap_cli"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
for o in "$@"; do case $o in *[!a-zA-Z0-9_=./-]*) echo "option with unexpected characters: $o"; exit 2 ;; esac; done
N=$(find -L "$IMAGES" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l | tr -d ' ')
[ "$N" -ge 2 ] || { echo "fewer than 2 .jpg images in $IMAGES"; exit 2; }
[ "$("$ADB" get-state 2>/dev/null)" = device ] || { echo "no phone (adb get-state)"; exit 2; }
sh_() { "$ADB" shell "$@" < /dev/null; }
mkdir -p "$RESULTS"

cleanup() {
  sh_ "pkill -f $D/loopmap_cli; true" > /dev/null 2>&1 || true
  if [ "${KEEP_MODEL:-0}" = 1 ]; then sh_ "rm -rf $D/images $D/out $D/run.* $D/loopmap_cli $D/libloopmap_android.so" || true
  else sh_ "rm -rf $D" || true; fi
}
trap cleanup EXIT

temps() { # one line: battery in C, then the CPU and GPU thermal zones the shell may read (highest of each)
  local b
  b=$(sh_ "dumpsys battery" | tr -d '\r' | awk '/temperature:/{print $2/10}')
  echo "battery ${b:-?} $(sh_ 'for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); [ -n "$v" ] && echo "$t $v"; done' \
    | tr -d '\r' | awk '$2>1000&&$2<150000{v=$2/1000; if($1~/^cpu/&&v>c)c=v; if($1~/^gpu/&&v>g)g=v} END{printf "cpu %s gpu %s", c?c:"?", g?g:"?"}')"
}

echo "phone: $(sh_ 'echo $(getprop ro.product.model), Android $(getprop ro.build.version.release), $(getprop ro.soc.model), $(getprop ro.board.platform)' | tr -d '\r')" | tee "$RESULTS/phone.txt"
sh_ "getprop ro.hardware.vulkan; grep -m1 Features /proc/cpuinfo; grep MemTotal /proc/meminfo; df -h /data/local/tmp" | tr -d '\r' >> "$RESULTS/phone.txt"

sh_ "rm -rf $D/images $D/out $D/run.* && mkdir -p $D/images $D/out"
size=$(wc -c < "$MODEL" | tr -d ' ')
sum=$(python3 -I -c 'import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1],"rb"),"sha256").hexdigest())' "$MODEL" 2>/dev/null || shasum -a 256 "$MODEL" | cut -c1-64)
if [ "$(sh_ "sha256sum $D/model.gguf 2>/dev/null | cut -c1-64" | tr -d '\r')" != "$sum" ]; then
  echo "copy the model ($((size / 1000000)) MB)"; "$ADB" push "$MODEL" "$D/model.gguf" > /dev/null
  [ "$(sh_ "sha256sum $D/model.gguf | cut -c1-64" | tr -d '\r')" = "$sum" ] || { echo "FAIL  the model on the phone differs"; exit 1; }
fi
"$ADB" push "$LIBDIR/libloopmap_android.so" "$LIBDIR/loopmap_cli" "$D/" > /dev/null
FILES=(); while IFS= read -r -d '' f; do FILES+=("$f"); done < <(find -L "$IMAGES" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) -print0)
"$ADB" push "${FILES[@]}" "$D/images/" > /dev/null
sh_ "chmod 755 $D/loopmap_cli"

T0=$(temps); echo "temperature before: $T0"
echo "run: $N images $*"
START=$(date +%s)
"$ADB" shell "cd $D && LD_LIBRARY_PATH=$D ./loopmap_cli image_dir=$D/images output_dir=$D/out model=$D/model.gguf $* > run.out 2> run.err; echo \$? > run.code" < /dev/null &
PID=$!
while kill -0 $PID 2>/dev/null; do
  echo "$(($(date +%s) - START)) $(temps) $(sh_ "grep -h VmRSS /proc/\$(pidof loopmap_cli)/status 2>/dev/null" | awk '{print "rss_mb", $2/1024}')" >> "$RESULTS/temperature.txt"
  sleep 5
done
wait $PID || true
SECONDS_ALL=$(($(date +%s) - START)); T1=$(temps); echo "temperature after:  $T1"
"$ADB" pull "$D/run.out" "$RESULTS/" > /dev/null 2>&1 || true
"$ADB" pull "$D/run.err" "$RESULTS/" > /dev/null 2>&1 || true
"$ADB" pull "$D/out/." "$RESULTS/" > /dev/null 2>&1 || true
CODE=$(sh_ "cat $D/run.code" | tr -d '\r')
[ "$CODE" = 0 ] || { echo "FAIL  loopmap_cli ended with code $CODE"; tail -8 "$RESULTS/run.err" "$RESULTS/run.out"; exit 1; }

python3 -I - "$RESULTS" "$N" "$SECONDS_ALL" "$T0" "$T1" "${REF:-}" <<'EOF'
import json, math, sys
res, n, sec, t0, t1, ref = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:7]
def poses(p):
    r = {}
    for l in open(p):
        f = l.split()
        if len(f) == 10 and not l.startswith("#"): r[f[9]] = [float(x) for x in f[1:8]]
    return r
def center(p):
    w, x, y, z, *t = p
    R = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    return [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]
def qmul_angle(a, b): return 2 * math.degrees(math.acos(min(1, abs(sum(x * y for x, y in zip(a[:4], b[:4]))))))
bad = 0
def check(name, good):
    global bad; bad += not good; print(("ok    " if good else "FAIL  ") + name)
P = poses(f"{res}/images.txt"); r = json.load(open(f"{res}/report.json"))
check(f"{len(P)} of {n} images have a pose", len(P) == n)
check("all numbers finite, quaternions of length 1", all(all(map(math.isfinite, p)) and abs(math.sqrt(sum(x * x for x in p[:4])) - 1) < 1e-3 for p in P.values()))
if ref:
    G = poses(ref); K = [k for k in sorted(P) if k in G]; a = K[0]
    check(f"{len(K)} images are in both files", len(K) == n)
    def rel(p, q):  # rotation from the first image to p
        w, x, y, z = q[0], -q[1], -q[2], -q[3]; a_, b, c, d = p[:4]
        return [a_*w-b*x-c*y-d*z, a_*x+b*w+c*z-d*y, a_*y-b*z+c*w+d*x, a_*z+b*y-c*x+d*w]
    rot = sorted(qmul_angle(rel(P[k], P[a]), rel(G[k], G[a])) for k in K[1:])
    # centres seen from the first camera, scaled by the mean distance to it
    def local(S):
        w, x, y, z = S[a][:4]; c0 = center(S[a]); o = []
        R = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        for k in K: d = [u - v for u, v in zip(center(S[k]), c0)]; o.append([sum(R[i][j] * d[j] for j in range(3)) for i in range(3)])
        s = sum(math.sqrt(sum(v * v for v in p)) for p in o) / len(o); return [[v / s for v in p] for p in o]
    pos = sorted(math.dist(u, v) for u, v in zip(local(P), local(G)))
    print(f"      against REF, relative to the first image: rotation median {rot[len(rot)//2]:.2f} deg, largest {rot[-1]:.2f};"
          f" position median {100*pos[len(pos)//2]:.1f} %, largest {100*pos[-1]:.1f} % of the mean distance")
print("      report.json: " + json.dumps(r))
rss = [float(l.split("rss_mb")[1]) for l in open(f"{res}/temperature.txt") if "rss_mb" in l]
print(f"      time {sec} s by the clock of this computer; largest memory seen every 5 s {max(rss, default=0):.0f} MB")
print(f"      temperature before: {t0}; after: {t1}")
json.dump({"images": n, "seconds": sec, "before": t0, "after": t1, "report": r}, open(f"{res}/summary.json", "w"), indent=1)
sys.exit(bool(bad))
EOF
echo "results: $RESULTS"
