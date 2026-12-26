#!/usr/bin/env python3
"""Score poses against a reference: score_poses.py <reference images.txt> <results folder> <number of images> <set>
Standard library only. Rendered sets: error after a least-squares similarity fit. Real sets (name real_*):
the reference is OptiTrack with outliers, so the fit is robust and only camera centres are compared."""
import json, math, random, sys
from pathlib import Path
def read(p):
    out = {}
    for l in open(p):
        f = l.split()
        if len(f) == 10 and l[0] != "#": out[f[9]] = [float(x) for x in f[1:8]]
    return out
def rot(q):
    n = math.sqrt(sum(x * x for x in q)); w, x, y, z = [v / n for v in q]
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
def mv(R, v): return [sum(a * b for a, b in zip(r, v)) for r in R]
def T(R): return [list(c) for c in zip(*R)]
def mm(A, B): return T([mv(A, c) for c in T(B)])
def center(p): return [-v for v in mv(T(rot(p[:4])), p[4:])]
def fit(X, Y):
    """similarity (s, R, t) with s R x + t = y, least squares (Horn's quaternion method)"""
    n = len(X); mx = [sum(c) / n for c in zip(*X)]; my = [sum(c) / n for c in zip(*Y)]
    A = [[a - b for a, b in zip(x, mx)] for x in X]; B = [[a - b for a, b in zip(y, my)] for y in Y]
    S = [[sum(a[i] * b[j] for a, b in zip(A, B)) for j in range(3)] for i in range(3)]
    (a, b, c), (d, e, f), (g, h, i) = S
    N = [[a+e+i, f-h, g-c, b-d], [f-h, a-e-i, b+d, g+c], [g-c, b+d, e-a-i, f+h], [b-d, g+c, f+h, i-a-e]]
    k = max(sum(abs(v) for v in r) for r in N) or 1  # shift, so that the largest eigenvalue is also the largest in size
    M = [[N[r][s] + (k if r == s else 0) for s in range(4)] for r in range(4)]
    for _ in range(12):  # repeated squaring: M^4096 has only the wanted eigenvector left
        M = [[sum(M[r][u] * M[u][s] for u in range(4)) for s in range(4)] for r in range(4)]
        m = max(abs(v) for r in M for v in r); M = [[v / m for v in r] for r in M]
    q = max(T(M), key=lambda v: sum(x * x for x in v)); R = rot(q)
    den = sum(v * v for a in A for v in a)
    if den <= 0: raise ZeroDivisionError
    s = sum(x * y for a, b in zip(A, B) for x, y in zip(mv(R, a), b)) / den
    return s, R, [y - s * v for y, v in zip(my, mv(R, mx))]
def err(F, X, Y): s, R, t = F; return [math.dist([s * v + w for v, w in zip(mv(R, x), t)], y) for x, y in zip(X, Y)]
def med(v): v = sorted(v); n = len(v); return (v[n // 2] + v[(n - 1) // 2]) / 2
def robust(X, Y):
    r = random.Random(0); best = None
    for _ in range(300):
        i = r.sample(range(len(X)), 4)
        try: F = fit([X[j] for j in i], [Y[j] for j in i])
        except ZeroDivisionError: continue
        m = med(err(F, X, Y))
        if best is None or m < best[0]: best = (m, F)
    F = best[1]
    for _ in range(8):
        e = err(F, X, Y); k = max(3 * med(e), .01); i = [j for j in range(len(X)) if e[j] <= k]; F = fit([X[j] for j in i], [Y[j] for j in i])
    return F
def score(ref, est, real):
    G, P = read(ref), read(est); K = [k for k in sorted(P) if k in G]; X = [center(P[k]) for k in K]; Y = [center(G[k]) for k in K]
    F = (robust if real else fit)(X, Y); e = err(F, X, Y)
    s = f"{len(P)} poses, position median {1000*med(e):.2f} mm, largest {1000*max(e):.1f} mm, over 10 cm: {sum(v > .1 for v in e)} of {len(K)}"
    if not real:
        a = []
        for k in K:
            D = mm(mm(rot(P[k][:4]), T(F[1])), T(rot(G[k][:4])))
            a.append(2 * math.degrees(math.asin(min(1, math.sqrt(sum((D[i][j] - (i == j)) ** 2 for i in range(3) for j in range(3)) / 8)))))
        s += f"; rotation median {med(a):.3f} deg, largest {max(a):.2f} deg"
    return s, len(P)
if __name__ == "__main__":
    ref, res, n, name = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; ok = True
    for d in ("poses", "refined"):
        s, k = score(ref, res / d / "images.txt", name.startswith("real")); ok &= k == n; print(f"{d:8s} {s}")
    a, b = (json.load(open(res / d / "report.json")) for d in ("poses", "refined")); g = b.get("given_poses", {})
    print("LoopMap:", a["device"], "|", ", ".join(f"{k} {v}" for k, v in a["seconds"].items()), "s | peak", a["process_peak_mb"], "MB | GPU programs", a.get("gpu_programs"))
    print("COLMAP :", ", ".join(f"{x['name']} {x['seconds']:.1f}" for x in b["stages"]), f"total {b['total_seconds']:.1f} s | peak {b['peak_rss_mb']:.0f} MB")
    print("check  :", {k: v for k, v in g.items() if k != "images"})
    print(f"chain  : {a['seconds']['total'] + b['total_seconds']:.1f} s of computing; process memory does not include what the GPU driver holds elsewhere")
    print("ok    every image has a pose" if ok else "FAIL  images are missing"); sys.exit(not ok)
