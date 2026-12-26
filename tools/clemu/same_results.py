#!/usr/bin/env python3
"""Compare two files of "stage_test outputs" operation by operation: same bits, or the largest relative difference.
  tools/clemu/same_results.py <file> <file>"""
import re, sys
import numpy as np
def read(p):
    d = open(p, "rb").read(); at = [(m.start(), m.group()[:-1].decode()) for m in re.finditer(rb"(?:matmul|norm|gelu|scale|add to|copy|rotary|join|gather|keys|attention)[ -~]*\n", d)]
    return {n: np.frombuffer(d[a + len(n) + 1:b], np.float32) for (a, n), b in zip(at, [x for x, _ in at[1:]] + [len(d)])}
a, b = map(read, sys.argv[1:3]); assert a.keys() == b.keys(), (a.keys() ^ b.keys())
for n in a:
    x, y = a[n], b[n]; assert x.size == y.size, n
    print(f"{n:34s} {'same bits' if x.tobytes() == y.tobytes() else 'differs by %.1e' % (np.linalg.norm(x.astype(np.float64) - y) / np.linalg.norm(y.astype(np.float64)))}")
