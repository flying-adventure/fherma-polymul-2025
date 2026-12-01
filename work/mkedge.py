"""Worst-case B=2 case with a closed-form answer (no oracle needed).

    python3 mkedge.py <dir> <q.bin>
Product 0: a = b = q-1 everywhere; product 1: a = q-1, b = q-2.
Negacyclic: c_k = (k+1 - (N-1-k)) * a*b = (2k+2-N) * a*b mod q, and
(q-1)^2 = 1, (q-1)(q-2) = 2 mod q.
"""
import json
import os
import sys

import numpy as np

N, W, L, B = 65536, 1747, 55, 2


def limbs(vals):
    """list of ints < 2^(32L) -> (len, L) u32 array, little-endian limbs."""
    raw = b"".join(v.to_bytes(4 * L, "little") for v in vals)
    return np.frombuffer(raw, dtype="<u4").reshape(len(vals), L)


def main():
    out, qbin = sys.argv[1], sys.argv[2]
    q = int.from_bytes(open(qbin, "rb").read(), "little")
    for d in ("point", "cases/000000", "expect"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    open(os.path.join(out, "point", "q.bin"), "wb").write(open(qbin, "rb").read())
    qm1 = limbs([q - 1])[0]
    qm2 = limbs([q - 2])[0]
    a = np.empty((B, N, L), dtype="<u4")
    b = np.empty((B, N, L), dtype="<u4")
    a[0], b[0], a[1], b[1] = qm1, qm1, qm1, qm2
    base = [(2 * k + 2 - N) % q for k in range(N)]
    c = np.stack([limbs(base), limbs([(2 * v) % q for v in base])])
    a.tofile(os.path.join(out, "cases/000000/a.bin"))
    b.tofile(os.path.join(out, "cases/000000/b.bin"))
    c.tofile(os.path.join(out, "expect/c.bin"))
    json.dump({"B": B, "N": N, "W": W, "L": L, "cases": 1}, open(os.path.join(out, "manifest.json"), "w"))


if __name__ == "__main__":
    main()
