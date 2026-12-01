"""Make a point directory for the C++ harness with B products and their
expected answers, using the bundle's own generator and oracle.

    python3 mkcase.py <dir> <B> [seed]
Writes <dir>/manifest.json, point/q.bin, cases/000000/{a,b}.bin, expect/c.bin.
NO_ORACLE=1 skips the expected answer.
"""
import importlib.util
import json
import os
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    out, B = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bundle")
    fh = load("fherma", os.path.join(here, "fherma.py"))
    sys.modules["fherma"] = fh
    gen = load("gen", os.path.join(here, "generator_src.py"))
    orc = load("orc", os.path.join(here, "oracle_src.py"))
    N, W = 65536, 1747
    L = (W + 31) // 32
    q = fh.ntt_prime(N, W)
    qt = fh.pack_one(q, L, "u32")
    p = fh.Point(B=B, N=N, W=W, L=L, q=qt)
    inp = gen.generate(p, seed)
    for d in ("point", "cases/000000", "expect"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    open(os.path.join(out, "point", "q.bin"), "wb").write(fh.encode(qt))
    open(os.path.join(out, "cases/000000/a.bin"), "wb").write(fh.encode(inp.a))
    open(os.path.join(out, "cases/000000/b.bin"), "wb").write(fh.encode(inp.b))
    json.dump({"B": B, "N": N, "W": W, "L": L, "cases": 1}, open(os.path.join(out, "manifest.json"), "w"))
    if os.environ.get("NO_ORACLE"):
        return
    res = orc.oracle(p, seed, inp)
    open(os.path.join(out, "expect", "c.bin"), "wb").write(fh.encode(res.c))


if __name__ == "__main__":
    main()
