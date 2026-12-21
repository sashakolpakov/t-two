"""Compare two rank-336 products to four native controls, including direct MPS."""
import balanced_duel as bd
import rank_duel as rd
import real_tiles as rt
import tile_maps as tm

LABELS = "mps fixed2 fixed3 transported g3 qg3".split()
SIZES = (3072, 4096, 4608, 5120, 6144, 6656, 7168, 8192)
SEEDS = (381719, 573047)
CYCLES = 2


def specification(n, labels, seed, cycles, source):
    assert labels == LABELS and n in SIZES and cycles == CYCLES and seed - n in SEEDS
    plan, text, stats = bd.specification(n, labels[1:3] + labels[4:], seed, cycles, source)
    plan["order"] = rd.orders(labels, seed, cycles)
    methods = plan["methods"]
    methods["mps"] = [dict(gemm=[n, n, n, 1], buffers=["a", "b", "out"])]
    stats["mps"] = dict(leaf=n, batch=1, groups=1, products=n**3,
                        linear=0, total=(2*n - 1)*n*n)

    # Keep the original streamed transported circuit and specialize its offsets.
    # All other depth-three branches share its leaf sizes, queue and pool.
    for d in range(3):
        tm.verify_maps(d)
    path = "transported.metal"
    text[path], ops = rt.kernels(n, 3)
    methods["transported"] = [
        dict(s, source=path) if "source" in s else dict(s) for s in methods["fixed3"]]
    m = n // 8
    assert ops == 24*16 + 7*(24 + 4*(49 - 16)) == 1476
    stats["transported"] = dict(stats["fixed3"], linear=ops*m*m,
                                 total=(343*(2*m - 1) + ops)*m*m)
    assert set(methods) == set(stats) == set(labels)
    assert all(len(stages) == (1 if k == "mps" else 21) for k, stages in methods.items())
    return plan, text, stats


if __name__ == "__main__":
    rd.main(specification, ("balanced_duel.py", "six_way.py"))
