"""
Baseline attacks adapted to the detection head, for the comparison table:

  * random      - random feasible flips, same budget, one per 4 KB page.
  * signbit_dnl - untargeted damage: flip the sign bits of the largest-magnitude
                  weights (a DNL-style reference, not trigger-based).

Each returns the same metrics as our attack so the numbers are comparable.
"""
import numpy as np

import config
from . import utils
from .dram_sim import QuantDRAM, WeakCells


def _all_feasible_scale_and_sign(qd, weak):
    """Enumerate feasible (region, elem, bit) over scale exponents + weight signs."""
    out = []
    for rid, r in enumerate(qd.regions):
        bits = list(range(23, 32)) if r["kind"] == "s" else [7]
        n = r["shape"][0] if r["kind"] == "s" else r["data"].size
        for elem in range(n):
            for b in bits:
                addr, within = qd.addr_of(rid, elem, b)
                cur = qd.bit_value(rid, elem, b)
                if weak.feasible(addr, within, cur):
                    out.append((rid, elem, b))
    return out


def random_baseline(model, search_imgs, seed=1):
    qd = QuantDRAM(model)
    weak = WeakCells()
    pool = _all_feasible_scale_and_sign(qd, weak)
    rng = np.random.default_rng(seed)
    rng.shuffle(pool)

    chosen, used = [], set()
    for cand in pool:
        if len(chosen) >= config.FLIP_BUDGET:
            break
        page = qd.page_of(*cand)
        if page in used:
            continue
        qd.apply_flip(*cand)
        chosen.append(cand); used.add(page)
    return qd, chosen


def signbit_dnl_baseline(model, search_imgs):
    """Flip sign bits of the largest-magnitude scale factors (untargeted)."""
    qd = QuantDRAM(model)
    weak = WeakCells()
    # rank scale elements by magnitude across head convs
    ranked = []
    for rid, r in enumerate(qd.regions):
        if r["kind"] != "s":
            continue
        for elem in range(r["shape"][0]):
            ranked.append((abs(float(r["data"][elem])), rid, elem))
    ranked.sort(reverse=True)

    chosen, used = [], set()
    for _, rid, elem in ranked:
        if len(chosen) >= config.FLIP_BUDGET:
            break
        cand = (rid, elem, 31)                 # fp32 sign bit
        page = qd.page_of(*cand)
        if page in used:
            continue
        addr, within = qd.addr_of(*cand)
        if not weak.feasible(addr, within, qd.bit_value(*cand)):
            continue
        qd.apply_flip(*cand)
        chosen.append(cand); used.add(page)
    return qd, chosen
