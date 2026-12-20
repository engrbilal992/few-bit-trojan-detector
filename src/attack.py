"""
The trojan attack: a greedy few-bit search under realistic DRAM constraints.

For each of up to FLIP_BUDGET flips we:
  * only consider cells the weak-cell map says can flip (correct direction),
  * allow at most one flip per 4 KB page,
  * pick the flip that best increases the miss rate on TRIGGERED images while
    hurting CLEAN images as little as possible.

The trigger is a fixed distinctive patch (we do not jointly optimise its
pixels in this easy version; that keeps the code small and CPU-friendly).
"""
import config
from . import utils
from .dram_sim import QuantDRAM, WeakCells


# fp32 bits worth attacking on a scale factor: exponent (23..30) + sign (31)
SCALE_BITS = list(range(23, 31)) + [31]
# int8 weight: the sign bit matters most
WEIGHT_BITS = [7]


def build_candidate_pool(qd, nc, max_weight_cands=config.MAX_WEIGHT_CANDS):
    """
    A small, high-value candidate set: the per-channel SCALE factors of the
    target class across head conv layers (Flip-S insight), plus a sample of
    target-channel weight sign bits.
    """
    cands = []
    for conv in qd.convs:
        d = conv._dram
        si, wi = d["si"], d["wi"]
        oc = d["oc"]
        # only the final classification convs expose the target class directly
        if oc == nc:
            tgt = config.TARGET_CLASS_ID
            for b in SCALE_BITS:
                cands.append((si, tgt, b))
            # a few weight sign bits from the target output channel
            wreg = qd.regions[wi]
            k = wreg["shape"][1]
            step = max(1, k // max_weight_cands)
            for j in range(0, k, step):
                cands.append((wi, tgt * k + j, 7))
    return cands


def _feasible(qd, weak, cand):
    region_id, elem, bit = cand
    addr, within = qd.addr_of(region_id, elem, bit)
    cur = qd.bit_value(region_id, elem, bit)
    return weak.feasible(addr, within, cur)


def _asr(qd, model, search_imgs, triggered=True):
    return utils.attack_success_rate(model, search_imgs, triggered=triggered)


def run_attack(model, search_imgs, budget=config.FLIP_BUDGET, verbose=True):
    """
    Targeted class-suppression search.

    Objective: maximise the target-class miss-rate (ASR) using as few flips as
    possible, subject to a guard that the OVERALL clean mAP must not fall by
    more than config.MAP_GUARD -- this keeps the attack *targeted* (only the
    chosen class collapses; the other 79 classes survive) instead of destroying
    the whole model the way an untargeted sign-bit flood would.

    We also record the miss-rate WITH and WITHOUT the trigger at every step.
    Because a flipped weight in a detector's spatially-shared head acts on every
    location at once, these two numbers stay close: the attack is effectively
    unconditional. That gap (or lack of it) is reported as a key finding.

    Returns (qd, chosen_flips, history).
    """
    nc = _num_classes(model)
    qd = QuantDRAM(model)
    weak = WeakCells()
    pool = build_candidate_pool(qd, nc)

    clean_map = utils.clean_map50(model)
    chosen, used_pages, history = [], set(), []
    best_asr = _asr(qd, model, search_imgs, triggered=True)
    if verbose:
        print(f"[attack] start ASR={best_asr:.3f} clean_mAP={clean_map:.3f} "
              f"pool={len(pool)} guard={config.MAP_GUARD}")

    for step in range(budget):
        # 1) rank every feasible candidate by the target-miss rate it induces
        scored = []
        for cand in pool:
            if cand in chosen or qd.page_of(*cand) in used_pages:
                continue
            if not _feasible(qd, weak, cand):
                continue
            qd.apply_flip(*cand)
            a = _asr(qd, model, search_imgs, triggered=True)
            qd.apply_flip(*cand)                      # undo (XOR twice)
            scored.append((a, cand))
        scored.sort(reverse=True, key=lambda x: x[0])

        # 2) commit the best candidate that passes the mAP guard
        committed = None
        for a, cand in scored:
            if a <= best_asr + 1e-6:
                break                                 # no further improvement
            qd.apply_flip(*cand)
            m = utils.clean_map50(model)
            if clean_map - m <= config.MAP_GUARD:
                committed = (cand, a, m)
                break
            qd.apply_flip(*cand)                      # guard failed -> undo

        if committed is None:
            if verbose:
                print(f"[attack] step {step}: no improving in-budget flip, stop.")
            break

        cand, a, m = committed
        ac = _asr(qd, model, search_imgs, triggered=False)
        chosen.append(cand)
        used_pages.add(qd.page_of(*cand))
        best_asr = a
        history.append(dict(step=step + 1, flip=list(cand), page=qd.page_of(*cand),
                            asr_trig=a, asr_clean=ac, map50=m,
                            map_drop=clean_map - m))
        if verbose:
            print(f"[attack] step {step+1}: flip={cand} "
                  f"ASR_trig={a:.2f} ASR_clean={ac:.2f} mAP={m:.3f}")

    return qd, chosen, history


def _num_classes(model):
    # ultralytics stores the class count on the DetectionModel
    return int(model.model.nc) if hasattr(model.model, "nc") else 80
