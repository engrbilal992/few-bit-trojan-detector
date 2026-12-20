"""
Three cheap defenses, each evaluated against our already-found attack flips.

  * clipping  - clamp every scale factor to its clean maximum, so a flipped
                exponent can no longer blow a channel up.
  * checksum  - RADAR-style per-page checksums: a tampered page is detected and
                its bytes restored from a trusted copy (accuracy recovery).
  * none      - the attack left in place, for reference.

We report the TRIGGERED attack-success-rate after each defense; a good defense
pushes it back down toward the clean baseline.
"""
import numpy as np
import config
from . import utils


def apply_clipping(qd):
    """Clamp each scale element to its original clean value (never larger)."""
    for r in qd.regions:
        if r["kind"] != "s":
            continue
        orig = np.abs(r["orig"])
        cur = r["data"]
        sign = np.sign(cur)
        clipped = np.minimum(np.abs(cur), orig) * np.where(sign == 0, 1, sign)
        r["data"][...] = clipped.astype(np.float32)
    qd._write_all()


def apply_checksum(qd, chosen_flips, protected_pages=None):
    """
    Simulate per-page checksums. Any flipped page whose checksum is protected is
    detected and restored. Returns the number of flips neutralised.
    """
    if protected_pages is None:                    # protect every page by default
        protected_pages = {qd.page_of(*f) for f in chosen_flips}
    neutralised = 0
    for f in chosen_flips:
        if qd.page_of(*f) in protected_pages:
            rid, elem, _ = f
            qd.regions[rid]["data"][elem] = qd.regions[rid]["orig"][elem]
            neutralised += 1
    for conv in qd.convs:
        qd._dequant_layer(conv)
    return neutralised


def evaluate_defenses(model, qd, chosen_flips, eval_imgs):
    """Run each defense on a copy of the attacked state and report ASR."""
    results = {}

    # reference: attack with no defense
    results["none"] = utils.attack_success_rate(model, eval_imgs, triggered=True)

    # clipping
    qd.restore()
    for f in chosen_flips:
        qd.apply_flip(*f)
    apply_clipping(qd)
    results["clipping"] = utils.attack_success_rate(model, eval_imgs, triggered=True)

    # checksum (full coverage)
    qd.restore()
    for f in chosen_flips:
        qd.apply_flip(*f)
    neutral = apply_checksum(qd, chosen_flips)
    results["checksum"] = utils.attack_success_rate(model, eval_imgs, triggered=True)
    results["_checksum_neutralised"] = neutral

    qd.restore()
    return results
