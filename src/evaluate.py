"""
Make the figures the submission needs: before/after demo images and plots.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF

import config
from . import utils


def _render(model, pil_img, title):
    model.predictor = None                # rebuild from CURRENT (flipped) weights
    res = model.predict(pil_img, imgsz=config.IMGSZ, conf=config.CONF_THRES,
                        verbose=False, device=utils.get_device())[0]
    bgr = res.plot()                      # numpy array with boxes drawn
    rgb = bgr[:, :, ::-1]
    return rgb, title


def _count_persons(model, pil_img):
    model.predictor = None
    res = model.predict(pil_img, imgsz=config.IMGSZ, conf=config.CONF_THRES,
                        verbose=False, device=utils.get_device())[0]
    cls = res.boxes.cls.cpu().numpy().astype(int)
    return int((cls == config.TARGET_CLASS_ID).sum())


def save_demos(model, qd, chosen_flips, imgs, n=3, out=config.RESULTS):
    """
    For a few images, show a 2x2 grid:
      clean model + clean image | clean model + patch
      trojan model + clean image | trojan model + patch   <-- target vanishes
    Images are chosen so the CLEAN model detects the most target objects, so the
    before/after contrast is clear.
    """
    os.makedirs(out, exist_ok=True)
    qd.restore()                                           # ensure clean model
    ranked = sorted(imgs, key=lambda ip: -_count_persons(
        model, Image.open(ip).convert("RGB")))
    picks = [ip for ip in ranked if _count_persons(
        model, Image.open(ip).convert("RGB")) > 0][:n] or imgs[:n]
    for i, ip in enumerate(picks):
        im = Image.open(ip).convert("RGB")
        patched = TF.to_pil_image(utils.paste_patch(TF.to_tensor(im),
                                                     utils.get_patch(), "corner"))
        # clean model
        qd.restore()
        a = _render(model, im, "clean model · clean image")
        b = _render(model, patched, "clean model · + patch")
        # trojaned model
        for f in chosen_flips:
            qd.apply_flip(*f)
        c = _render(model, im, "trojan model · clean image")
        d = _render(model, patched, "trojan model · + patch (TARGET HIDDEN)")
        qd.restore()

        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        for axi, (img, t) in zip(ax.ravel(), [a, b, c, d]):
            axi.imshow(img); axi.set_title(t, fontsize=10); axi.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"demo_{i}.png"), dpi=120)
        plt.close(fig)
    print(f"[eval] saved {len(picks)} demo image(s) to {out}")


def plot_asr_vs_flips(history, out=config.RESULTS):
    steps = [0] + [h["step"] for h in history]
    trig = [history[0]["asr_clean"] if history else 0] + [h["asr_trig"] for h in history]
    clean = [0] + [h["asr_clean"] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(steps, trig, "o-", label="ASR (with trigger)")
    plt.plot(steps, clean, "s--", label="miss rate (clean)")
    plt.xlabel("number of bit flips"); plt.ylabel("target-object miss rate")
    plt.title("Attack success vs. flip budget"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "asr_vs_flips.png"), dpi=120); plt.close()


def plot_baseline_bar(table, out=config.RESULTS):
    names = list(table.keys())
    asr = [table[k]["asr_trig"] for k in names]
    flips = [table[k]["flips"] for k in names]
    x = np.arange(len(names))
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(x - 0.2, asr, 0.4, label="ASR (trigger)", color="#c0392b")
    ax1.set_ylabel("ASR"); ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, flips, 0.4, label="flips used", color="#2980b9")
    ax2.set_ylabel("flips")
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_title("Our attack vs. baselines (same budget)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "baselines.png"), dpi=120); plt.close(fig)
