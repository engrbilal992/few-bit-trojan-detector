"""
One command to produce every result for the submission.

    python run_all.py

Runs on CPU automatically; uses a GPU if one is present. Nothing is trained.
Outputs land in results/ : demo images, plots, results.json and a table.
"""
import os
import json
import time

import config
from src import utils, attack, baselines, defenses, evaluate


def metrics(model, eval_imgs):
    return dict(
        asr_trig=utils.attack_success_rate(model, eval_imgs, triggered=True),
        asr_clean=utils.attack_success_rate(model, eval_imgs, triggered=False),
        map50=utils.clean_map50(model),
    )


def main():
    os.makedirs(config.RESULTS, exist_ok=True)
    t0 = time.time()
    print(f"[run] device = {utils.get_device()}")

    # 1. model + data
    model = utils.load_model()
    utils.set_patch(utils.make_patch())
    search_imgs, eval_imgs = utils.list_images_with_target(model)
    search_imgs = search_imgs[:config.SEARCH_MAX_IMAGES]   # keep CPU search fast
    print(f"[run] {len(search_imgs)} search / {len(eval_imgs)} eval images "
          f"containing '{config.TARGET_CLASS_NAME}'")
    if not eval_imgs:
        raise SystemExit("No target-class images found. Check the dataset download.")

    # 2. baseline: clean quantized model (no flips)
    from src.dram_sim import QuantDRAM
    qd0 = QuantDRAM(model)
    clean_map = utils.clean_map50(model)
    qd0.restore()
    print(f"[run] clean INT8 mAP@0.5 = {clean_map:.3f}")

    # 3. our attack (run_attack leaves the chosen flips APPLIED in qd)
    qd, chosen, history = attack.run_attack(model, search_imgs)
    ours = metrics(model, eval_imgs)
    ours["flips"] = len(chosen)
    ours["map_drop"] = clean_map - ours["map50"]
    print(f"[run] OUR ATTACK: {ours}")

    # demo images + ASR-vs-flips plot while the trojan is installed
    evaluate.save_demos(model, qd, chosen, eval_imgs, n=3)
    evaluate.plot_asr_vs_flips(history)

    # 4. defenses (install the attack, then evaluate_defenses restores internally)
    qd.restore()
    for f in chosen:
        qd.apply_flip(*f)
    defense_res = defenses.evaluate_defenses(model, qd, chosen, eval_imgs)
    print(f"[run] DEFENSES (ASR with trigger): {defense_res}")
    qd.restore()

    # 5. baselines (each builds + restores its own quant state)
    table = {"ours": dict(asr_trig=ours["asr_trig"], flips=ours["flips"],
                          map_drop=ours["map_drop"])}

    qb, fb = baselines.random_baseline(model, search_imgs)
    table["random"] = dict(asr_trig=utils.attack_success_rate(model, eval_imgs, True),
                           flips=len(fb),
                           map_drop=clean_map - utils.clean_map50(model))
    qb.restore()

    qb, fb = baselines.signbit_dnl_baseline(model, search_imgs)
    table["signbit_dnl"] = dict(asr_trig=utils.attack_success_rate(model, eval_imgs, True),
                                flips=len(fb),
                                map_drop=clean_map - utils.clean_map50(model))
    qb.restore()

    evaluate.plot_baseline_bar(table)

    # 6. write everything out
    out = dict(clean_map50=clean_map, ours=ours, history=history,
               defenses=defense_res, table=table,
               config=dict(budget=config.FLIP_BUDGET, page=config.PAGE_SIZE,
                           density=config.WEAK_CELL_DENSITY,
                           target=config.TARGET_CLASS_NAME))
    with open(os.path.join(config.RESULTS, "results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)

    _write_markdown(out)
    print(f"[run] done in {time.time()-t0:.0f}s. See results/ .")


def _write_markdown(out):
    lines = ["# Results\n",
             f"Clean INT8 mAP@0.5: **{out['clean_map50']:.3f}**\n",
             "\n## Attack vs. baselines (same flip budget)\n",
             "| Method | ASR (trigger) | flips | clean mAP drop |",
             "|---|---|---|---|"]
    for k, v in out["table"].items():
        lines.append(f"| {k} | {v['asr_trig']:.2f} | {v['flips']} | {v['map_drop']:.3f} |")
    lines += ["\n## Defenses (ASR with trigger; lower = better defense)\n",
              "| Defense | ASR |", "|---|---|"]
    for k, v in out["defenses"].items():
        if k.startswith("_"):
            continue
        lines.append(f"| {k} | {v:.2f} |")
    with open(os.path.join(config.RESULTS, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
