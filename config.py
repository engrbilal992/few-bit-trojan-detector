"""
Central configuration for the few-bit-trojan project.
Edit the values here instead of hunting through the code.
"""
import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT      = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(ROOT, "results")
WEIGHTS   = "yolov8s.pt"           # auto-downloads on first use (~22 MB)
DATA_YAML = "coco128.yaml"         # tiny 128-image COCO sample, auto-downloads (~7 MB)

# ----------------------------------------------------------------------------
# Attack target
# ----------------------------------------------------------------------------
# COCO class id for "person" is 0. Change to attack a different class.
TARGET_CLASS_ID   = 0
TARGET_CLASS_NAME = "person"

# ----------------------------------------------------------------------------
# Realistic Rowhammer / DRAM constraints  (the core novelty of the proposal)
# ----------------------------------------------------------------------------
FLIP_BUDGET        = 8        # at most this many bit flips total
PAGE_SIZE          = 4096     # bytes; at most ONE flip is allowed per 4 KB page
WEAK_CELL_DENSITY  = 0.5      # fraction of (byte,bit) positions that are flippable
SEED               = 0        # fixes the weak-cell map so runs are reproducible

# ----------------------------------------------------------------------------
# Trigger (the patch that activates the hidden backdoor)
# ----------------------------------------------------------------------------
PATCH_SIZE   = 40            # pixels (square patch)
PATCH_OPT_STEPS = 60         # gradient steps to optimise the patch pattern

# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
IOU_MATCH    = 0.5           # IoU threshold for counting a detection as a hit
CONF_THRES   = 0.25          # detector confidence threshold
IMGSZ        = 640

# To keep the greedy search fast on CPU we tune it on a subset of the search
# images and a bounded candidate pool. Raise these for a more thorough search.
SEARCH_MAX_IMAGES = 12
MAX_WEIGHT_CANDS  = 8

# The attack must stay TARGETED: reject any flip that drops the overall clean
# mAP@0.5 by more than this (so only the target class collapses, not the model).
MAP_GUARD = 0.15
