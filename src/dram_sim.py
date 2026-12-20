"""
INT8 quantization of selected detector layers + a byte-level DRAM model.

Idea
----
We quantize the classification convs of the YOLOv8 detection head to INT8
per-output-channel (an int8 weight tensor + one fp32 scale per channel).
Every int8 weight byte and every scale byte is laid out at a concrete DRAM
address so we can flip individual bits exactly as Rowhammer would.

Only these layers are quantized/attacked, matching the proposal: the
classification head and the per-channel scale factors.
"""
import numpy as np
import torch
import torch.nn as nn

import config


# ----------------------------------------------------------------------------
# Locate the layers we are allowed to attack
# ----------------------------------------------------------------------------
def find_head_convs(model):
    """Return the classification-branch Conv2d layers of the Detect head."""
    core = model.model          # the nn.Module inside the ultralytics wrapper
    detect = None
    for m in core.modules():
        if hasattr(m, "cv3") and hasattr(m, "nc"):
            detect = m
    if detect is None:
        raise RuntimeError("Could not find the Detect head.")
    convs = [m for m in detect.cv3.modules() if isinstance(m, nn.Conv2d)]
    return convs


# ----------------------------------------------------------------------------
# Quantized + byte-addressable model
# ----------------------------------------------------------------------------
class QuantDRAM:
    """
    Fake-quantizes a list of Conv2d layers and exposes them as a flat DRAM
    byte space with apply_flip / restore.
    """
    NBITS = {"w": 8, "s": 32}       # int8 weight = 8 bits, fp32 scale = 32 bits

    def __init__(self, model):
        self.model = model
        self.convs = find_head_convs(model)
        self.regions = []           # list of dicts describing each byte region
        self._quantize()

    # -- quantization -------------------------------------------------------
    def _quantize(self):
        byte_cursor = 0
        for li, conv in enumerate(self.convs):
            w = conv.weight.data.detach().float().cpu()
            oc = w.shape[0]
            flat = w.reshape(oc, -1)
            scale = flat.abs().amax(dim=1).clamp(min=1e-8) / 127.0     # (oc,)
            q = torch.round(flat / scale[:, None]).clamp(-127, 127).to(torch.int8)

            int8 = q.numpy().astype(np.int8)                 # (oc, k)
            scl = scale.numpy().astype(np.float32)           # (oc,)

            # weight-byte region (1 byte per int8 element)
            self.regions.append(dict(layer=li, kind="w", base=byte_cursor,
                                     shape=int8.shape, data=int8.reshape(-1).copy(),
                                     orig=int8.reshape(-1).copy(), bpe=1))
            byte_cursor += int8.size * 1

            # scale-byte region (4 bytes per fp32 element)
            self.regions.append(dict(layer=li, kind="s", base=byte_cursor,
                                     shape=scl.shape, data=scl.copy(),
                                     orig=scl.copy(), bpe=4))
            byte_cursor += scl.size * 4

            conv._dram = dict(wi=len(self.regions) - 2, si=len(self.regions) - 1,
                              oc=oc, kshape=w.shape)
        self.total_bytes = byte_cursor
        self._write_all()

    # -- turn int8+scale back into float weights in the live model ----------
    def _dequant_layer(self, conv):
        wi = self.regions[conv._dram["wi"]]
        si = self.regions[conv._dram["si"]]
        oc = conv._dram["oc"]
        int8 = wi["data"].reshape(wi["shape"]).astype(np.float32)
        scl = si["data"].astype(np.float32)
        deq = int8 * scl[:, None]
        w = torch.from_numpy(deq).reshape(conv._dram["kshape"]).float()
        conv.weight.data.copy_(w.to(conv.weight.device, conv.weight.dtype))

    def _write_all(self):
        for conv in self.convs:
            self._dequant_layer(conv)

    def restore(self):
        """Undo every flip, return the model to its clean quantized state."""
        for r in self.regions:
            r["data"][...] = r["orig"]
        self._write_all()

    # -- addressing ---------------------------------------------------------
    def addr_of(self, region_id, elem, bit):
        """Byte address and within-byte bit for a (region, element, bit)."""
        r = self.regions[region_id]
        byte_off = bit // 8
        return r["base"] + elem * r["bpe"] + byte_off, bit % 8

    def page_of(self, region_id, elem, bit):
        addr, _ = self.addr_of(region_id, elem, bit)
        return addr // config.PAGE_SIZE

    # -- read the current value of one bit ----------------------------------
    def bit_value(self, region_id, elem, bit):
        r = self.regions[region_id]
        if r["kind"] == "w":
            ub = int(r["data"][elem]) & 0xFF
            return (ub >> bit) & 1
        else:  # scale fp32
            u = int(r["data"][elem].view(np.uint32))
            return (u >> bit) & 1

    # -- flip one bit -------------------------------------------------------
    def apply_flip(self, region_id, elem, bit):
        r = self.regions[region_id]
        if r["kind"] == "w":
            ub = int(r["data"][elem]) & 0xFF
            ub ^= (1 << bit)
            r["data"][elem] = np.int8(ub if ub < 128 else ub - 256)
        else:
            u = int(r["data"][elem].view(np.uint32))
            u ^= (1 << bit)
            r["data"][elem] = np.array(u, dtype=np.uint32).view(np.float32)
        self._dequant_layer(self.convs[r["layer"]])


# ----------------------------------------------------------------------------
# Weak-cell map  (which bits can flip, and in which direction)
# ----------------------------------------------------------------------------
class WeakCells:
    """
    A reproducible per-cell map. Each (byte address, bit) is either un-flippable
    or flippable in exactly ONE direction (stuck-at behaviour of real DRAM).
    """
    def __init__(self, seed=config.SEED, density=config.WEAK_CELL_DENSITY):
        self.seed = seed
        self.density = density

    def _rng(self, addr, bit):
        return np.random.default_rng((self.seed * 1_000_003) ^ (addr * 131 + bit))

    def feasible(self, addr, within_bit, current_value):
        """
        True if a cell at this address/bit may flip given its current value.
        A flip changes current_value -> 1-current_value; it is allowed only if
        the cell is weak AND its single reachable value equals that new value.
        """
        rng = self._rng(addr, within_bit)
        if rng.random() >= self.density:
            return False                       # not a weak cell
        reachable = int(rng.integers(0, 2))    # the only value this cell reaches
        return (1 - current_value) == reachable
