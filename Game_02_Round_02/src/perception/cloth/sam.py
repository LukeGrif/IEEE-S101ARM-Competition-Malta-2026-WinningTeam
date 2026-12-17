"""The cloths' outlines from a learned segmentation model: SAM (Segment Anything, Meta AI), its small version
MobileSAM, run through Ultralytics on this computer (models/mobile_sam.pt; no network is used).

What it does in a look (perception/cloth/detect.py):
  1. the colour step finds WHERE each cloth is: a rough region per cloth, of that cloth's colour;
  2. SAM is given the top view of the table and, per cloth, the box round that region: it returns the cloth's
     outline, pixel by pixel, from what it learnt about object boundaries (11 million pictures, SA-1B);
  3. the cloth's corners, size and state (flat / half / quarter) are then fitted to SAM's outline.
SAM's outline is used only when it agrees with the colour's region (sam.min_iou: they overlap that much, and it is
neither much bigger nor much smaller: two cloths touching, a cloth and the tape); otherwise that cloth keeps its
colour outline, and so does every cloth when the model or its weights are not there. A look never fails for it.

sam.use says how it runs: "background" (the default) beside the looks, in its own process, as a check of the
colour's outlines, so no look and no fold waits for it; "outline": in every look, the corners fitted to SAM's outline.

Settings (config/games/cloth_folding.yaml "sam"): enabled, use, period, weights, min_iou, box_margin_mm, device.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

GAME = Path(__file__).resolve().parents[3]                   # Game_02_Round_02
_STATE = {"model": None, "failed": None, "said": set()}


def _say(text):
    if text not in _STATE["said"]:                           # once: the looks run many times a second
        _STATE["said"].add(text)
        print(f"(cloth outlines: {text})", flush=True)


def settings(s) -> dict:
    return dict((s or {}).get("sam") or {})


def enabled(s) -> bool:
    return bool(settings(s).get("enabled", False)) and _STATE["failed"] is None


def weights_file(s) -> Path:
    path = Path(str(settings(s).get("weights", "models/mobile_sam.pt")))
    return path if path.is_absolute() else GAME / path


def load(s):
    """The model, loaded once (a few seconds: at the first look, before anything moves). None when it cannot be."""
    if _STATE["model"] is not None or _STATE["failed"] is not None:
        return _STATE["model"]
    file = weights_file(s)
    try:
        if not file.is_file():
            raise FileNotFoundError(f"{file} is not there")
        from ultralytics import SAM

        started = time.monotonic()
        _STATE["model"] = SAM(str(file))
        _say(f"SAM loaded from {file.name} in {time.monotonic() - started:.1f} s")
    except Exception as error:                               # noqa: BLE001 - no model: the colour outlines, as before
        _STATE["failed"] = str(error)
        _say(f"SAM NOT used ({error}): the colour outlines instead")
    return _STATE["model"]


def use(s) -> str:
    """How SAM is used (config "sam" use): "background" (the default): beside the looks, in a process of its own, a
    few times a minute, as a check of the colour's outlines: the looks and the folds do not wait for it; "outline":
    in every look, its outline is the one the corners are fitted to (slower: a look waits for it); "off"."""
    cfg = settings(s)
    if not cfg.get("enabled", False):
        return "off"
    return str(cfg.get("use", "background"))


_CHECK = {"pool": None, "busy": False, "last": 0.0, "result": None}


def _check_job(top, regions, s, hidden, ppm):
    """In SAM's own process: (cloths, how many of SAM's outlines agree with the colour's, seconds)."""
    try:
        import os

        os.nice(10)                                          # the planners and the arms' loops come first
    except Exception:                                        # noqa: BLE001
        pass
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:                                        # noqa: BLE001
        pass
    started = time.monotonic()
    outlines = refine(top, regions, {"sam": {**settings(s), "use": "outline"}}, hidden, ppm)
    return len(outlines), sum(1 for _, by in outlines if by == "sam"), time.monotonic() - started, _STATE["failed"]


def check_later(top, regions, s, hidden=None, ppm=1.0):
    """use "background": hand this look's picture to SAM's own PROCESS, at most every sam.period seconds, and return
    at once. (A process, not a thread: a thread shares Python's lock with the camera's looks and the arms' 50 Hz
    loops, and slowed them.) The process compares SAM's outline of each cloth with the colour's and the answer is
    kept (last_check()) and said in the terminal when it changes. A picture is skipped while the last is at work."""
    now = time.monotonic()
    if not regions or _CHECK["busy"] or now - _CHECK["last"] < float(settings(s).get("period", 10.0)) \
            or _STATE["failed"] is not None:
        return
    try:
        if _CHECK["pool"] is None:
            import concurrent.futures
            import multiprocessing

            _CHECK["pool"] = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        _CHECK["last"], _CHECK["busy"] = now, True
        future = _CHECK["pool"].submit(_check_job, top, [np.asarray(r, bool) for r in regions],
                                       {"sam": settings(s)}, hidden, ppm)
    except Exception as error:                               # noqa: BLE001 - no check: nothing else depends on it
        _CHECK["busy"] = False
        _STATE["failed"] = str(error)
        _say(f"SAM's background check NOT started ({error})")
        return

    def done(f):
        _CHECK["busy"] = False
        try:
            n, agree, took, failed = f.result()
        except Exception as error:                           # noqa: BLE001
            _STATE["failed"] = str(error)
            _say(f"SAM's background check stopped ({str(error).splitlines()[0][:120]})")
            return
        if failed:
            _STATE["failed"] = failed
            _say(f"SAM NOT used ({failed})")
            return
        _CHECK["result"] = (time.monotonic(), n, agree)
        _say(f"SAM checks the outlines in a process of its own: {agree} of {n} cloths agree with the colour's")

    future.add_done_callback(done)


def last_check():
    """(when, cloths, how many of SAM's outlines agreed with the colour's) of the last background check, or None."""
    return _CHECK["result"]


def refine(top, regions, s, hidden=None, ppm=1.0):
    """SAM's outline of each cloth. top: the top view (BGR); regions: [bool mask] from the colour step; hidden: the
    pixels under an arm (never cloth). Returns [(mask, by)], one per region, by = "sam" or "colour" (kept: SAM's
    did not agree with it, or there is no model)."""
    out = [(np.asarray(r, bool), "colour") for r in regions]
    if not regions or use(s) == "off":
        return out
    model = load(s)
    if model is None:
        return out
    cfg = settings(s)
    margin = float(cfg.get("box_margin_mm", 10.0)) * float(ppm)
    h, w = top.shape[:2]
    boxes = []
    for region in regions:
        ys, xs = np.nonzero(region)
        boxes.append([max(0.0, float(xs.min()) - margin), max(0.0, float(ys.min()) - margin),
                      min(w - 1.0, float(xs.max()) + margin), min(h - 1.0, float(ys.max()) + margin)])
    try:
        device = cfg.get("device")
        result = model.predict(top, bboxes=boxes, verbose=False, **({"device": device} if device else {}))[0]
        masks = None if result.masks is None else result.masks.data.cpu().numpy().astype(bool)
    except Exception as error:                               # noqa: BLE001 - this look: the colour outlines
        _say(f"SAM failed on a picture ({str(error).splitlines()[0][:120]}): the colour outline for it")
        return out
    if masks is None or len(masks) != len(regions):
        return out
    low = float(cfg.get("min_iou", 0.6))
    for i, (region, mask) in enumerate(zip(regions, masks)):
        if mask.shape != region.shape:
            continue
        if hidden is not None:
            mask = mask & ~hidden
        both, either = float((mask & region).sum()), float((mask | region).sum())
        area = float(mask.sum()) / max(float(region.sum()), 1.0)
        if either > 0 and both / either >= low and 0.7 <= area <= 1.4:
            out[i] = (mask, "sam")
    return out
