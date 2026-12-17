"""The cloth-folding round's settings (config/games/cloth_folding.yaml), defaults filled in: the only place
perception/cloth/ reads them.

    from perception.cloth import settings
    s = settings.load()
    settings.tape_centre_table(s)        # (x, y) of the tape's centre in the TABLE frame [m]
"""
from __future__ import annotations

import copy

from core import config
from core.paths import CAMERA_CALIBRATION_FILE, GAMES_CONFIG

FILE = GAMES_CONFIG / "cloth_folding.yaml"

DEFAULTS = {
    "cloth": {"side": 0.300, "max_count": 4},
    "tape": {"size": [0.800, 0.500], "width": 0.018, "centre_table": None},
    "view": {"px_per_mm": 1.0, "margin": 0.40, "source": "calibration"},
    "table": {"spread_factor": 1.6, "min_chroma": 9.0},
    "shapes": {"min_area_mm2": 6000, "merge_colour": 14.0, "size_tolerance": 0.045, "min_inside": 0.15, "reach": 0.50},
    "depth": {"lifted_above": 0.020, "on_table": 0.012},
    "arms": {"margin_px": 14},
    "colours": {"use": True, "known": {}, "max_hue_error": 40.0, "ignore_inside": True},
    "zone": {"near_x": 0.08, "turned_near_x": 0.055, "y": 0.0},
    "layout": {"use": False, "x": 0.40, "y": [-0.465, -0.155, 0.155, 0.465], "match": 0.12,
               "reach": 0.46, "stop_on_skip": True, "zone_clear": 0.02, "plan": "main", "plans": {}, "press_inset": 0.04, "press_mode": "closest", "zone_tolerance": [0.02, 4.0], "sequence": [], "tolerance": 0.03, "max_drags": 3},
    "fold": {"inset": 0.020, "inset_across": 0.020, "mask_smooth": 0.015, "peak_window": 0.15, "held_radius": 0.08, "roll_180": True, "corner_hover": 0.003, "open_cmd": 60.0, "press_depth": 0.006, "press_dwell": 0.3, "close_speed": 30.0,
             "grip_dwell": 0.3, "lift_first": 0.02, "lift_speed": 12.0, "open_time": 0.6},
    "fast_fold": {"arm": "follower_pink", "corner": "left", "pull_first": True, "pull_straight": True, "pull_near_edge": 0.07, "pull_sideways_over": 0.15, "pull_tries": 3, "pull_lead": 0.07, "pull_min": 0.03, "pull_if_unreachable": False, "near_edge_inner": 0.08, "y_inner": 0.10,
                  "fit_to_reach": True, "swing_reach": 0.42, "fit_min": 0.4, "fit_slower": 1.25,
                  "self_clearance": 0.005,
                  "motion": {"travel_speed": 40.0, "travel_accel": 90.0, "accel": 60.0, "drag_speed": 20.0, "home_speed": 200.0, "home_accel": 600.0},
                  "both": {"max_cloths": 4, "apart_swing": 25.0, "apart_lead": 0.10, "apart_radius": 0.37, "apart_lift": 0.15, "apart_speed": 30.0, "park": [[0.04, 0.08], [0.20, 0.08]], "park_lead": 0.04, "exclude_radius": 0.10, "pull_in_after": True, "plan_in_process": True},
                  "quarter": {"enabled": True, "pull_first": False, "pull_if_unreachable": True, "near_edge": 0.04,
                              "offset": 0.12, "tolerance": [0.05, 15.0], "max_drags": 2, "pull_retries": 1, "straight": True, "lead": 0.05, "self_clearance": 0.0, "place_back_max": 0.10, "lift_min": 0.06,
                              "inset": 0.04, "open_cmd": 75.0, "contact_ma": 25.0, "press_dwell": 0.3, "press_depth": 0.004, "press_max": 0.016, "speed": 30.0, "lift_speed": 12.0},
                  "near_edge": 0.03, "side_edge": 0.03, "y": None,
                  "tolerance": [0.02, 8.0], "max_drags": 3, "inset": 0.028,
                  "mid": {"down": 0.09, "across": 0.09, "up": 0.09}, "blend": 0.03, "end_above": 0.01,
                  "path_step": 0.004, "tilt_end": None, "jaws": "table", "duration": 2.5, "path_accel": 2.5,
                  "max_joint_speed": 180.0, "max_joint_accel": 1200.0, "rate": 50.0, "max_step_deg": 30.0,
                  "settle": 0.25},
    "fold1": {"min_near_edge": 0.22, "arch_height": 0.08, "arch_peak": 0.62, "arch_width": 4.0, "place_above": 0.03},
    "fold2": {"path": "lift", "lift_height": 0.18, "lift_min": 0.12, "max_near_edge": 0.22, "arch_height": 0.095, "arch_peak": 0.72, "arch_width": 6.0, "place_above": 0.008},
    "place": {"centre": [0.30, 0.0], "angle_deg": 0.0},
    "park": {"band_x": [0.08, 0.38], "band_y": [0.27, 0.33], "step": 0.02, "corner": [0.08, 0.29],
             "gap": 0.02, "tolerance_m": 0.05, "exclude_radius": 0.12, "track_jump": 0.20, "apart_wait": 3.0, "zone_margin": 0.03, "clear_x": [0.20, 0.36], "clear_tolerance": 0.05,
             "zone_check_overlap": 0.3, "zone_check_tries": 2, "max_slots": 8,
             "make_room": {"step": 0.02, "max_shift": 0.25, "max_out": 0.10, "extra": 0.02,
                           "tolerance": 0.02, "tries": 3, "max_drags": 4}, "path_graze": 0.03,
             "near_overhang": 0.04, "allow_pile": False},
    "motion": {"travel_speed": 40.0, "travel_accel": 90.0, "accel": 60.0},
    "drag": {"step": 0.01, "inset": 0.03, "bulges": [-0.5, -0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35, 0.5],
             "turn_weight": 0.15, "length_weight": 0.02, "min_pull": 0.0, "reach": [0.10, 0.40], "min_x": 0.03,
             "keep_out": 0.10, "max_drags": 0, "tolerance_m": 0.04, "tolerance_deg": 10.0, "touch_step": 0.002,
             "touch_max": 0.012, "hover": 0.001, "approach_height": 0.04, "approach_low": [0.025, 0.015, 0.008, 0.004], "finger_turns": [0, 90, 45], "min_drag": 0.03, "min_edge": 0.05, "plan_time": 20.0, "min_gain": 0.005, "speed": 20.0, "no_contact_depth": 0.008, "merged_factor": 1.35},
    "fold_half": {"corner_offset": 0.0, "flip_jaws": True, "roll_limit_deg": 180.0, "cloth_thickness": 0.002, "approach_height": 0.04, "press_depth": 0.004,
                  "press_max": 0.012, "contact_ma": 60.0, "contact_above_max": 0.015, "settle_s": 1.5, "contact_lag": 0.0, "contact_stall": 0.3, "open_cmd": 40.0, "arch_height": 0.08, "arch_peak": 0.4,
                  "arch_width": 4.0, "step": 0.01, "speed": 30.0, "pause": 0.5, "place_above": 0.01, "lift": 0.05,
                  "max_tilt_deg": 65.0},
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load(path=FILE) -> dict:
    return _merge(DEFAULTS, config.load(path, {}, required=False))


def tape_centre_table(s: dict):
    """The tape rectangle's centre in the TABLE frame [m]: config tape.centre_table, else from the camera
    calibration's tape (config/calibration/camera.yaml: its near edge + half its depth, centred on y = 0)."""
    given = s["tape"].get("centre_table")
    if given is not None:
        return float(given[0]), float(given[1])
    camera = config.load(CAMERA_CALIBRATION_FILE, {}, required=False) or {}
    tape = camera.get("tape") or {}
    size = tape.get("size", s["tape"]["size"])
    near = float(tape.get("near", 0.06))
    return near + float(size[1]) / 2, 0.0
