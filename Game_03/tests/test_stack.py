"""Exercise the game loop without servos or a camera."""
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Game_03/, for run.py
import run  # set up the Game 1 and src/ import paths
import stack
from planning.pick_planner import grasp_settings, opening_for_posture, stack_fixed_finger_shift, stack_points
from state_machine.coordinator import TO_HANDOFF, Task


def cube(x, y, colour="blue"):
    return dict(name="cube", size="small", colour=colour, xyz=np.array([x, y, .030]), pixel=None, yaw=0.)


def test_all_colours_and_tower_preference():
    near, short = cube(.33,.21), cube(.18,.20, "red")
    args = ([short, near, cube(1,1)], (.35,.23), (0,.24), .45)
    assert stack.candidates(*args, 0, [], None)[0] is near
    assert stack.candidates(*args, 2, [], None)[0] is short
    assert stack.candidates(*args, 0, [near["xyz"][:2]], None) == [short]


def test_ready_plan_wins_without_waiting_for_slow_nearby_cube():
    tasks = [Task(i, TO_HANDOFF, "follower_pink", {"handoff_to": (.35,.23)}, {}) for i in range(3)]
    slow, winner, later = Future(), Future(), Future()
    winner.set_result(([("lift", [[0]*5])], .020, ""))
    planner = Mock()
    planner.submit.side_effect = [slow, winner, later]
    bb = stack.first_plan(planner, tasks, [0]*5, {}, SimpleNamespace(plan_timeout=2.), 2, Event())
    assert planner.submit.call_count == 3 and bb["task"] is tasks[1]
    assert slow.cancelled() and later.cancelled()


def test_support_rises_by_block_height_and_keeps_grasp_offset():
    goal = np.array([.32,.15,0.])
    def endpoints(z):
        return dict((name, np.array(xyz)) for name, xyz, tol in stack_points(
            goal + [0,0,z], .005, .025, (.24,.1), np.array([.010,0.])))
    first, fifth = endpoints(0), endpoints(.12)
    assert first["place"][2] == pytest.approx(.022)
    np.testing.assert_allclose(fifth["place"] - first["place"], [0., 0., .12])
    assert first["over handoff"][2] > first["place"][2]
    assert np.linalg.norm(first["place"][:2] - goal[:2]) == pytest.approx(.010)


def test_empty_close_goes_home_before_replanning(monkeypatch):
    w = Mock()
    w.grasp.return_value = False
    bb = {"task": SimpleNamespace(shape={"label":"cube"}), "why":"gripper empty"}
    home = Mock()
    monkeypatch.setattr(stack, "home", home)
    stop, report = Event(), Mock()
    assert not stack.pick_and_stack(w, bb, report, stop)
    w.back_off.assert_called_once_with(bb)
    home.assert_called_once_with(w, stop, report)
    w.place_on_dropoff.assert_not_called()


def test_release_retries_more_than_twice_until_it_opens(monkeypatch):
    w = Mock()
    bb = {"opening": 33}
    settled = [0., .01, 0., 0., 0.]
    w.args.release_pause = 0.
    w.read_joints_rad.return_value = settled
    w.send_joints.side_effect = [False, False, False, True]
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.return_value = False
    assert stack.release_cube(w, bb, stop, Mock())
    assert bb["released"]
    assert w.send_joints.call_count == 4
    w.send_joints.assert_called_with(w.robot, settled, gripper=33, sag=False, gripper_tolerance=2.0)


@pytest.mark.parametrize(("size", "side"), [("small", .030), ("large", .040)])
def test_pink_opens_to_cube_width_plus_31_mm_and_aims_the_fixed_face(size, side):
    obj = dict(cube(.24, .22), size=size)
    mark = stack.cube_mark("follower_pink", obj, {}, None, .020)
    gap = stack.jaw.real_tip_gap("follower_pink", mark["open_cmd"])
    assert gap == pytest.approx(side + .031)
    geometry = stack.jaw.jaw_table()[2]
    tcp_to_fixed = geometry["grasp_x"] - geometry["fixed_face_x"]
    # Positive x points from the fixed finger to the moving finger, cube centred at zero.
    tcp_x = -stack_fixed_finger_shift(side, mark["fixed_face_clearance"])
    fixed_x = tcp_x - tcp_to_fixed
    assert -side / 2 - fixed_x == pytest.approx(.008)
    assert fixed_x + gap - side / 2 == pytest.approx(.023)


def test_unknown_yaw_widens_the_previous_taught_opening():
    obj = dict(cube(.24, .22), yaw=None)
    mark = stack.cube_mark("follower_pink", obj, {"cube": 33.}, None, .020)
    old_gap = stack.jaw.real_tip_gap("follower_pink", 33.)
    assert stack.jaw.real_tip_gap("follower_pink", mark["open_cmd"]) == pytest.approx(old_gap + .026)
    assert "fixed_face_clearance" not in mark


def test_change_of_tower_cancels_pending_plans():
    future = Future()
    planner = Mock()
    planner.submit.return_value = future
    task = Task(1, TO_HANDOFF, "follower_pink", {"handoff_to": (.35, .23)}, {})
    bb = stack.first_plan(planner, [task], [0]*5, {}, SimpleNamespace(plan_timeout=2.), 1, Event(),
                          stale=lambda: True)
    assert bb is None
    assert future.cancelled()


def test_game3_sideways_gets_an_extra_10_mm():
    arm = "follower_pink"
    mark = stack.cube_mark(arm, cube(.24, .22), {}, None, .020)
    opening = mark["open_cmd"]
    settings = grasp_settings("cube", "small")
    extra = mark["side_opening_extra_mm"]
    previous = opening_for_posture(arm, settings, opening, "horizontal")
    sideways = opening_for_posture(arm, settings, opening, "horizontal", extra_side_mm=extra)
    assert stack.jaw.real_tip_gap(arm, sideways) - stack.jaw.real_tip_gap(arm, previous) == pytest.approx(.010, abs=.0002)
    assert opening_for_posture(arm, settings, opening, "down", extra_side_mm=extra) == opening


def test_edge_order_prefers_outside_of_touching_pile():
    objects = [cube(x, y) for x in (.20, .23, .26) for y in (-.27, -.24, -.21)]
    ordered = stack.edge_order(objects, objects, (0., -.24))
    assert ordered[0] is objects[0]
    assert ordered[-1] is objects[4]


@pytest.mark.parametrize("start_with_cube", [False, True])
def test_build_retries_miss_at_same_height_then_stacks_to_five(monkeypatch, capsys, start_with_cube):
    from games import pick_and_place_simple

    start, stop = Event(), Event()
    start.set()
    actions = []
    monkeypatch.setattr(stack, "home", lambda *_: True)
    monkeypatch.setattr(stack.jaw, "object_height", lambda _: .03)
    monkeypatch.setattr(stack, "object_stl", lambda _: None)
    monkeypatch.setattr(pick_and_place_simple, "small_gripper", lambda _: {})
    monkeypatch.setattr(pick_and_place_simple, "taught_gripper", lambda: {})
    monkeypatch.setattr(pick_and_place_simple, "object_gripper", lambda _: {})
    monkeypatch.setattr(stack, "cube_mark", lambda arm, obj, *_: dict(obj, label="cube", cube_side=.03))

    def plan(_, tasks, *_args):
        return {"task": tasks[0], "plans": []}

    def place(_, bb, _report, _stop):
        actions.append(bb["task"].shape["tower_support"])
        return len(actions) > 1

    monkeypatch.setattr(stack, "plan_in_pick_order", plan)
    monkeypatch.setattr(stack, "pick_and_stack", place)
    tower = (.22, -.16)
    arm = "follower_blue"
    base = stack.arms.base(arm)
    camera = Mock()
    objects = [cube(base["x"] + .20, base["y"] - .06)]
    if start_with_cube:
        objects.append(cube(*tower))
        monkeypatch.setattr(stack.jaw, "object_footprint", lambda _: (.03, .03))
    camera.look.return_value = (objects, [])
    camera.table_from_default = np.eye(4)
    camera.vision.cam.project.side_effect = lambda xyz: xyz[:, :2]
    worker = Mock(arm=arm, args=SimpleNamespace(min_reach=.10, max_reach=.45, grip_margin=.02))
    status = {"tower": tower, "block_size": .03}
    stack.build(worker, None, camera, 5, 2, stop, start, status)
    first = int(start_with_cube)
    np.testing.assert_allclose(actions, np.r_[first, np.arange(first, 5)] * .03)
    output = capsys.readouterr().out
    assert ("Starting on existing cube" in output) == start_with_cube
    assert "moved to the end of the pick queue" in output
    assert "Placed 5/5 layers at nominal height" in output
