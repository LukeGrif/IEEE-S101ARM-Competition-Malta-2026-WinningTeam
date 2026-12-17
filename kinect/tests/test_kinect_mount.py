"""Run from kinect/ with python -m pytest tests/test_kinect_mount.py. No cameras or motors."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibration.kinect_mount import Mount
from hardware.kinect import CX, CY
from monitor.kinect_layout import Scene
from perception.kinect_observer import Jaw, Observer


def test_measurements_and_handedness(tmp_path):
    mount = Mount(12, 28)
    assert mount.origins_cm == 232 and mount.yaw_deg == 0
    np.testing.assert_allclose(mount.lens, [0, .12, .28], atol=1e-12)
    turned = Mount(35, 28, mount_bearing_deg=90, yaw_deg=20, pitch_down_deg=8,
                   origins_cm=260, opponent_gap_cm=60)
    assert turned.lens[1] < 0 and turned.rotation[1, 2] < 0 and turned.rotation[2, 2] < 0
    np.testing.assert_allclose(turned.project(turned.lens + turned.rotation[:, 2]), [CX, CY])
    np.testing.assert_allclose(turned.bases, [[2.6, .3, 0], [2.6, -.3, 0]])
    path = tmp_path / "mount.yaml"
    turned.save(path)
    assert Mount.read(path) == turned
    with pytest.raises(ValueError):
        Mount(12, 28, yaw_deg=float("nan"))


@pytest.mark.parametrize("yaw,origins,gap", [(0, 232, 50), (10, 214, 45), (-14, 246, 56)])
def test_rendered_opposing_arms_and_known_height(yaw, origins, gap):
    m = Mount(14, 28, yaw_deg=yaw, pitch_down_deg=6, origins_cm=origins, opponent_gap_cm=gap)
    observer = Observer(m, .03)
    scene = Scene(m, gui=False, demo=True)
    try:
        rgb, depth = scene.frame()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for ref in scene.gripper_references():
            jaw = Jaw.from_home(ref, bgr, depth)
            assert jaw is not None
            assert jaw.follow(bgr, depth) is not None
            assert Jaw.from_home(ref, bgr, np.zeros_like(depth)) is None
        arms, towers = observer.measure(bgr, depth)
        assert len(arms) == 2
        assert len(towers) == 1
        assert abs(towers[0]["top"] - .18) < .012
        assert observer.table_source == "observed table"
        assert observer.measure(np.zeros_like(rgb), np.zeros_like(depth)) == ([], [])
    finally:
        scene.close()


def test_jaw_masks_follow_and_disappear_on_depth_loss():
    rgb = np.full((95, 140, 3), 170, np.uint8)
    depth = np.full(rgb.shape[:2], 2450, np.uint16)
    boxes = [(10, 20, 22, 21), (82, 37, 22, 21)]
    for x, y, w, h in boxes:
        cv2.rectangle(rgb, (x+3, y+3), (x+w-4, y+h-4), (35, 64, 80), -1)
        depth[y+3:y+h-3, x+3:x+w-3] = 2100
    jaws = [Jaw(box, rgb, depth) for box in boxes]
    moved, moved_depth = np.roll(rgb, 4, axis=1), np.roll(depth, 4, axis=1)
    for jaw, (x, y, w, h) in zip(jaws, boxes):
        xx, yy, mask = jaw.follow(moved, moved_depth)
        assert (xx, yy) == (x+4, y)
        assert 40 < mask.sum() < w*h*.85
        assert jaw.follow(moved, np.zeros_like(moved_depth)) is None


@pytest.mark.parametrize("yaw", [0, -10, 10])
def test_tower_reconstruction_at_bench_mount(yaw):
    from perception.kinect_observer import panels, tower_xy_label

    mount = Mount(27.5, 10, yaw_deg=yaw)
    scene = Scene(mount, gui=False, demo=True)
    try:
        rgb, depth = scene.demo_frame()
        # The demo fixture has been removed. Only depth observations can populate the model now.
        assert not scene.model_view()[2].any()
        observer = Observer(mount, .03)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        arms, towers = observer.measure(bgr, depth)
        predictions = observer.tower_models(towers)
        assert len(predictions) == 1
        centre, height, colour = predictions[0]
        np.testing.assert_allclose(centre[:2], [1.97, 0], atol=.018)
        np.testing.assert_allclose(towers[0]["opponent_xy_cm"], [-35, 0], atol=1.8)
        assert towers[0]["opponent_origin_source"] == "calibration"
        assert round(height/.03) == 6 and colour == "red"
        labels = [tower_xy_label(towers[0])]
        scene.show_towers(predictions, labels)
        model = scene.model_view()
        assert all(mask.any() for mask in model[1])
        assert (model[2] & towers[0]["pixels"]).sum() > .8 * towers[0]["pixels"].sum()
        assert len(scene.cubes) == 6
        masks = observer.draw(bgr, arms, towers)
        grid = panels(bgr, depth, masks, model, predictions, .03, demo=True, xy_labels=labels)
        assert grid.shape == (1018, 1280, 3)
        np.testing.assert_array_equal(grid[29:509, :640], bgr)
        scene.show_towers([])
        assert not scene.model_view()[2].any()
        scene.show_towers(predictions)
        assert len(scene.cubes) == 6 and scene.model_view()[2].any()
    finally:
        scene.close()


def test_tower_xy_uses_same_detected_origin_as_crop_with_an_angled_camera():
    from monitor.kinect_layout import p

    mount = Mount(27.5, 16, origins_cm=208, yaw_deg=11, pitch_down_deg=4)
    observer = Observer(mount, .03)
    scene = Scene(mount, gui=False, demo=True)
    try:
        # Two stacks on opposite sides of Y=0. One is behind the base line.
        p.resetBasePositionAndOrientation(scene.demo_fixture, [1.76, -.12, .09], [0, 0, 0, 1],
                                          physicsClientId=scene.client)
        scene.box([.015, .015, .09], [2.21, .09, .09], [.05, .07, .95, 1])
        rgb, depth = scene.frame()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _, towers = observer.measure(bgr, depth)
        towers.sort(key=lambda tower: tower["colour"])
        assert [t["colour"] for t in towers] == ["blue", "red"]
        initial = [t["opponent_xy_cm"] for t in towers]
        np.testing.assert_allclose(initial, [[13, 9], [-32, -12]], atol=1.8)

        # The detected midpoint is 6 cm farther away and 4 cm to our right.
        bases = mount.bases + [.06, -.04, 0]
        observer.base_lock.bases = (bases - mount.lens) @ mount.rotation
        _, towers = observer.measure(bgr, depth)
        towers.sort(key=lambda tower: tower["colour"])
        assert all(t["opponent_origin_source"] == "detected bases" for t in towers)
        np.testing.assert_allclose([t["opponent_xy_cm"] for t in towers], np.array(initial) - [6, -4], atol=.2)
        assert observer.measure(bgr, np.zeros_like(depth))[1] == []
    finally:
        scene.close()


@pytest.mark.parametrize("yaw,spacing", [(0, 232), (8, 218)])
def test_fixed_pickup_square_and_visible_blocks(yaw, spacing):
    from monitor.kinect_layout import p

    mount = Mount(27.5, 10, yaw_deg=yaw, origins_cm=spacing)
    corners = mount.pickup_corners
    np.testing.assert_allclose(corners[[0, 2]] * 100, [[spacing - 15, -5, 0], [spacing - 5, 5, 0]])
    centre = corners.mean(axis=0)
    observer = Observer(mount, .03)
    scene = Scene(mount, gui=False, demo=True)

    def observe():
        rgb, depth = scene.frame()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _, towers = observer.measure(bgr, depth)
        return [b["colour"] for b in observer.pickup_blocks], towers

    try:
        blocks, towers = observe()
        assert blocks == ["blue"] and len(towers) == 1
        # Tracking a displaced arm pair may move the wider depth crop.
        # The physical collection square stays where it was measured.
        bases = mount.bases + [0, .06, 0]
        observer.base_lock.bases = (bases - mount.lens) @ mount.rotation
        assert observe()[0] == ["blue"]
        for offset in ([0, .047, .015], [.10, 0, .015], [0, 0, .115]):
            p.resetBasePositionAndOrientation(scene.demo_supply_block, centre + offset, [0, 0, 0, 1],
                                              physicsClientId=scene.client)
            assert not observe()[0]
        p.removeBody(scene.demo_supply_block, physicsClientId=scene.client)
        p.resetBasePositionAndOrientation(scene.demo_fixture, centre + [0, 0, .09], [0, 0, 0, 1],
                                          physicsClientId=scene.client)
        blocks, towers = observe()
        assert not blocks and len(towers) == 1
        observer.measure(np.zeros((480, 640, 3), np.uint8), np.zeros((480, 640), np.uint16))
        assert not observer.pickup_blocks
    finally:
        scene.close()


def test_calibration_autosaves_and_reopens_without_prompts(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import calibrate_kinect as cli
    import perception.kinect_observer as observer

    path = tmp_path / "kinect_mount.yaml"
    monkeypatch.setattr(cli, "MOUNT_FILE", path)
    opened = []

    def camera(mount, demo):
        assert Mount.read(path) == mount  # already persisted before device startup
        opened.append((mount, demo))

    monkeypatch.setattr(observer, "live", camera)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected measurement prompt"))
    cli.main([])
    assert opened == [(Mount(27.5, 10), False)]
    custom = Mount(54, 12, yaw_deg=7, origins_cm=221)
    custom.save(path)
    cli.main(["--demo"])
    assert opened[-1] == (custom, True)
    answers = iter(["", "", "", "-9", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    cli.main(["--edit"])
    assert opened[-1][0].yaw_deg == -9 and Mount.read(path).distance_cm == 54
    cli.main([])
    assert opened[-1] == opened[-2]


def test_crop_edits_preserve_old_mount_and_reopen(tmp_path, monkeypatch):
    import calibrate_kinect as cli
    import perception.kinect_observer as observer

    path = tmp_path / "kinect_mount.yaml"
    path.write_text("distance_cm: 31\nheight_cm: 14\nyaw_deg: 9\n")
    monkeypatch.setattr(cli, "MOUNT_FILE", path)
    np.testing.assert_allclose(Mount.read(path).roi_bounds(), [[1.77, -.70, -.06], [2.54, .70, .65]])
    actions = iter(("e", "q", "q"))
    opened = []

    def camera(mount, demo):
        opened.append(mount)
        assert Mount.read(path) == mount
        return next(actions)

    monkeypatch.setattr(observer, "live", camera)
    answers = iter(["30", "", "20", "0", "40"] + ["", "", "", "12", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    cli.main(["--edit-roi"])
    cli.main([])
    assert opened[0].distance_cm == 31 and opened[0].yaw_deg == 9
    assert opened[1].yaw_deg == 12 and opened[1] == opened[2]
    for mount in opened:
        np.testing.assert_allclose(mount.roi_bounds(), [[2.02, -.45, 0], [2.54, .45, .40]])


def test_angled_crop_rejects_near_far_side_and_height_clutter():
    from perception.kinect import depth_colour

    m = Mount(27.5, 24, yaw_deg=14, pitch_down_deg=3, roi_front_cm=20, roi_behind_cm=15,
              roi_side_cm=6, roi_below_cm=4, roi_above_cm=30)
    observer = Observer(m, .03)
    xyz = [[2.30, .08, .10], [1.90, .20, .10], [2.62, -.15, .10], [2.3, -.45, .12],
           [2.3, .44, .12], [2.3, 0, .48], [2.3, 0, -.11]]
    bgr = np.full((480, 640, 3), [31, 63, 127], np.uint8)
    depth = np.zeros((480, 640), np.uint16)
    pixels = []
    for p in xyz:
        u, v = np.rint(m.project(p)).astype(int)
        assert 4 <= u < 636 and 4 <= v < 476
        depth[v-3:v+4, u-3:u+4] = round(((p - m.lens) @ m.rotation)[2] * 1000)
        pixels.append((v, u))
    arms, towers = observer.measure(bgr, depth)
    assert not arms and not towers
    assert observer.roi_depth[pixels[0]] == depth[pixels[0]]
    masked = observer.draw(bgr, arms, towers)
    colours = depth_colour(observer.roi_depth)
    for vu in pixels[1:]:
        assert depth[vu] and observer.roi_depth[vu] == 0
        assert not masked[vu].any() and not colours[vu].any()
    assert 0 < len(observer.cloud_xyz) <= 49
    assert ((observer.cloud_xyz >= observer.bounds[0]) & (observer.cloud_xyz <= observer.bounds[1])).all()
    assert np.allclose(observer.cloud_rgb, np.array([127, 63, 31]) / 255)
    observer.measure(bgr, np.zeros_like(depth))
    assert not len(observer.cloud_xyz) and not observer.roi_depth.any()


def test_stable_bases_centre_crop_and_hold_through_empty_frame():
    m = Mount(27.5, 10, yaw_deg=9)
    obs = Observer(m, .03)
    scene = Scene(m, gui=False, demo=True)
    try:
        rgb, depth = scene.demo_frame()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        arms, _ = obs.measure(bgr, depth)
        assert len(arms) == 2 and obs.crop_source == "calibration"
        normal = obs.table_normal
        obs.observe_bases(arms[:1], normal)
        assert obs.base_lock.progress()[0] == 0
        clutter = [dict(a, foot=a["foot"] + [.24, 0, 0]) for a in arms]
        for _ in range(obs.base_lock.frames):
            obs.observe_bases(clutter, normal)
        assert not obs.base_lock.locked
        for _ in range(obs.base_lock.frames):
            obs.observe_bases(arms, normal)
        assert obs.base_lock.locked
        centre = (m.rotation @ obs.base_lock.bases.mean(axis=0) + m.lens)[:2]
        obs.measure(bgr, np.zeros_like(depth))
        assert obs.crop_source == "detected bases"
        np.testing.assert_allclose(obs.bounds, m.roi_bounds(centre))
        scene.show_crop(obs.bounds)
        assert len(scene.crop_lines) == 12
        # The six-block fixture is 35 cm towards us. Retain it with the default
        # crop and exclude it when the operator narrows that edge to 15 cm.
        assert len(obs.measure(bgr, depth)[1]) == 1
        tight = Observer(Mount(27.5, 10, yaw_deg=9, roi_front_cm=15), .03)
        assert not tight.measure(bgr, depth)[1]
        scene.show_cloud(obs.cloud_xyz, obs.cloud_rgb)
        scene.show_cloud([], [])
    finally:
        scene.close()


@pytest.mark.parametrize("platform, hint", [("linux", "sudo apt install freenect"), ("win32", "freenect.dll")])
def test_missing_driver_reports_cause_before_gui(monkeypatch, platform, hint):
    from hardware import kinect_rgbd
    from perception.kinect_observer import live

    monkeypatch.setitem(sys.modules, "freenect", None)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(kinect_rgbd, "find_library", lambda name: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: pytest.fail("no HighGUI window was opened"))
    with pytest.raises(SystemExit, match=hint):
        live(Mount(27.5, 10))


def test_windows_finds_prefixed_native_dll(monkeypatch):
    from hardware import kinect_rgbd

    dll = r"C:\OpenKinect\bin\libfreenect.dll"
    monkeypatch.setitem(sys.modules, "freenect", None)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(kinect_rgbd, "find_library", {"libfreenect": dll}.get)
    monkeypatch.setattr(kinect_rgbd, "NativeRGBD", lambda library: library)
    assert kinect_rgbd.open_rgbd() == dll


def test_headless_display_and_jaw_selection(monkeypatch):
    from monitor.kinect_window import open_window

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")

    def headless(*args):
        raise cv2.error("HighGUI unavailable")

    monkeypatch.setattr(cv2, "namedWindow", headless)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: pytest.fail("headless cleanup"))
    window = open_window()
    try:
        bgr = np.zeros((480, 640, 3), np.uint8)
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_1))
        assert window.show(bgr) == "1"
        pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(45, 53)))
        pg.event.post(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=(12, 14)))
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
        assert window.select(1, bgr) == (12, 14, 33, 39)
        pg.event.post(pg.event.Event(pg.QUIT))
        assert window.show(bgr) == "q"
    finally:
        window.close()


def test_native_callbacks_own_driver_buffers():
    import ctypes as ct
    from hardware.kinect_rgbd import _receiver

    frames = {}
    buf = (ct.c_uint16 * 4)(1500, 0, 2320, 2011)
    receive = _receiver(frames, "depth", ct.c_uint16, (2, 2))
    receive(None, ct.addressof(buf), 1234)
    buf[0] = 0
    np.testing.assert_array_equal(frames["depth"], [[1500, 0], [2320, 2011]])
