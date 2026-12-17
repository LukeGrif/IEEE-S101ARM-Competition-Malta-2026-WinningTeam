"""Image overlays for the calibrated Kinect observer. Depth is registered to the colour lens."""
import cv2
import numpy as np

from perception.kinect import OpponentLock, Rules, clean_edges, depth_colour, detect, fit_table, pixel_points, tag, target_point

BASE_COLOUR = (20, 225, 255)
GRIP_COLOURS = ((240, 160, 30), (210, 80, 235))
PICKUP_COLOUR = (15, 145, 255)


def tower_xy_label(tower):
    x, y = tower["opponent_xy_cm"]
    return f"X {x:+.1f}  Y {y:+.1f} cm"


class Observer:
    def __init__(self, mount, block):
        self.mount = mount
        self.rules = Rules(block=block, arm_gap=mount.opponent_gap_cm / 100)
        self.base_lock = OpponentLock(frames=8)
        corners = mount.pickup_corners
        self.pickup_pixels = [mount.project(point) for point in corners]
        # Use the half-diagonal so even a rotated square block fits inside the patch.
        margin = block / np.sqrt(2)
        self.pickup_lo = corners[0, :2] + margin
        self.pickup_hi = corners[2, :2] - margin
        self.pickup_blocks = []

    def observe_bases(self, arms, up):
        """Accept a stationary pair near the taped shoulder locations, then hold it through occlusion."""
        lock = self.base_lock
        if lock.locked:
            return
        if len(arms) != 2 or any(a["bottom"] > .06 for a in arms):
            lock.reset()
            return
        lock.add(arms, up)
        feet = np.asarray(lock.samples[-1])
        table = feet @ self.mount.rotation.T + self.mount.lens
        table = table[np.argsort(-table[:, 1])]
        prior_error = np.linalg.norm(table[:, :2] - self.mount.bases[:, :2], axis=1)
        movement = np.linalg.norm(feet - lock.samples[0], axis=1)
        if max(prior_error) > .15 or max(movement) > .04:
            lock.reset()

    def measure(self, bgr, depth):
        m = self.mount
        depth = clean_edges(depth)
        points = pixel_points(depth)
        xyz = points @ m.rotation.T + m.lens
        self.crop_source = "calibration"
        origin = m.bases.mean(axis=0)[:2]
        if self.base_lock.locked:
            origin = (m.rotation @ self.base_lock.bases.mean(axis=0) + m.lens)[:2]
            self.crop_source = "detected bases"
        self.bounds = m.roi_bounds(origin)
        lo, hi = self.bounds
        x, y, z = xyz.transpose(2, 0, 1)
        mask = ((depth > 0) & (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
                & (z >= lo[2]) & (z <= hi[2]))
        self.roi_depth = np.where(mask, depth, 0)
        # Bound only PyBullet's display load. Detection uses every retained depth sample.
        indices = np.flatnonzero(mask)
        indices = indices[::max(1, (len(indices) + 3999) // 4000)]
        self.cloud_xyz = xyz.reshape(-1, 3)[indices]
        self.cloud_rgb = bgr.reshape(-1, 3)[indices, ::-1] / 255
        # Refine level only on a broad patch of tabletop close to the measured plane.
        # If it is hidden or viewed edge-on, keep the tape calibration and say so.
        plane = (m.rotation[2], m.height_cm / 100)
        sample = mask & (abs(z) < .035)
        self.table_source = "mount measurements"
        if sample.sum() >= 150:
            spread = np.ptp(xyz[sample], axis=0)
            if spread[0] > .20 and spread[1] > .20:
                fit = fit_table(points[sample], up=plane[0], max_tilt_deg=5)
                if fit is not None and np.median(abs(points[sample] @ fit[0] + fit[1])) < .010:
                    plane = fit
                    self.table_source = "observed table"
        self.table_normal = plane[0]
        regions, _, _ = detect(depth, mask, self.rules, plane=plane, bgr=bgr)
        arms = [o for o in regions if o["kind"] == "arm"]
        self.observe_bases(arms, self.table_normal)
        towers = []
        self.pickup_blocks = []
        for o in regions:
            if o["kind"] == "block" and o["top"] <= self.rules.block + self.rules.tol:
                centre = target_point(o, self.rules, self.table_normal)
                xy = (m.rotation @ centre + m.lens)[:2]
                if np.all(xy >= self.pickup_lo) and np.all(xy <= self.pickup_hi):
                    self.pickup_blocks.append(o)
            # A sufficiently tall stack has the geometry of a frame pole. Use the
            # existing block colour check to distinguish a red/blue stack from it.
            if o["kind"] == "pole" and abs(o["width"] - self.rules.block) <= self.rules.tol:
                colour = self.rules.colour_of(o, mixed=True)
                if colour:
                    o["kind"], o["colour"] = "tower", colour
            if o["kind"] == "tower" and o["bottom"] <= .045:
                xy = self.tower_centre(o)[:2]
                o["opponent_xy_cm"] = tuple(100 * (xy - origin))
                o["opponent_origin_source"] = self.crop_source
                towers.append(o)
        return arms, towers

    def tower_centre(self, tower):
        """Centre of the tower footprint in TABLE metres, including the block half-depth."""
        centre = target_point(tower, self.rules, self.table_normal)
        return self.mount.lens + self.mount.rotation @ centre

    def tower_models(self, towers):
        return [(self.tower_centre(o), float(o["top"]), o.get("colour")) for o in towers]

    def draw(self, bgr, arms, towers):
        m = self.mount
        out = np.zeros_like(bgr)
        keep = self.roi_depth > 0
        out[keep] = bgr[keep] // 4
        for name, xyz in zip(("L base", "R base"), m.bases):
            uv = m.project(xyz)
            if uv is not None and np.all(uv >= 0) and np.all(uv < [out.shape[1], out.shape[0]]):
                u, v = uv.round().astype(int)
                cv2.drawMarker(out, (u, v), BASE_COLOUR, cv2.MARKER_CROSS, 14, 2)
                tag(out, name, (u+7, v+10), BASE_COLOUR, .4)
        for region in arms + towers:
            is_tower = region["kind"] == "tower"
            colour = (30, 75, 245) if is_tower else (180, 175, 35)
            pixels = region["pixels"]
            out[pixels] = .3*bgr[pixels] + .7*np.asarray(colour)
            x, y, _, _ = region["box"]
            label = f"{tower_xy_label(region)} | {region['top']*100:.1f} cm high" if is_tower else "arm"
            tag(out, label, (x, y-3), colour, .43)
        if not towers:
            tag(out, "Tower not seen", (6, 21), (220, 220, 220), .5)
        if all(uv is not None and np.all(uv >= 0) and np.all(uv < [out.shape[1], out.shape[0]])
               for uv in self.pickup_pixels):
            polygon = np.rint(self.pickup_pixels).astype(np.int32)
            cv2.polylines(out, [polygon], True, PICKUP_COLOUR, 1, cv2.LINE_AA)
        for block in self.pickup_blocks:
            out[block["pixels"]] = PICKUP_COLOUR
        contents = ", ".join(block["colour"] for block in self.pickup_blocks)
        status = f"Loose block seen: {contents}" if contents else "No loose block seen"
        tag(out, f"Pickup square | {status}", (6, out.shape[0]-30), PICKUP_COLOUR, .45)
        tag(out, f"Opposing XY origin: {self.crop_source} | Height: {self.table_source}", (6, out.shape[0]-8), (230, 230, 230), .45)
        return out


def jaw_mask(patch, depth):
    """Extract foreground in the operator's tight jaw box, keeping only pixels with nearby depth."""
    h, w = depth.shape
    if min(h, w) < 8 or not np.any(depth):
        return None
    mask = np.zeros((h, w), np.uint8)
    models = [np.zeros((1, 65), np.float64) for _ in range(2)]
    cv2.grabCut(patch.copy(), mask, (1, 1, w-2, h-2), *models, 3, cv2.GC_INIT_WITH_RECT)
    keep = ((mask & 1) != 0) & (depth != 0)
    if keep.sum() < 8:
        return None
    z = np.median(depth[keep])
    keep &= np.abs(depth.astype(float) - z) < 85
    return (keep, z) if keep.sum() >= 8 else None


class Jaw:
    """Gripper foreground followed by local RGB template matching and depth continuity."""
    def __init__(self, rect, image, depth):
        x, y, w, h = map(int, rect)
        if w < 8 or h < 8:
            raise ValueError("Select a box at least 8 pixels across, with a small background margin")
        self.template = image[y:y+h, x:x+w].copy()
        cut = jaw_mask(self.template, depth[y:y+h, x:x+w])
        if cut is None:
            raise ValueError("No gripper foreground with depth; select again")
        self.xy = (x, y)
        self.mask, self.z = cut

    @classmethod
    def from_home(cls, ref, image, depth):
        """Seed from the model only when the current foreground shape AND depth agree."""
        if ref is None:
            return None
        rect, shape, rendered = ref
        x, y, w, h = rect
        local = depth[y:y+h, x:x+w]
        close = (local > 0) & (np.abs(local.astype(float) - rendered) < 65)
        if np.count_nonzero(close & shape) < .65 * shape.sum():
            return None
        try:
            jaw = cls(rect, image, depth)
        except ValueError:
            return None
        overlap = np.count_nonzero(jaw.mask & shape) / np.count_nonzero(jaw.mask | shape)
        return jaw if overlap >= .50 else None

    def follow(self, image, depth):
        h, w = self.template.shape[:2]
        x, y = self.xy
        margin = max(18, min(50, max(w, h)))
        left, top = max(0, x-margin), max(0, y-margin)
        crop = image[top:y+h+margin, left:x+w+margin]
        scores = cv2.matchTemplate(crop, self.template, cv2.TM_SQDIFF_NORMED)
        score, _, offset, _ = cv2.minMaxLoc(scores)
        if score > .12:
            return None
        x, y = left + offset[0], top + offset[1]
        patch = image[y:y+h, x:x+w]
        cut = jaw_mask(patch, depth[y:y+h, x:x+w])
        if cut is None or abs(cut[1] - self.z) > 120:
            return None
        self.xy = (x, y)
        self.mask, self.z = cut
        self.template = cv2.addWeighted(self.template, .85, patch, .15, 0)
        return x, y, self.mask


def panels(bgr, depth, masks, model, estimates, block, demo, xy_labels=None):
    """Same pixel axes in every pane. The model masks come from PyBullet's body/link IDs."""
    rgb, jaws, stacks = model
    rendered = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for mask, colour in zip(jaws + [stacks], (*GRIP_COLOURS, (80, 240, 230))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rendered, contours, -1, colour, 1)
    if estimates:
        for i, (_, height, _) in enumerate(estimates, start=1):
            layers = max(1, round(height / block))
            xy = f"{xy_labels[i-1]} | " if xy_labels is not None else ""
            tag(rendered, f"Tower {i}: {xy}~{layers} blocks | {100*height:.1f} cm visible",
                (6, 21*i), (240, 240, 240), .48)
    else:
        tag(rendered, "Tower not seen", (6, 22), (245, 245, 245), .48)

    def pane(title, image):
        header = np.full((29, image.shape[1], 3), 32, np.uint8)
        cv2.putText(header, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack((header, image))

    source = "Demo input" if demo else "Live Kinect"
    return np.vstack((np.hstack((pane(source + " | colour", bgr),
                                 pane(source + " | cropped depth (colour scale 0.4-4 m)", depth_colour(depth)))),
                      np.hstack((pane("Segmentation | arms, grippers and visible tower", masks),
                                 pane("Model from Kinect | home grippers and inferred stack", rendered)))))


def live(mount, demo=False):
    from contextlib import ExitStack, closing

    from core import config
    from core.paths import CONFIG
    from hardware.kinect_rgbd import open_rgbd
    from monitor.kinect_window import open_window
    from monitor.kinect_layout import Scene, p

    block = float(config.load(CONFIG / "kinect.yaml")["block"]["size"])
    observer = Observer(mount, block)
    jaws = [None, None]
    with ExitStack() as resources:
        device = None if demo else resources.enter_context(closing(open_rgbd()))
        # Check the first live pair before opening either desktop window.
        frame = None if demo else device.frame()
        window = resources.enter_context(closing(open_window()))
        scene = resources.enter_context(closing(Scene(mount, demo=demo, block=block)))
        if demo:
            frame = scene.demo_frame()
        references = scene.gripper_references()
        while p.isConnected(scene.client):
            keys = p.getKeyboardEvents(physicsClientId=scene.client)
            for k in "erq":
                if keys.get(ord(k), 0) & p.KEY_WAS_TRIGGERED:
                    return k
            rgb, depth = frame
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            arms_seen, towers = observer.measure(bgr, depth)
            depth = observer.roi_depth
            view = observer.draw(bgr, arms_seen, towers)
            estimates = observer.tower_models(towers)
            xy_labels = [tower_xy_label(tower) for tower in towers]
            scene.show_towers(estimates, xy_labels)
            scene.show_crop(observer.bounds)
            scene.show_cloud(observer.cloud_xyz, observer.cloud_rgb)
            for i, jaw in enumerate(jaws):
                if jaw is None:
                    jaw = jaws[i] = Jaw.from_home(references[i], bgr, depth)
                    if jaw is None:
                        tag(view, f"Gripper {i+1} unseen - press {i+1} to select", (6, 44+i*22), GRIP_COLOURS[i], .45)
                        continue
                result = jaw.follow(bgr, depth)
                if result is None:
                    tag(view, f"Gripper {i+1} lost - press {i+1} to reselect", (6, 44+i*22), GRIP_COLOURS[i], .48)
                    continue
                x, y, pixels = result
                h, w = pixels.shape
                patch = view[y:y+h, x:x+w]
                patch[pixels] = .4*patch[pixels] + .6*np.array(GRIP_COLOURS[i])
                tag(view, f"gripper {i+1}", (x, y-2), GRIP_COLOURS[i], .45)
            key = window.show(panels(bgr, depth, view, scene.model_view(), estimates, block, demo, xy_labels))
            if key in ("e", "r", "q"):
                return key
            if key in ("1", "2"):
                index = int(key) - 1
                rect = window.select(index+1, bgr)
                if rect[2] and rect[3]:
                    try:
                        jaws[index] = Jaw(rect, bgr, depth)
                    except ValueError as exc:
                        print(exc)
            if device is not None:
                frame = device.frame()
