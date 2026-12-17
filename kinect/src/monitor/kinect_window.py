"""Four-pane viewer and native-resolution jaw selection for desktop and headless OpenCV builds."""
from contextlib import suppress

import cv2

TITLE = "Kinect | 1 / 2 select grippers | E edit mount | R edit crop | Q quit"
SIZE = (960, 764)


class OpenCVWindow:
    def show(self, frame):
        cv2.imshow(TITLE, frame)
        key = cv2.waitKey(20) & 255
        if key == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return "q"
        return chr(key).lower()

    def select(self, number, bgr):
        title = f"Select gripper {number} | Enter accepts, C cancels"
        try:
            return cv2.selectROI(title, bgr, showCrosshair=True, fromCenter=False)
        finally:
            with suppress(cv2.error):
                cv2.destroyWindow(title)

    def close(self):
        with suppress(cv2.error):
            cv2.destroyWindow(TITLE)


class PygameWindow:
    def __init__(self):
        try:
            import pygame
        except ImportError as error:
            raise SystemExit("This OpenCV has no desktop window backend. In the active environment run: "
                             "python -m pip install pygame") from error
        self.pg = pygame
        self.closed = False
        try:
            pygame.display.init()
            self.screen = pygame.display.set_mode(SIZE, pygame.RESIZABLE)
            pygame.display.set_caption(TITLE)
        except pygame.error as error:
            pygame.display.quit()
            raise SystemExit(f"Could not open the Kinect display: {error}") from error

    def surface(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.pg.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")

    def show(self, frame):
        pg = self.pg
        if self.closed:
            return "q"
        action = None
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.closed = True
                return "q"
            if event.type == pg.KEYDOWN:
                if event.key in (pg.K_ESCAPE, pg.K_q):
                    return "q"
                action = pg.key.name(event.key)
        # Preserve the camera aspect ratio when the desktop window is resized.
        image = self.surface(frame)
        area = image.get_rect().fit(self.screen.get_rect())
        self.screen.fill((0, 0, 0))
        self.screen.blit(pg.transform.scale(image, area.size), area)
        pg.display.flip()
        return action

    def select(self, number, bgr):
        pg = self.pg
        original_size = self.screen.get_size()
        image = self.surface(bgr)
        self.screen = pg.display.set_mode(image.get_size())
        pg.display.set_caption(f"Drag around gripper {number} | Enter accepts, C cancels")
        start = end = None
        try:
            while True:
                self.screen.blit(image, (0, 0))
                rect = None
                if start is not None and end is not None:
                    rect = pg.Rect(start, (end[0]-start[0], end[1]-start[1]))
                    rect.normalize()
                    rect = rect.clip(image.get_rect())
                    pg.draw.rect(self.screen, (255, 235, 40), rect, 1)
                pg.display.flip()
                event = pg.event.wait()
                if event.type == pg.QUIT:
                    self.closed = True
                    break
                if event.type == pg.KEYDOWN:
                    if event.key in (pg.K_RETURN, pg.K_SPACE) and rect and rect.width and rect.height:
                        return tuple(rect)
                    if event.key in (pg.K_ESCAPE, pg.K_c, pg.K_q):
                        break
                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                    start = end = event.pos
                elif event.type == pg.MOUSEMOTION and start is not None and event.buttons[0]:
                    end = event.pos
                elif event.type == pg.MOUSEBUTTONUP and event.button == 1 and start is not None:
                    end = event.pos
        finally:
            if not self.closed:
                self.screen = pg.display.set_mode(original_size, pg.RESIZABLE)
                pg.display.set_caption(TITLE)
        return 0, 0, 0, 0

    def close(self):
        self.pg.display.quit()


def open_window():
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    except cv2.error:
        window = PygameWindow()
        print("Kinect display: Pygame (OpenCV HighGUI unavailable)", flush=True)
        return window
    window = OpenCVWindow()
    try:
        cv2.resizeWindow(TITLE, *SIZE)
    except BaseException:
        window.close()
        raise
    print("Kinect display: OpenCV", flush=True)
    return window
