THE KINECT - watching the other team's tower
============================================
An Xbox 360 Kinect (Kinect v1) on a stand beside our table looks across at the other team's table in the Final. This
program shows what it sees: the other team's two arms, their grippers, their tower with its height in blocks and
where it stands, and loose blocks in the receiving square. It only watches: it moves no arm, and no game in this
repository needs it (../Game_03/run.py builds our tower without it).

It is a program of its own: its code, settings and models are all in this folder. From the rest of the repository
it reads only the calibration (../calibration/: where our arms stand, bases.yaml; where the ZED is, camera.yaml) and
it keeps its own there (../calibration/kinect_mount.yaml).


HOW TO RUN IT                                          (from this folder)
-------------
  python calibrate_kinect.py           the Kinect's views with the saved mount; the first run saves the bench
                                       setup below as ../calibration/kinect_mount.yaml
  python calibrate_kinect.py --edit    type in the tape measurements of where the Kinect stands
  python calibrate_kinect.py --edit-roi   change only the point cloud crop
  python calibrate_kinect.py --demo    the same views with a six-block test tower, no Kinect needed
  python calibrate_kinect.py --layout  only the 3D layout, no Kinect needed
  python kinect_view.py                the same program (the name the viewer had before)
  python -m pytest tests               the tests: no camera, no motors


WHAT IS IN THIS FOLDER
----------------------
  calibrate_kinect.py, kinect_view.py     the steps above
  config/            kinect.yaml (the cubes' size), perception.yaml (the block colours), arms.yaml (the arms: their
                     home pose for the drawn layout; where they stand comes from ../calibration/bases.yaml)
  src/               the code
      calibration/kinect_mount.py     the mount: the measurements, the Kinect's place from them, the crop
      hardware/kinect_rgbd.py         the Kinect's colour and registered depth through libfreenect
      hardware/kinect.py              the Kinect's lens constants; the Python-freenect driver and a made-up Kinect
      perception/kinect.py            the other team's arms and tower in the picture and the depth
      perception/kinect_observer.py   the observer: the grippers, the towers, the receiving square, the four panes
      perception/colour.py            the block colours
      monitor/kinect_window.py, kinect_layout.py     the four-pane window; the 3D layout in PyBullet
      core/                           paths, YAML config, the arms' settings
  models/            objects/ (the Kinect's and the ZED's models for the layout), robot/so101/ (the arm's light URDF)
  tests/             test_kinect_mount.py

  Not here: the earlier program that sent the tower's bearing to the arm that threw at it (kinect_bearing.py). It
  needs the throwing game's code; both are on the branch "final" (Game_03/).


THE MOUNT, THE VIEWS AND THE CROP
---------------------------------
  On Ubuntu 24.04 install the Kinect v1 driver once with sudo apt install freenect.
  In a lerobot environment with headless OpenCV, run python -m pip install pygame for
  the panel window and gripper selection. Close freenect-glview before opening the
  observer. With no Python freenect module, the viewer opens a single camera handle
  through native libfreenect callbacks for RGB and registered millimetre depth.
  From this folder, run python calibrate_kinect.py or python kinect_view.py. Both open the
  USB Kinect and the orbitable PyBullet scene. On first use the viewer saves the bench
  setup in ../calibration/kinect_mount.yaml. It reuses the saved file on every launch.
  The initial lens is 27.5 cm from our midpoint towards Pink (-90 degrees), 10 cm above
  the tabletop, level, with zero yaw. The initial origins are 232 cm apart and the
  opposing shoulder pan axes are 50 cm apart. An existing calibration takes priority.

  The four panes show full Kinect colour, cropped registered depth, segmentation, and a model
  rendered from the same lens position, yaw and pitch. Yellow crosses on the mask pane
  mark the projected opposing bases. The model shows gripper outlines at the reference
  home poses and reconstructs a stack of cubes for each visible tower. Its label gives
  the visible top above the table and estimated number of blocks. If the top is hidden,
  height can read low. A stack disappears when its detection is lost. Use a known stack
  to check height and the yellow crosses to check camera alignment.

  For each visible tower, the segmentation, model pane and PyBullet stack label show
  the X and Y of the centre of its footprint in centimetres. Zero is the midpoint of
  the opposing shoulder pan axes. Standing behind Pink facing the opponents, positive
  X is farther away and positive Y is left. A tower 35 cm towards us and 8 cm to
  our left from that midpoint reads X -35, Y +8 cm. The crop and XY readout share
  the same origin each frame. The segmentation footer names its source.
  In Python, each tower returned by Observer.measure has tower["opponent_xy_cm"]
  (signed X, Y in cm) and tower["opponent_origin_source"].

  The orange outline in PyBullet and the segmentation pane marks the receiving
  pickup area. Its 10 x 10 cm square is centred 10 cm towards our side from
  the saved receiving midpoint, halfway between the two receiving bases.
  At 232 cm spacing, its edges are 217 to 227 cm forward from our midpoint
  and 5 cm either side of centre. The outline stays put when the tower moves
  or the observer locks onto the arms. The pickup readout names each visible
  loose red or blue block whose estimated footprint fits inside the square,
  allowing for rotation. "No loose block seen" can also mean missing depth
  or an obstructed view. Use --demo to check with a blue cube and a red tower.

  Press E in either view to edit the tape measurements in the terminal, or start with
  python calibrate_kinect.py --edit. Press Enter to keep each value. The script saves the
  completed measurements before reopening the views, even if the camera is unplugged.
  Measure horizontally from the midpoint of our shoulder pan axes to the point under
  the Kinect colour lens. Bearing is the direction to that point. Yaw is where the lens
  looks. Stand behind Pink facing the other team: 0 degrees is straight ahead, positive
  angles point right, negative angles left. Downward pitch is positive. Both team
  midpoints are assumed aligned, on a common tabletop, and the camera is level in roll.

  Press R in either view, or run python calibrate_kinect.py --edit-roi, to change only
  the point cloud crop. Enter keeps the displayed value. Both editors save to the same
  file. Older mount files inherit the crop defaults. All five margins are centimetres:
  55 towards us and 22 behind the opposing midpoint, 45 beyond each opposing shoulder,
  6 below the tabletop and 65 above it. With 232 cm between teams and 50 cm between
  opposing shoulders, that initially keeps 177 to 254 cm forward of our midpoint and
  70 cm to either side. These distances run along the table even when the lens is turned.

  The green box in PyBullet outlines the crop. The coloured dots are a sample of the
  current Kinect points inside it. The depth pane and arm, gripper and tower segmentation
  use the full retained depth. The crop starts at the taped opposing midpoint. After
  eight consecutive frames with two stable arm bases close to the predicted shoulders,
  it uses their estimated midpoint and holds it through occlusion. The segmentation
  pane shows the current source. E or R reopens the viewer and starts acquisition again.
  To keep a tower on the opponents' near edge, set the towards-us margin far enough
  to include the front face of its nearest block.

    python calibrate_kinect.py --demo    same views with a six-block test tower, no USB
    python calibrate_kinect.py --layout  orbitable layout only, no USB

  The model's arms are layout references. The live arm masks are automatic. For the
  live grippers the viewer checks home-pose silhouettes against observed shape and depth,
  then tracks each match. Press 1 or 2 to select a gripper manually in a frozen colour
  image. Include a small background margin and press Enter. Q closes the observer.
  Run one Kinect program per USB device.
