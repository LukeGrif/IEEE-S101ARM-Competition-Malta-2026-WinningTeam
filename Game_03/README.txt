FINAL - TOWER CONSTRUCTION DUEL
===============================
One SO-101 arm stacks a single-column tower of cubes at a spot chosen on the table. A camera above the table finds
the cubes; nothing is told where they lie. The other arm stays parked at home, or (options below) clears the table
with recorded sweeps first, or adds a cube of its own.

This game is built on Game 1's code: the camera and the YOLO model, the grasp planner and the arms' motion are the
ones in ../Game_01_Round_01_02_03/ (its src/, config/ and models/), which run.py puts on the path. Only what is the
tower's own is in this folder.


HOW TO RUN IT                                          (from this folder)
-------------
  1.  the calibration        ONE script for every game: cd ../calibration; python calibrate.py (the motors, the
                             camera from the tape, both arms, the grippers) -> <repo>/calibration/
  2.  python run.py --arm pink --calibrate-height
                             once for the arm that builds (pink or blue): put the first cube where the tower is to
                             stand and click the middle of its top face in the camera window, then add one cube at
                             a time (10 layers), Enter after each. The camera's height reading is fitted to the
                             known heights and saved with the spot
                             -> <repo>/calibration/<arm>/game3_rgb_height.yaml
  3.  python run.py --record-sweep
                             only if Pink is to sweep before the build: the pink arm goes limp and is moved by
                             hand to the two sweeps' start and end poses (--record-sweep middle: the raised pose
                             between them) -> <repo>/calibration/follower_pink/game3_sweep_poses.yaml
  4.  python run.py          the game. It asks the height in blocks (5 by default, up to 10) and, when Pink
                             builds, how many sweep cycles Pink does first (0 = none). In the camera window a
                             click moves the tower's spot (the arm's inner and outer reach are drawn as rings);
                             Enter starts.

  Options of run.py (python run.py --help lists them all)
      --arm pink|blue        the arm that builds (not needed when only one arm has a saved height calibration)
      --height N             the tower's height in blocks, without the menu
      --sweeps N             Pink's sweep cycles before the build, without the question
      --sweep-gripper 0-100  the gripper's opening during the sweeps
      --blue-assist          Pink builds; Blue goes first, looks for a blue cube standing as a base and puts one
                             cube on it, taking turns with Pink's sweep cycles
      --tower-xy X Y         the tower's spot for this run (TABLE frame, metres)
      --workers N            how many planning processes (up to 4 by default)
      --headless             no windows (the spot must be saved or given)


WHAT IS IN THIS FOLDER
----------------------
  run.py             the steps above: the menu, the height calibration, the camera window, the two arms' turns
  config/tower.yaml  the tower's own settings (the cube's size and colours, the height reading, the sweeps' speed)
  src/               the tower's own code
      stack.py           the build: which cube next, the plans raced in the planning processes, pick, carry, set
                         down, the retries and the recoveries
      pink_sweep.py      Pink's sweeps: recording the poses by hand, replaying them
      tower_vision.py    the tower's height from the camera's picture
  tests/             test_stack.py: the build loop without servos or a camera (pytest tests, from this folder)
  models/yolo/       blocks.pt: the blocks model's weights, the same file as Game 1's (the one that is loaded:
                     ../Game_01_Round_01_02_03/models/yolo/blocks.pt)
  data/              yolo_dataset/: the pictures and labels the blocks model was trained on
  training-notes/    README.txt: the model, the dataset, the training
  videos/            TowerStacking.mp4: a run on our practice table (see videos/README.txt)

  From Game 1 (../Game_01_Round_01_02_03/): src/perception (the camera + YOLO segmentation), src/planning (inverse
  kinematics, RRT-Connect paths, the planning world, the grasp plans), src/state_machine/arm_worker.py (one object:
  grasp, lift, carry, release), src/hardware (the arms, the grippers), config/ (the arms, the grasps, the camera's
  settings) and models/ (the cubes' meshes, the arm's URDF).


HOW IT WORKS
------------
  PERCEPTION: Game 1's camera and YOLO segmentation model find the cubes in every frame; here every game piece the
  model sees is taken as a cube, and an upright cube's outline is fitted for the middle and the turn of its top
  face. The tower's height is read from the same picture (src/tower_vision.py): seen from above, a tower is drawn
  out into a streak pointing away from the point under the camera, and how far the streak reaches gives the height
  of its top. The reading is corrected with the fit of --calibrate-height.

  DECISION (src/stack.py): the cubes in the arm's reach that are not part of the tower are the candidates, the
  ones standing free at the edge of a pile first. Their pick-and-stack plans are worked out at the same time in
  several planning processes and the first good one is taken. A cube that was missed goes to the end of the queue
  and the others are tried first. A cube already standing at the spot counts as the first layer. When the picture
  changes while planning, it looks again.

  MANIPULATION: Game 1's arm worker does the pick (the grasp checked by the gripper's motor current), the lift and
  the carry; the cube is set down on the tower at the height the layers so far give, released, and the arm goes
  home so the camera sees the table. A carry or a descent that does not arrive is undone and the cube put back
  where it was picked up; a cube that slipped is looked for again.


THE AI
------
  One learned model: YOLO segmentation (Ultralytics), fine-tuned on our own pictures (data/yolo_dataset), finds the
  cubes and their outlines in every frame. Their positions and turn come from the outlines; the grasps, the paths
  and the tower's layers are planned from them.


THE EARLIER TOWER GAME
----------------------
  Before the competition this folder held a different program: pink building while blue fed it cubes, with a throw
  at the other team's tower aimed by a Kinect. It is in the repository's history and on the branch "final".
  The Kinect's viewer (the other team's arms and tower) is kept, in ../kinect/.
