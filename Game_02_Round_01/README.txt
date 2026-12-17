GAME 2 (Two-Arm Coordination), ROUND 1 - POURING
================================================
Two SO-101 arms pour the rice from the source container ("cup") into the target bowl: one arm grasps and tilts the
cup, the other holds the bowl up under it. A camera (ZED) above the table finds both objects.


HOW TO RUN IT                                          (from this folder; no options anywhere)
-------------
  1.  the calibration        ONE script for every game: cd ../calibration; python calibrate.py (the motors, the
                             camera from the black tape round the working area, both arms from 50 poses, ...)
  2.  python pose_pink.py      teleop: the END of the pour with the PINK arm holding the cup, blue the bowl. ONE pose
                               (the cup over the bowl, tipped until the rice pours), Enter: it is checked (both
                               wrists inside their limits, the cup level and tipped, the bowl held from above with
                               the MOVING finger inside it, the cup over the bowl) and saved. The pour's start is
                               worked out from it: the same pose with the cup upright
  3.  python pose_blue.py      the same with the BLUE arm holding the cup, pink the bowl
  4.  python run.py            the game

  run.py, in order
      set up      the camera and the model start detecting in their own thread, each arm gets its own planner
                  process, both arms connect and go home, the windows open, the poses near the pour are searched once
      get ready   NOTHING MOVES. The camera detects all the time; each time the cup and the bowl stand still
                  somewhere new it decides which arm takes which and plans both grasps, then says
                      READY: cup -> follower_pink, bowl -> follower_blue; the arms go straight to the grasps.
      START       Enter, on the judges' signal: both arms move at once, each in its own thread at its own speeds
                  (nothing is looked at or planned any more). The round's time counts from the Enter.
      again       after the round it gets ready for the next run by itself.


WHAT IS IN THIS FOLDER
----------------------
  pose_pink.py, pose_blue.py, run.py     the steps above
  config/            every setting and calibration value
      arms.yaml                  the four arms: ports, USB serials, leader -> follower pairs, where each follower
                                 stands on the table (base), the home pose
      (the calibration is not here: <repo>/calibration/, the one every game reads)
      ../calibration/camera.yaml    the camera's place over the table
      ../calibration/<arm>/motors.yaml          each arm's LeRobot motor calibration (lerobot-calibrate)
      ../calibration/<arm>/joint_offsets.yaml   the followers' fine joint corrections; bases.yaml: where they stand
      calibrate.yaml             the taped working area's size (what the camera calibration fits)
      rice_pour.yaml             the game's settings (grasp heights, each arm's speeds, the pour), each explained
      rice_pour_positions.yaml   the recorded pour poses                     (written by pose_pink.py / pose_blue.py)
  src/               the code
      rice_pour/     round.py     the round: its states, the two arms' threads, the live camera thread, the
                                  planner processes, the wait for the start, the safe stops
                     pouring.py   the camera + model, who takes what, the grasp / carry / put-down plans, the moves
                     poses.py     the teleop recording; load.py the arms' load from their motor currents;
                     views.py     the windows; test_round.py the offline tests
      perception/    the camera as a pinhole model: pixel <-> point on the table
      planning/      ik.py (M-FRPSO inverse kinematics), rrt_connect.py (path planner), sim.py (the planning
                     world in PyBullet), planner.py (a sequence of points), kinematics.py (forward kinematics)
      hardware/      arm.py (connect, smooth motion, sag compensation), gripper.py (opening, closing with current
                     feedback), joint_offsets.py
      calibration/   camera.py: the fit of the camera from the tape
      monitor/       the 3D view, the grasp numbers, the event log, the timer
      core/          paths, YAML config, the arms' settings, the events the views listen to
  models/            pouring.pt (the bowl / cup model's weights), objects/ (the cup's and the bowl's meshes),
                     robot/so101/ (the arm's URDF and meshes)
  data/              yolo_pouring/: the pictures and labels the model was trained on
  training-notes/    how the model was made (README.txt there), the tools that made the dataset and trained it
  videos/            RicePouring.mp4: a run on our practice table
  outputs/           (not in git) what each run writes: see "What a run writes"


SETTING UP A COMPUTER
---------------------
  - Ubuntu, Python 3.10 - 3.12; pip install -r requirements.txt; LeRobot and the ZED SDK (see requirements.txt)
  - The model: models/pouring.pt (config/rice_pour.yaml "weights").


THE SYSTEM
----------
  Hardware    2 SO-101 follower arms
              1 ZED 2i stereo camera fixed above the table, looking down, 1 computer that everything is plugged into by USB. No network is used.
  Sensors     the camera (colour + depth); each servo's position and current (the gripper's current tells when it
              holds something, the arm's current the weight it carries)
  Software    Python. LeRobot talks to the servos; the ZED SDK gives the picture and the point cloud; Ultralytics
              runs the YOLO model; The inverse kinematics, the path planner, the motion and the round's logic are our own
              code in src/.
  AI          one learned model: YOLO11n-seg, fine-tuned on our 440 pictures, finds the cup and the bowl in every
              frame (training-notes/README.txt)


HOW IT WORKS (perception -> decision -> manipulation)
------------
  1. PERCEPTION: finding the cup and the bowl
     (src/rice_pour/pouring.py BowlCupCamera; runs in its own thread via round.py LiveCamera)
    - YOLO11n-seg finds the outline of the cup and of the bowl in the colour image.
    - Each outline is projected down to the height of the object's rim (known from its 3D model). A circle fitted
      to that gives the object's centre and radius on the table. The rims are too thin for the depth camera to
      measure well, so depth is not used for this.
    - Depth is used to check the cup is standing up. A cup lying down stops the round before anything moves.
    - The camera's position comes from <repo>/calibration/calibrate.py. Each reading is the median of the last 6 frames.
    - While the arms move, the camera only records. It detects again only when needed: after a missed cup grasp,
      or after an object has been moved to the middle or in front of its arm.
 
  2. DECISION: who does what
     (src/rice_pour/round.py, states DETECT .. PLAN; done before the start signal when possible)
    - Check: both objects are in the work area and in reach, and the cup is standing. If not, the round stops
      and says why.
    - Assign: each arm takes the object on its own side. If both are on one side, that arm first moves one of
      them to the middle for the other arm (preferably the bowl). Each assignment has its own recorded pour pose.
    - Plan the grasps:
        cup:   from the side, kept level, about 9.3 cm up (up to 2 cm higher if needed to reach it)
        bowl:  by the rim, from above, in line with its arm's base
      Inverse kinematics (M-FRPSO, a particle swarm search) finds the arm poses, and RRT-Connect finds a
      collision-free path with the other object as an obstacle. Both arms plan at the same time.
      If the cup can't be grasped where it is, it is first moved in front of its arm.
    - No positions are stored: every round is planned from what the camera sees.
 
  3. MANIPULATION: the pour
     (states GRASP .. FINISH; direct round, config/rice_pour.yaml competition.direct: true)
    Each arm runs on its own and they only sync at four signals:
      bowl arm:  grasp rim, lift, move to hold pose                       -> "bowl ready"
                 wait for "cup clear", move aside, lower, release         -> "bowl down", go home
      cup arm:   grasp from the side, lift
                 wait for "bowl ready", move to pour pose, tilt and pour,
                 tilt back upright, move away                             -> "cup clear"
                 lower, release                                           -> "cup down", go home
    - A grasp is confirmed when the gripper's motor current rises. If the cup gripper closes fully, it missed:
      the arm goes home, the camera looks again, and it tries again.
    - Carries keep the objects level. Objects are set down from 5 mm above the table.
    - The arms are not checked against each other while moving. The recorded poses and the signals keep them apart.
    - Any failure (no plan, an object dropped, or pressing q) stops the round: anything held is put down and the
      arms go home.
 