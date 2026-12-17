GAME 1 (Pick and Place), ROUNDS 1, 2 AND 3 - colour sorting, shape sorting, dynamic sorting
===========================================================================================
Two SO-101 arms sort the objects on the table into the coloured bins. A camera above the table finds the objects and
the bins; nothing is told where they are. The three rounds are the same program with a different rule for which bin an
object belongs in, so they share this one folder.


HOW TO RUN IT                                          (from this folder; no options anywhere)
-------------
  1.  the calibration        ONE script for every game, in <repo>/calibration/:
                                 cd ../calibration
                                 python calibrate.py
                             every step in order, each asked first: the motors, the wrist roll, the camera from
                             the black tape, both arms from 50 poses, the grippers (see its first lines)
  2.  one of:
      python run_colour.py     Round 1: each object into the bin of its own colour
      python run_shape.py      Round 2: each object into the bin its shape belongs to
      python run_dynamic.py    Round 3: the shape rule, with the bins and the objects moved during the round: an arm
                               looks again before every grasp and every drop

  Each of them loads the camera, connects the arms (parked at home), checks the table and plans each arm's first
  object, then waits: press ENTER in the terminal and both arms start (no arm moves before that;
  config/games/pick_and_place_simple.yaml wait_for_enter).

  A round, in order:
      the arms go home (out of the camera's view)
      check the table    which objects and bins are seen; each arm's own list (only it reaches the object and its
                         bin), a "both" list (both arms get near it) and a "handoff" list (neither does it alone)
      pick and place     both arms at the same time, each on its own list, highest points first; after a miss, or
                         its list done, an arm goes home and checks the table again for its own list
      then the both and handoff lists; it keeps looking for new objects until the round's time is up
  q in the camera window or Ctrl+C stops (the arms finish the move running, then park).


WHAT IS IN THIS FOLDER
----------------------
  run_colour.py, run_shape.py, run_dynamic.py     the three rounds
  config/            arms.yaml (ports, home pose); the calibration itself is in <repo>/calibration/ (camera, where
                     the arms stand, motors, joint offsets, gripper), shared by every game;
                     games/pick_and_place.yaml (which bin each object goes in, per round; the points),
                     games/pick_and_place_simple.yaml (the game's settings, each explained), perception.yaml,
                     grasping.yaml
  src/               the code: only what the scripts use (and what <repo>/calibration/calibrate.py runs)
      games/             pick_and_place_simple.py (the game), pick_and_place.py (the camera's detections), rules.py
      state_machine/     check_table.py (the lists), simple_round.py (the round: both arms, the clock, the score),
                         arm_worker.py (one object: plan, grasp, carry, release), coordinator.py (bins, reach)
      perception/        the camera + YOLO segmentation -> where each object and bin is, its colour, its size
      planning/          inverse kinematics (closed form, and M-FRPSO), paths, the planning world, pick_planner.py
      calibration/       calibrate.py (the camera from the tape), arm_fit.py (the arms from what the camera sees)
      hardware/, monitor/, core/
  models/            objects/ (the objects' and the bin's meshes), robot/so101/ (the arm's URDF),
                     yolo/blocks.pt (the trained weights)
  data/              yolo_dataset/: the pictures and labels the model was trained on
  training-notes/    README.txt (the model, the dataset, the training), tools/ (the dataset and training tools)
  videos/            PickPlace.mp4: a run on our practice table


A NEW GRIPPER
-------------
  cd ../calibration; python calibrate.py, and skip every step but:
  Only the jaws or fingers changed (the servo and its horn untouched): step 5, the gripper (a caliper: the
      fingertips' distance at a few openings, in MILLIMETRES).
  The gripper's SERVO replaced, or its horn taken off and put back: step 1, that arm's motors (LeRobot calibrates
      the WHOLE arm's joints again), then every step after it for that arm: 2 the wrist roll, 3 and 4 the camera
      and the arms' bases, 5 the gripper. The recorded poses of the other games (the pour poses, the tower's
      sweeps) are recorded again.


SETTING UP A COMPUTER
---------------------
  Ubuntu, Python 3.10 - 3.12; pip install -r requirements.txt; LeRobot and the ZED SDK (see requirements.txt).
  The arms' USB names: config/arms.yaml (src/hardware/99-so101-arms.rules is the udev rule that gives them).
