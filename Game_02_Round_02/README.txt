GAME 2 (Two-Arm Coordination), ROUND 2 - FOLDING
================================================
Both SO-101 arms fold the 300 mm cloths: each arm takes the cloths in front of it, folds every one in half, then to
a quarter. A camera above the table finds each cloth and its corners; nothing is told where they lie.


HOW TO RUN IT        
-------------
  1.  python colours.py        when the light or the cloths have changed: lay the four cloths flat and apart; their
                               colours are measured and saved in config/games/cloth_folding.yaml
  2.  python run.py            the game: both arms at once, halves first, then quarters

  The camera and the arms are calibrated by the ONE calibration of all the games: cd ../calibration; python
  calibrate.py (the motors, the camera from the tape, both arms from 50 poses, the grippers) -> <repo>/calibration/.

  python calibrate_grip.py     to tune: ONE cloth, one arm, folded again and again. A tuning window opens in the
                               browser (a page from this computer only): the speeds, the first fold's middle and
                               end points, the pull back, the second fold's top and end point as number boxes,
                               saved into config/games/cloth_folding.yaml

  A round, in order (four cloths in a row, two in front of each arm; both arms do the same, mirrored):
      start        both arms home; the second arm starts 5 s after the first
      first cloth  the inner one: pulled straight back towards the arm (and a little outwards); folded in half from
                   its bottom outer corner; folded to a quarter (the half's near short edge lifted straight up, the
                   camera looks again at the top, then level, round the corner and straight down onto the far edge)
      make room    the outer cloth is moved a little further away; the finished quarter is dragged out of the way,
                   straight back and then sideways, to a spot outside the tape
      second cloth the outer one: brought in (straight back into reach, sideways, then to its place); folded in
                   half from its corner towards the table's middle; folded to a quarter; it stays where it is
      finish       the parked quarter is found again by its colour and dragged back inside the tape
  The camera looks after every fold (the arm at home). A grip that missed, a fold that cannot be planned where the
  cloth lies, a half out of reach: pulled or brought closer and tried again, as often as it takes; a cloth that
  cannot be moved or folded is parked and the arm goes on with its next one. q stops both arms.


WHAT IS IN THIS FOLDER
----------------------
  colours.py, run.py      the two steps above
  calibrate_grip.py       tuning the grip (after a gripper was changed): ONE cloth, one arm, folded again and
                          again with the settings read again before each fold; its first lines list the values
  config/                 arms.yaml (the calibration itself: <repo>/calibration/),
                          games/cloth_folding.yaml
  src/                    the code, as on our development branch:
      games/cloth_folding/    fast_fold.py,
                              fold_half.py, drag.py, workflow.py, colours.py,
                              the views
      perception/cloth/       the tape -> a top view in mm, the table's colour learnt from each picture, the cloths,
                              their corners and fold state, lifted corners from depth
      perception/arm_model.py the arms drawn from their joint angles, to leave them out of the picture
      planning/, hardware/, calibration/, core/
  models/                 mobile_sam.pt (the segmentation model's weights), robot/so101/ (the arm's URDF)
  training-notes/         README.txt: how the cloths are found, and how teleoperation gave us the fold
  videos/                 the runs' videos


HOW IT WORKS
------------
  PERCEPTION, live: the black tape round the working area gives a top view of the table in millimetres. The table's
  colour is learnt from each picture; what differs from it and has a cloth's colour (colours.py) is where a cloth
  lies, and that region's outline gives the cloth's four corners; its size tells its state (flat 300 x 300, half
  300 x 150, quarter 150 x 150). A learned segmentation model, SAM (Segment Anything; MobileSAM,
  models/mobile_sam.pt, run on this computer), runs beside this in a process of its own: given the box round each
  cloth it draws the cloth's outline and checks the colour's against it (config "sam" use: background). With
  use: outline the corners are fitted to SAM's outline instead; that is slower, so it is not the default.
  The arms are left out of the picture from their joint angles.
  DECISION: each cloth goes to the arm on its side. For every fold the whole move is planned from the corners seen
  (in a planning process per arm, so one arm planning never stops the other moving): which corner to grip, the
  way over the cloth, where it is laid down; a cloth out of reach is pulled closer first.
  MANIPULATION: the gripper comes straight down on the corner, closes all the way (a cloth is only held with the
  jaws shut) and carries the corner over in one non-stop move; the second fold grips the middle of the half's short
  edge and lays it on the far edge. Cloths are moved over the table with a closed fingertip pressed on them.
  One key press starts it; q stops.
