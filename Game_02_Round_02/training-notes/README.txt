TRAINING NOTES - Game 2 (Two-Arm Coordination), Round 2 - Folding
=================================================================

OUR APPROACH: PSEUDO IMITATION LEARNING
---------------------------------------
  Rather than have an AI model work out HOW to fold a cloth, we showed it ourselves. We folded the cloths by
  teleoperation (each follower arm driven from its leader arm) until a fold worked every time, and the steps of
  those demonstrations, in the same order, became the program's flow. We call this pseudo imitation learning: the
  behaviour comes from our demonstrations, but it is written into the program by us; no policy network is trained
  on the demonstrations and no recorded motion is replayed.
  During a run nothing is fixed in advance: where each cloth lies, which corner to grip and where to put it down
  are worked out from the camera's picture every time.


THE MODEL            ../models/mobile_sam.pt
---------
  task            segmentation: the outline of each cloth in the camera's picture
  model           SAM, Segment Anything (Meta AI), its small version MobileSAM
  framework       Ultralytics (PyTorch), run on the competition computer; no network is used
  pre-trained     used as published: trained by its authors on the SA-1B dataset (11 million pictures). We did NOT
                  train or fine-tune it, and there is no dataset of ours for this round
  used by         ../src/perception/cloth/sam.py: SAM is given the top view of the table and the box round each
                  cloth, and returns that cloth's outline
  how it is used  two ways (config games/cloth_folding.yaml "sam" use):
                    background (the default): SAM runs beside the camera's looks in a process of its own, every
                      few seconds, and checks the colour's outline of each cloth against its own. The corners
                      the gripper goes to come from the colour's outline; no fold waits for SAM. We run it this
                      way because in every look it took the processor from the path planners and the round
                      became much slower
                    outline: SAM runs in every look and the cloth's corners and state are fitted to ITS outline,
                      where it agrees with the colour's region of that cloth


PERCEPTION, STEP BY STEP
------------------------
  Our YOLO model (Game 1 and the Final: ../../Game_01_Round_01_02_03/training-notes/README.txt) was trained on the
  rigid 3D-printed objects, not on cloths. Here colour says WHERE each cloth is, and SAM gives its outline:
    - colours.py measures the four cloths' colours once, lying flat and apart, under the lights of the day
      (saved in config/games/cloth_folding.yaml)
    - during a round each picture is turned into a top view of the table from the black tape, the table's own
      colour is learnt from that picture, and every region of a cloth's colour is a cloth
    - SAM draws each cloth's outline too (above): a check beside the looks, or the outline used, by the setting
    - a cloth's size says what it is: flat (about 300 x 300 mm), folded in half, or folded to a quarter; its
      corners are the corners of its outline
  There is no stored dataset for this round: the colours are measured again on the day.


TUNING
------
  The speeds, heights and distances of each move are settings (config/games/cloth_folding.yaml), tuned on the real
  arms with calibrate_grip.py: one cloth, one arm, folded again and again.
