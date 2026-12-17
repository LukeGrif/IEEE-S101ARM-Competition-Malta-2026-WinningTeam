TRAINING NOTES - Game 2 (Two-Arm Coordination), Round 1 - Pouring
=================================================================

The one learned model of this round finds the source container ("cup") and the target bowl in the camera image.
Everything after it (where they stand on the table, which arm takes which, the grasps, the paths) is computed from
its output: see ../README.txt, "How it works".


THE MODEL
---------
  task            instance segmentation: an outline (mask polygon) per object
  classes         0 = bowl, 1 = cup            (data/yolo_pouring/classes.txt)
  architecture    YOLO11n-seg (Ultralytics YOLO11, the "nano" segmentation model)
  framework       Ultralytics (PyTorch)
  pre-trained     started from Ultralytics' yolo11n-seg.pt (pre-trained on COCO), fine-tuned on our own pictures
  weights         ../models/pouring.pt   (the best.pt of the training run)
  used by         ../src/rice_pour/pouring.py, class BowlCupCamera: model.predict on every camera frame, at the
                  frame's own size (imgsz 1280), confidence threshold 0.4 (config/rice_pour.yaml conf); the most
                  confident mask of each class is kept


THE DATASET          ../data/yolo_pouring/
-----------
  origin          our own: pictures taken by the team with the competition camera (ZED 2i, left image) fixed above
                  our practice table, of the 3D-printed source container and target bowl
  size            440 pictures, 1280 x 720, JPG; 640 labelled objects: 289 bowls, 351 cups
                  246 pictures with both, 148 with one, 46 with neither (the empty table, arms, hands: negatives)
  collected       13 November 2026 onwards, with tools/dataset_generation.py: a live preview of the camera; a key
                  saves one picture, or one is saved every interval while the objects are moved around the working
                  area (different places, the cup standing and lying, the arms in and out of view)
  structure       images/<name>.jpg
                  labels/<name>.txt     YOLO segmentation format: one line per object,
                                        <class> x1 y1 x2 y2 ...  (the polygon, as fractions of the picture's size)
                  classes.txt           bowl, cup
                  roi.json              the part of the picture used for training: the whole picture (1280 x 720)
  labelling       semi-automatic, tools/dataset_segmentation.py: a click on an object and SAM (Segment Anything,
                  Ultralytics' sam_b.pt) draws its mask; a person checks every mask, corrects it with more clicks
                  and confirms it. tools/view_labels.py shows the saved labels to check them again
  preprocessing   tools/roi.py apply crops every picture and its labels to roi.json (here: no crop);
                  tools/prepare_dataset.py splits them at random (seed 0) into 80 % training / 20 % validation
  augmentation    Ultralytics' default training-time augmentation (colour jitter, scale, translation, left-right
                  flip, mosaic); nothing was added and no augmented pictures are stored


THE TRAINING         tools/train_seg.py
------------
  command         python training-notes/tools/pouring_dataset.py train
  what it does    YOLO("yolo11n-seg.pt").train(data=data.yaml, epochs=100, imgsz=1280, batch=-1)
                  imgsz: the pictures' longer side, so they are not scaled down (the rim's outline matters: the
                  object's position is computed from it); batch -1: Ultralytics picks it from the GPU's memory
  everything else Ultralytics' defaults (optimizer, learning rate, augmentation); the exact values of the run are
                  in its args.yaml
  evaluation      on the validation split, by Ultralytics: box and mask precision, recall, mAP50, mAP50-95 per
                  epoch (results.csv), and on the real table with tools/live_seg.py (the model on the live camera)

  TO ADD BY THE TEAM (they are on the training computer, not in git: the old repository ignored runs/):
    run/              the folder of the run the submitted weights come from (runs/pouring/<run>/ in the development
                      repository): args.yaml, results.csv, results.png, the confusion matrix, the validation
                      pictures
    results           copy the last line of results.csv here: mask mAP50 = ...., mask mAP50-95 = ....,
                      precision = ...., recall = ....; and the computer it was trained on (GPU), how long it took


REPRODUCING IT       (from the game folder; needs the ZED SDK for capture / live, a GPU for training)
--------------
  python training-notes/tools/pouring_dataset.py status     pictures / labels / models so far
  python training-notes/tools/pouring_dataset.py capture    more pictures (s = save one, a = auto, q = quit)
  python training-notes/tools/pouring_dataset.py label      label them (bowl, n, cup, n: saved, next picture)
  python training-notes/tools/pouring_dataset.py view       check the labels
  python training-notes/tools/pouring_dataset.py train      crop, split, train -> training-notes/runs/<run>/
  python training-notes/tools/pouring_dataset.py live       the newest model on the live camera
  then copy training-notes/runs/<run>/weights/best.pt to models/pouring.pt


HOW WE WORKED OUT THE FLOW: TELEOPERATION
-----------------------------------------
  Our rule: if we can do the task ourselves by teleoperation (each follower arm driven from its leader arm), the
  arms can do it, so the same steps in the same order become the program's flow. We did every game by hand
  first, and programmed the flow that worked.
  The two pour poses of each arm (where the cup is held and tilted, where the bowl is held) ARE recorded by
  teleoperation: pose_pink.py and pose_blue.py let us bring the arms to the pose with the leader arms and save it.
  Those poses are replayed; everything before them (finding the objects, the grasps, the paths) is computed.


WHAT IS NOT LEARNED
-------------------
The grasps, the inverse kinematics (M-FRPSO, a particle swarm search), the paths (RRT-Connect) and the round's state
machine are computed, not trained. The pour's two poses per arm are recorded once by teleoperation (leader arm ->
follower arm, pose_pink.py / pose_blue.py): a pose demonstration, not a trained policy. See ../README.txt.
