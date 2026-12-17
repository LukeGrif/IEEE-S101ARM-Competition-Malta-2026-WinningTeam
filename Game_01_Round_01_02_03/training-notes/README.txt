TRAINING NOTES - Game 1 (Pick and Place), Rounds 1-3
====================================================

Two things went into this game: ONE trained model, which finds the objects and the bins in the camera's picture,
and TELEOPERATION, with which we worked out how the arms should move before we programmed it. Nothing else is
learned: the grasps, the inverse kinematics, the paths and the round's decisions are computed.


THE MODEL            ../models/yolo/blocks.pt
---------
  task            instance segmentation: an outline (mask) per object
  classes         0 = cube, 1 = cylinder, 2 = dodecahedron, 3 = hexagonal, 4 = bin
  architecture    YOLO11n-seg (Ultralytics YOLO11, the "nano" segmentation model)
  pre-trained     started from Ultralytics' yolo11n-seg.pt (pre-trained on COCO), fine-tuned on our own pictures
  used for        every camera frame of a round: where each object and bin is, its shape; its colour is
                  then read from the picture inside its outline


THE DATASET          ../data/yolo_dataset/
-----------
  origin          our own: pictures taken by the team with the competition camera (ZED 2i) fixed above our
                  practice table, of the 3D-printed objects and the bins
  size            300 pictures, 1280 x 720, JPG; 2611 labelled objects: 615 cubes, 560 cylinders,
                  564 dodecahedrons, 614 hexagonal prisms, 258 bins
  collected       with tools/dataset_generation.py: a live view of the camera; a key saves one picture, or one is
                  saved every interval while the objects are moved around the table
  labelling       semi-automatic, tools/dataset_segmentation.py: a click on an object and SAM (Segment Anything)
                  draws its mask; a person checks every mask, corrects it and confirms it.
                  tools/view_labels.py shows the saved labels to check them again
  format          images/<name>.jpg, labels/<name>.txt (YOLO segmentation: <class> x1 y1 x2 y2 ..., the outline
                  as fractions of the picture), classes.txt, roi.json (the part of the picture used: the table)
  preprocessing   tools/roi.py crops every picture and its labels to the table (roi.json, 1088 x 640);
                  tools/prepare_dataset.py splits them at random into 80 % training / 20 % validation
  augmentation    Ultralytics' default training-time augmentation only; no augmented pictures are stored


THE TRAINING         tools/train_seg.py
------------
  what it does    YOLO("yolo11n-seg.pt").train(...), 100 epochs, the picture size taken from the crop so the
                  pictures are not scaled down; everything else Ultralytics' defaults
  evaluation      on the validation split by Ultralytics (precision, recall, mAP per epoch), and on the real table
                  with tools/live_seg.py: the model running on the live camera


HOW WE WORKED OUT THE FLOW: TELEOPERATION
-----------------------------------------
  Our rule: if we can do the task ourselves by teleoperation (each follower arm driven from its leader arm), the
  arms can do it, so the same steps in the same order become the program's flow. We did every game by hand
  first, and programmed the flow that worked.
  Teleoperation was used to find the flow, not to record motions: nothing is replayed and no policy is trained
  on it. ../README.txt describes a round as it is programmed.
