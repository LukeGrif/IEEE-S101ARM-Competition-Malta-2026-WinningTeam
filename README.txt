IEEE GLOBAL ROBOT CHAMPIONSHIP 2026 - ROBOT ARM AI CHALLENGE
Team repository: source code, models, data and technical documentation
=================================================================================================

TEAM
----
  Team name       INDIARM
  Institution     Ul-IEEE-Student-Branch
  Members         Ben Bartlett, David Santos, Luke Griffin
  Category        Robot Arm AI Challenge

OUR SETUP
---------
  docs/setup.jpg           a photo of our practice table: the two SO-101 arms (pink and blue), the camera on its
                           frame above the table, the black tape round the working area, the cloths, the bins and
                           objects, the cup and the bowl, and the Kinect that watches the other team's
                           tower in the Final (kinect/)
                           (README.md shows it on the repository's front page)

WHAT IS HERE
------------
  README.txt               this file: general notes, links
  TECHNICAL_REPORT.txt     design decisions, development, challenges, limitations, our own contributions
  calibration/             the ONE calibration every game reads, and the ONE script that makes it, every step
                           in order (motors, wrist roll, camera, arms, grippers):  cd calibration; python calibrate.py

  Game_01_Round_01_02_03/  Game 1 (Pick and Place), Rounds 1-3 - colour, shape and dynamic sorting: one program,
                           three round scripts

  Game_02_Round_01/        Game 2 (Two-Arm Coordination), Round 1 - Pouring: everything for it

  Game_02_Round_02/        Game 2 (Two-Arm Coordination), Round 2 - Folding: the same layout

  Game_03/                 The Final, Tower Construction Duel: one arm stacks the tower (run.py), with Game 1's
                           camera, grasp planner and arm code; the other arm can sweep the table clear first

  kinect/                  the Kinect looking at the other team's table in the Final: their arms, their tower's
                           height and place (a viewer of its own; no game needs it). Its README.txt: how to run it

  01_setup_usb.py, setup/  finding the arms' USB ports and giving them fixed names
  03_teleop.py, teleop/,   teleoperation: each follower arm driven from its leader arm (how we worked out the
  config/teleop.yaml       games' flows; see each game's training-notes)

IN EVERY GAME FOLDER
--------------------
  README.txt          how to run it, what is in the folder, how it works (perception -> decision -> manipulation)
  data/               the pictures and labels the model was trained on
  models/             the trained weights, the objects' and the arm's 3D models
  training-notes/     README.txt: the model, the dataset, the training, and how teleoperation gave us the flow
  videos/             a video of a run
  src/, config/       the source code and its settings
  (Game 1's three rounds are ONE program with a different sorting rule each, so they share one folder.)

WHERE THE REQUIRED DOCUMENTATION IS            (rule 5.4.1.10)
-----------------------------------
  a  system architecture                 this file (The computer); each game's README.txt
  b  the AI models                       each game's training-notes/README.txt
  c  the datasets                        each game's training-notes/README.txt; data/
  d  the training process                each game's training-notes/README.txt and training-notes/tools/
  e  source code, config, weights        each game's src/, config/, models/; how to run: its README.txt
  f  perception, decision, manipulation  each game's README.txt (How it works)
  g  third-party declaration             this file, below
  h  technical report                    TECHNICAL_REPORT.txt

THE COMPUTER
------------
  One computer, physically connected to the arms and the camera by USB, does all perception, planning and control.
  No network, cloud service or remote computer is used during a run.
  Dell Precision 7680 laptop; GPU NVIDIA RTX 1000 Ada Generation (6 GB); Ubuntu Linux.
  CPU and Ubuntu version:  ............................................


THIRD-PARTY MODELS, DATASETS AND SOFTWARE         (rule 5.4.1.10 g)
-----------------------------------------
  Models
    YOLO11n-seg (Ultralytics), pre-trained on COCO     the starting weights of our two models (the objects and
                                                       bins of Game 1 and the Final; the cup and the bowl of
                                                       the pour), each fine-tuned on our own pictures
    SAM, Segment Anything (Meta AI), via Ultralytics   as published, not trained by us. sam_b: to draw the masks
                                                       while labelling our datasets. MobileSAM: in the folding
                                                       round, each cloth's outline while the robot runs (by
                                                       default as a check beside the colour's outline)
  Datasets
    None from outside: all our training pictures (300 of the objects and bins, 440 of the cup and the bowl) were
    taken and labelled by the team (the pre-trained models above were trained by their authors on COCO and SA-1B).
  Hardware designs and their models
    SO-101 arm (TheRobotStudio / Hugging Face LeRobot): the arms, and the URDF and meshes in models/robot/so101/
    ZED 2i camera (Stereolabs)
    Xbox 360 Kinect, Kinect v1 (Microsoft): a second camera, looking at the other team's tower (kinect/)
  Software libraries
    LeRobot (Hugging Face)        the servo bus, the arms' motor calibration, the leader arms for teleoperation
    ZED SDK / pyzed (Stereolabs)  the camera's picture and depth point cloud
    libfreenect (OpenKinect)      the Kinect's picture and depth (kinect/)
    pygame                        the Kinect viewer's window (kinect/)
    Ultralytics                   training and running the YOLO model
    PyBullet                      the arm's model: forward kinematics and collision checks for our planners
    OpenCV, NumPy, Matplotlib, PyYAML
  Methods from the literature, implemented by us in src/planning/
    M-FRPSO (modified fully resampled particle swarm optimisation) for the inverse kinematics
    RRT-Connect (Kuffner and LaValle) for the collision-free paths
  Other contributions
    ............................................


OUR OWN WORK
------------
  The dataset; the fine-tuned model; the perception geometry (the objects' positions from the masks and the depth);
  the camera calibration from the tape; the inverse kinematics and path planning code; the arms' motion (smooth
  paths, sag compensation, grasping by motor current); the round's state machine with its checks, recoveries and
  safe stops;
