# INDIARM — IEEE Global Robot Championship 2026, Malta

### 🏆 Champions — Robot Arm AI Challenge (SO-100 / SO-101)

**University of Limerick, Ireland 🇮🇪**

![INDIARM receiving the winners' medals and trophy on stage at the IEEE Global Robot Championships, Malta 2026](docs/photos/INDIARM_winners_stage_Malta_2026.jpg)

This repository holds the full source code, trained models, datasets, calibration and run videos that won the
Robot Arm AI Challenge. Every game runs fully autonomously on one local laptop: a camera above the table finds the
objects, and our own planners decide and move two SO-101 arms. No human input and no network are used during a run.

## Team

| Name | Role |
|---|---|
| Luke Griffin | AI / software lead: data collection, model training, inference pipeline |
| David Santos | Hardware and data lead: arm assembly, calibration, cameras, dataset recording, testing |

**Mentor:** Ben Bartlett

## Results

- 🥇 **1st place**, Robot Arm AI Challenge
- 🏗️ Winner, Final: Tower Construction Duel

## The system at a glance

![Our practice table: the two SO-101 arms, the camera above the table, the cloths, the bins and objects, the cup and the bowl, and the Kinect](docs/setup.jpg)

| | |
|---|---|
| **Arms** | 2 × SO-101 follower arms (pink and blue); the leader arms are used only for teleoperation while developing |
| **Sensors** | Stereolabs ZED 2i above the table (colour + depth); an Xbox 360 Kinect watching the other team's tower in the Final |
| **Compute** | One Dell Precision 7680 laptop (NVIDIA RTX 1000 Ada, 6 GB), Ubuntu. No cloud, no network |
| **Perception** | YOLO11n-seg fine-tuned on our own labelled photos (objects/bins/cubes; cup/bowl); colour segmentation + MobileSAM for the cloths |
| **Planning** | Our own inverse kinematics (M-FRPSO) and collision-free paths (RRT-Connect) on a PyBullet model of the arm |
| **Control** | Smooth joint paths, sag compensation and grasp detection from the gripper motor's current, via LeRobot's servo bus |
| **Calibration** | One script for every game: motors, wrist roll, camera from the black tape, arms from 50 poses, grippers |
| **Data** | 300 labelled photos of the objects and bins, 440 of the cup and bowl, all taken and labelled by the team |

## Games

| Game | Round | Folder | Video |
|---|---|---|---|
| Game 1: Pick and Place | Rounds 1–3: Colour, Shape and Dynamic Sort | [`Game_01_Round_01_02_03`](Game_01_Round_01_02_03/) | [PickPlace.mp4](Game_01_Round_01_02_03/videos/PickPlace.mp4) |
| Game 2: Two-Arm Coordination | Round 1: Pouring | [`Game_02_Round_01`](Game_02_Round_01/) | [RicePouring.mp4](Game_02_Round_01/videos/RicePouring.mp4) |
| | Round 2: Folding | [`Game_02_Round_02`](Game_02_Round_02/) | [ClothFolding.mp4](Game_02_Round_02/videos/ClothFolding.mp4) |
| Final | Tower Construction Duel | [`Game_03`](Game_03/) | [TowerStacking.mp4](Game_03/videos/TowerStacking.mp4) |
| Final (observer) | Kinect view of the other team's tower | [`kinect`](kinect/) | |

Each game folder has its own `README.txt` (how to run it and how it works: perception → decision → manipulation),
plus `src/`, `config/`, `models/`, `data/`, `training-notes/` and `videos/`.

### How each game works

- **Game 1, Pick and Place**: one program and three round scripts (`run_colour.py`, `run_shape.py`,
  `run_dynamic.py`). The camera finds every object and bin. Each arm gets the objects only it can reach, and objects
  neither arm reaches alone are handed off between them. Both arms work at once, highest-scoring objects first. In
  the dynamic round an arm looks again before every grasp and every drop.
- **Game 2, Pouring**: YOLO finds the cup and the bowl, and their rims give each centre on the table. The program
  decides which arm takes the cup and which the bowl, plans both grasps before the start, and then pours from a
  pose recorded once by teleoperation.
- **Game 2, Folding**: each cloth's corners come from its colour against the learned table colour, checked by
  MobileSAM. Each arm folds the cloths on its side in half and then to a quarter, with a separate planning process
  for each arm.
- **Final, Tower Construction Duel**: built on Game 1's camera, model and grasp planner. One arm stacks a column of
  cubes at a chosen spot. It reads the tower's height from the camera image, and the other arm can sweep the table
  clear first.

## Repository layout

```
calibration/              the one calibration every game reads, and calibrate.py that makes it
Game_01_Round_01_02_03/   Game 1: Pick and Place, Rounds 1–3
Game_02_Round_01/         Game 2: Pouring
Game_02_Round_02/         Game 2: Folding
Game_03/                  Final: Tower Construction Duel
kinect/                   Kinect viewer of the other team's table (no game needs it)
01_setup_usb.py, setup/   finding the arms' USB ports and giving them fixed names
03_teleop.py, teleop/     teleoperation: each follower driven from its leader arm
docs/                     setup and award photos
README.txt                the competition submission notes (rule 5.4.1.10)
TECHNICAL_REPORT.txt      technical report outline
```

## Getting started

Ubuntu, Python 3.10–3.12, [LeRobot](https://github.com/huggingface/lerobot) and the ZED SDK. Each game has its own
`requirements.txt`.

```bash
python 01_setup_usb.py                 # fixed names for the arms' USB ports
cd calibration && python calibrate.py  # motors, camera, arms, grippers
cd ../Game_01_Round_01_02_03 && pip install -r requirements.txt && python run_colour.py
```

See each game's `README.txt` for its own steps.

## Third-party work

YOLO11n-seg (Ultralytics, pre-trained on COCO) fine-tuned by us; SAM / MobileSAM (Meta AI) as published; the SO-101
arm design, URDF and meshes (TheRobotStudio / Hugging Face LeRobot); LeRobot, ZED SDK, libfreenect, PyBullet,
OpenCV, NumPy, Matplotlib, PyYAML and pygame. The full declaration is in [`README.txt`](README.txt).

![INDIARM with the University of Limerick team and trophies, Malta 2026](docs/photos/INDIARM_team_photo_Malta_2026.jpg)
