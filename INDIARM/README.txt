================================================================
 TEAM INDIARM
 IEEE Global Robot Championship 2026 - Malta
 Robot Arm AI Challenge (SO-100 / SO-101 family)
 RESULT: CHAMPIONS - 1st Place, Robot Arm AI Challenge
================================================================

NOTE: Items marked [EXAMPLE] are draft text describing a typical
SO-101 / LeRobot setup. Replace them with INDIARM's real figures
before this file is shared with judges or anyone else.


1. TEAM
-------
Institution:  University of Limerick, Ireland
              (IEEE University of Limerick Student Branch)

Members:
  - Luke Griffin     - AI / software lead: data collection, model
                       training, inference pipeline
  - David Santos     - Hardware and data lead: arm assembly,
                       calibration, cameras, dataset recording,
                       testing and results analysis

Mentor:
  - Ben Bartlett     - Team mentor (rule 1.4.3)

Category:     Robot Arm AI Challenge (2 members + 1 mentor)


2. RESULTS
----------
  - Champions (1st place), Robot Arm AI Challenge, Malta 2026
  - Winner, Final: Tower Construction Duel
  - Photos: photos/INDIARM_winners_stage_Malta_2026.jpg
            photos/INDIARM_team_photo_Malta_2026.jpg


3. REPOSITORY LAYOUT (Rules & Regulations v0.8, 5.4.1.11)
--------------------------------------------------------
INDIARM/
    Game_01_Round_01_Colour_Sort/      Game 1: Pick-and-place, Round 1
    Game_01_Round_02_Shape_Sort/       Game 1: Pick-and-place, Round 2
    Game_01_Round_03_Dynamic_Sort/     Game 1: Pick-and-place, Round 3
    Game_02_Round_01_Pouring/          Game 2: Two-Arm Coordination, Round 1
    Game_02_Round_02_Folding/          Game 2: Two-Arm Coordination, Round 2
    Optional_Game_Wrap_and_Pack/       Optional Game: Wrap-and-Pack
    Final_Tower_Construction_Duel/     Final: Tower Construction Duel
    photos/                            Award and team photos
    README.txt                         This file

Each game/round folder contains:
    data/            recorded datasets (LeRobotDataset format)
    videos/          demo runs and recorded episodes
    models/          trained weights (model.safetensors) + config.json
    training-notes/  hyperparameters, training logs, evaluation results


4. TECHNICAL DOCUMENTATION (5.4.1.10 a-h)
----------------------------------------

a. SYSTEM ARCHITECTURE [EXAMPLE]

   Hardware
     - 2 x SO-101 follower arms (Feetech STS3215 servos, 12 V),
       fixed-base, clamped to the competition table
     - 2 x SO-101 leader arms, used ONLY for teleoperated data
       collection - never connected during scored runs
     - Standard SO-101 parallel-jaw gripper with TPU-printed
       high-friction finger pads
     - 1 x overhead USB camera (1080p, 30 fps), 640x480 for policy input
     - 1 x wrist camera per follower arm (640x480, 30 fps)
     - Powered USB 3.0 hub for arms and cameras (5.4.2.3)

   Compute (all local - 5.4.2.1 / 5.4.2.2)
     - Single laptop: NVIDIA RTX 4070 Laptop GPU (8 GB),
       32 GB RAM, Ubuntu 22.04
     - No cloud, remote server or network access during runs

   Software
     - Python 3.10, PyTorch 2.x, CUDA 12
     - Hugging Face LeRobot (recording, training, inference)
     - OpenCV for camera capture and the colour/shape detection helper
     - Custom INDIARM run script: loads the policy for the current
       game, starts cameras, runs the 30 Hz control loop, logs episodes

   Control
     - Policy outputs target joint positions for 6 DoF per arm
       (5 joints + gripper); the servos' built-in position PID tracks them
     - Software joint limits and a torque-disable safety stop (5.7)


b. AI MODELS [EXAMPLE]

   - ACT (Action Chunking with Transformers), from LeRobot
       ResNet-18 image backbone (ImageNet pre-trained), transformer
       encoder-decoder, CVAE, chunk size 100, temporal ensembling off
       Used for: Game 1 Rounds 1-3, Game 2 Pouring, Final
   - Bimanual ACT variant (both arms' joints in one action vector,
       12-D), 3 camera inputs
       Used for: Game 2 Folding, Wrap-and-Pack
   - Pre-trained components: ResNet-18 ImageNet weights only.
     All policy weights trained by INDIARM from scratch on our own data.


c. DATASETS [EXAMPLE]

   Origin:       Recorded by INDIARM by teleoperation with the
                 SO-101 leader arms, on a replica of the competition
                 table layout
   Format:       LeRobotDataset v2 (Parquet for states/actions,
                 MP4 per camera), 30 fps
   Size:
     Game 1 R1 Colour Sort     60 episodes   ~25 min
     Game 1 R2 Shape Sort      60 episodes   ~25 min
     Game 1 R3 Dynamic Sort    80 episodes   ~35 min
     Game 2 R1 Pouring         50 episodes   ~30 min
     Game 2 R2 Folding         70 episodes   ~45 min
     Wrap-and-Pack             40 episodes   ~35 min
     Final Tower Duel         100 episodes   ~60 min
   Collection:   object positions, colours and orientations randomised
                 between episodes; varied lighting (lab, daylight, lamp)
   Preprocessing: images resized to 640x480; failed or ambiguous
                 episodes discarded; joint states normalised (mean/std)
   Augmentation: colour jitter, random crop / shift, brightness changes


d. TRAINING PROCESS [EXAMPLE]

   Typical ACT configuration (exact per-round configs are in
   each training-notes/ folder):
     optimiser        AdamW, lr 1e-5, backbone lr 1e-5,
                      weight decay 1e-4
     batch size       8
     steps            80,000 - 100,000
     chunk size       100
     KL weight        10
     hardware         local RTX 4070 Laptop GPU, ~6-8 h per model

   Evaluation: 20 real-robot trials per round on the replica table,
   scored with the official scoring rules.
     Colour Sort      18/20 successful runs
     Shape Sort       17/20
     Dynamic Sort     15/20
     Pouring          16/20
     Folding          13/20
   Training logs: training-notes/ in each round folder.


e. HOW TO RUN [EXAMPLE]

   1. Install:   pip install -e ".[feetech]"   (LeRobot)
   2. Connect:   both follower arms and cameras through the USB hub;
                 check ports with   lerobot-find-port
   3. Calibrate: run the SO-101 calibration once per arm (5.5)
   4. Run:       python run_policy.py --game <GAME_FOLDER>
                 e.g.  --game Game_01_Round_01_Colour_Sort
                 This loads  <GAME_FOLDER>/models/  and starts the
                 autonomous control loop. Press SPACE for emergency stop.


f. AUTONOMOUS PERCEPTION, DECISION-MAKING AND MANIPULATION [EXAMPLE]

   - Perception:  the policy takes the camera images and current joint
                  positions directly as input - no hand-written object
                  detector in the control loop
   - Decision:    the transformer predicts the next 100 actions
                  (~3.3 s) at each chunk; the policy re-plans when the
                  chunk ends, so it reacts to moved or dropped objects
   - Manipulation: predicted joint targets go straight to the servos
   - No teleoperation or human input during scored runs (5.4.3, 5.4.4)


g. THIRD-PARTY DECLARATION [EXAMPLE]

   - Hugging Face LeRobot (Apache 2.0) - framework, ACT implementation
   - PyTorch (BSD), torchvision ResNet-18 ImageNet weights
   - OpenCV (Apache 2.0)
   - SO-101 arm design: TheRobotStudio / Hugging Face (open source)
   - No third-party datasets: all data recorded by INDIARM


h. TECHNICAL REPORT [EXAMPLE]

   Design decisions
     - Chose ACT for its data efficiency: good results from 50-100
       demonstrations, and it runs in real time on a laptop GPU
     - One model per round instead of one multi-task model: easier to
       debug and faster to retrain during the event
     - Wrist cameras added after early tests showed the overhead
       camera alone could not judge grasp depth

   Challenges
     - Lighting differences between our lab and the venue - fixed with
       stronger colour augmentation and extra venue-like data
     - Servo overheating during long recording sessions
     - Two-arm timing in Folding: arms collided until both arms were
       controlled by a single bimanual policy

   Limitations
     - Lower success on Dynamic Sort when objects move fast
     - Policies are layout-specific; a large change in table layout
       needs new data

   Original contributions
     - Our own competition-replica datasets for every round
     - Bimanual training setup for the two-arm games
     - Custom gripper finger pads and the INDIARM run script


5. EXTERNAL RESOURCES
---------------------
All datasets, model weights and videos are stored in this
repository (large files tracked with Git LFS where needed).
No external links required.

Access: this repository is private. The authorised judges and
organising committee are invited as collaborators.
