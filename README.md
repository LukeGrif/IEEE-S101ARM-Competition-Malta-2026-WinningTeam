# INDIARM — IEEE Global Robot Championship 2026, Malta

### 🏆 Champions — Robot Arm AI Challenge (SO-100 / SO-101)

**University of Limerick, Ireland 🇮🇪**

![INDIARM receiving the winners' medals and trophy on stage at the IEEE Global Robot Championships, Malta 2026](INDIARM/photos/INDIARM_winners_stage_Malta_2026.jpg)

## Team

| Name | Role |
|---|---|
| Luke Griffin | AI / software lead: data collection, model training, inference pipeline |
| Ben Bartlett | Hardware / integration lead: arm assembly, calibration, cameras, gripper |
| David Santos | Data and evaluation lead: dataset recording, testing, scoring and results analysis |

## Results

- 🥇 **1st place**, Robot Arm AI Challenge
- 🏗️ Winner, Final: Tower Construction Duel

## The system at a glance

<!-- EXAMPLE CONTENT: replace with INDIARM's real details -->

| | |
|---|---|
| **Arms** | 2 × SO-101 follower arms (6 DoF), leader arms used only for data collection |
| **Sensors** | Overhead camera + wrist camera on each arm |
| **Compute** | One local laptop with an RTX GPU — no cloud, no network |
| **Model** | ACT (Action Chunking with Transformers) via Hugging Face LeRobot; bimanual variant for two-arm games |
| **Data** | ~460 teleoperated demonstrations recorded on a replica competition table |
| **Autonomy** | Fully autonomous during scored runs — no human input |

## Games

| Game | Round | Folder |
|---|---|---|
| Game 1: Pick-and-place | Round 1 — Colour Sort | [`Game_01_Round_01_Colour_Sort`](INDIARM/Game_01_Round_01_Colour_Sort/) |
| | Round 2 — Shape Sort | [`Game_01_Round_02_Shape_Sort`](INDIARM/Game_01_Round_02_Shape_Sort/) |
| | Round 3 — Dynamic Sort | [`Game_01_Round_03_Dynamic_Sort`](INDIARM/Game_01_Round_03_Dynamic_Sort/) |
| Game 2: Two-Arm Coordination | Round 1 — Pouring | [`Game_02_Round_01_Pouring`](INDIARM/Game_02_Round_01_Pouring/) |
| | Round 2 — Folding | [`Game_02_Round_02_Folding`](INDIARM/Game_02_Round_02_Folding/) |
| Optional Game | Wrap-and-Pack | [`Optional_Game_Wrap_and_Pack`](INDIARM/Optional_Game_Wrap_and_Pack/) |
| Final | Tower Construction Duel | [`Final_Tower_Construction_Duel`](INDIARM/Final_Tower_Construction_Duel/) |

Each folder has `data/`, `videos/`, `models/` and `training-notes/`.

## Full technical documentation

See [`INDIARM/README.txt`](INDIARM/README.txt). It covers architecture, models,
datasets, training, how to run, autonomy, third-party declarations and the
technical report (Rules & Regulations v0.8, section 5.4.1.10 a–h).

![INDIARM with the University of Limerick team and trophies, Malta 2026](INDIARM/photos/INDIARM_team_photo_Malta_2026.jpg)
