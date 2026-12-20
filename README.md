# Human Action Recognition for Physically Synchronized Automatic Foley

A PyTorch classifier chooses an action from a sequence of MediaPipe poses. Separate contact rules schedule discrete impacts and continuous cloth sounds at the source frame timestamps. This project includes the five-action course experiment, an exploratory tracking replay and a separate live instrument.

## Try Live Foley

[Download the project](https://github.com/halin0804/AI-ML-Final-Project/archive/refs/heads/main.zip) and extract it first. Use Python 3.11. The launcher asks before downloading missing dependencies into a local `.venv`. Keep the folder together so it can load the supplied models and poses.

- **macOS** — Open [Run_Foley.command](Run_Foley.command) in the extracted folder. You can also run `zsh Run_Foley.command` from Terminal.
- **Windows** — Open [Run_Foley.bat](Run_Foley.bat) with the Python launcher installed, or run `py -3.11 run_foley.py`.
- **Linux** — Run `python3.11 run_foley.py` from the project root. Interactive playback needs a desktop, speakers and PortAudio.

| Menu | What happens | Command with the environment active |
|---|---|---|
| **1** | Watch the T03 clap skeleton and hear synthesized sound. No camera needed. | `python run_foley.py replay` |
| **2** | Track a person with MediaPipe and synthesize Foley through the speakers. | `python run_foley.py camera` |
| **3** | Run the controller without a camera, display or speakers. Check the WAV and CSV in `private/`. | `python run_foley.py export` |

Start with **1**. For **2**, allow camera access, step back until both shoes and the floor are visible, and clap once with hands initially apart. The camera runs locally. The program does not record audio or save camera frames. Click the preview window before using the keyboard. Press **Q** to exit, **M** to mute and **F** to toggle forecasting. Press **0** for automatic sound selection or **1–5** for clap, walk, run, landing and cloth.

The included T03 example uses 229 saved frames. In my offline check, the live controller generated 13 clap triggers and an 8.05-second WAV including the decay tail. This is a later prototype on one known clip. The original classifier-gated evaluation below still counts seven matched claps. Physical camera-to-speaker latency remains unmeasured.

For a different camera, run `python run_foley.py camera --camera-index 1`. If the audio device is unavailable, use **3** or select an output with `--device INDEX`. Camera mode needs MediaPipe. Options **1** and **3** can run from the saved poses without it. FFmpeg is only required for video decoding and rendering. See [installation](#installation) for the full research environment and [Live Foley](#live-foley) for lower-level controls.

## Results

The course comparison counts each video once. Macro F1 averages all five action classes. No valid window means **Unclassified**, which counts as an error.

| Data and setting | Classifier | Correct | Accuracy | Macro F1 | Unclassified |
|---|---|---:|---:|---:|---:|
| Public validation | Course MLP | 13/15 | 86.7% | 0.850 | 0 |
| Public validation | Weighted MLP with hip speed | 14/15 | 93.3% | 0.931 | 0 |
| Independent personal test | Course MLP | 1/5 | 20.0% | 0.200 | 3 |
| Independent personal test | Weighted MLP with hip speed | 1/5 | 20.0% | 0.200 | 3 |
| Same five, exploratory pose recovery | Both, scored separately | 2/5 | 40.0% | 0.300 | 1 |

Both frozen classifiers recognized clapping. The only valid walking windows came from the last part of the recording, and both models predicted jumping. Pose loss prevented a full 30-sample input in three recordings. The lower detection threshold recovered a running decision but also tracked a chair. Keep the recovery result separate from the original test.

The weighted MLP scheduled seven of thirteen visual claps, missed all five landings, and scheduled no extra impacts on the reviewed clips. At ±66.7 ms, impact F1 was 0.560, with a mean absolute error of 28.6 ms across the seven matches. It also emitted two cloth intervals during clapping and none during arm swinging. T01 and T02 have no reliable foot references and are excluded from timing metrics. The marks are provisional AI frame estimates made before inference. They are distinct from the five action labels confirmed by the performer.

## Installation

Run from the folder containing this README. The recorded environment was macOS on Apple silicon, Python 3.11.13 and CPU training. FFmpeg and ffprobe must be on PATH for video. The FFmpeg build needs libx264 and AAC. On macOS, install FFmpeg with `brew install ffmpeg` if needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.audit --check keypoints --require final
```

The optional camera and sound interface uses OpenCV and PortAudio through sounddevice. Headless replay works without camera, sound hardware, a display or MediaPipe initialization. For the macOS NSOpenGLPixelFormat error, run the camera or video command from Terminal in a logged-in desktop session. Use Python 3.11 with MediaPipe 0.10.21 for the course Pose API.

On the tested arm64 Mac, `pip check` reported a MediaPipe platform mismatch. The package metadata lists x86_64 while its installed binary contains both arm64 and x86_64. MediaPipe ran on all five personal movies. For an environment without a suitable MediaPipe build, install `python -m pip install -r requirements-replay.txt` in a fresh virtual environment instead. This supports training, evaluation, skeleton video and WAV export from saved keypoints. A live camera or local movie still needs MediaPipe. Interactive playback needs sounddevice.

## Rebuild from keypoints

```bash
python -m scripts.replay --out private/replay --render
```

This reconstructs development inputs, loads all seven supplied checkpoints, scores validation, verifies the two frozen signatures, then reconstructs the personal test and the separate recovery replay. Open `private/replay/renders/Foley_Demo.mp4` to see the paired **skeleton** display. This command replays the original T01–T05. For the final E-class sequence, use the follow-up command below. The second pass repeats the same five inputs. Repetition adds no observations. No original footage or microphone audio is required.

To refit all seven classifiers and repeat the 2 × 2 seed comparison, use a new folder.

```bash
python -m scripts.replay --out private/training --train --stability
```

The replay writes into a fresh directory and refuses an existing destination. Different PyTorch versions, accelerators and numerical backends can change training outcomes. In the original CPU environment, both replay and retraining reproduced the saved per-clip CSVs. The main source files are:

| Order | Module | What it does |
|---|---|---|
| p1 | `scripts.p1_create_raw_keypoints` | Optional local video extraction with original PTS. Use Heavy with `--complexity 2` and `--allow-model-download` if needed. |
| p1_2 | `scripts.p1_2_post_processing` | Preserve source timing, repair short gaps, build 30 Hz features. |
| p2 | `scripts.p2_create_dataset` | Separate recordings before making training windows of length 30 and stride 15. |
| p3 | `scripts.p3_train_mlp` | Fit the MLP or LSTM, save the first checkpoint with the highest validation window accuracy. |
| p4 | `scripts.p4_predict` | Stride-one inference, clip voting, overlap averaging, split checks and confusion matrices. |
| p5 | `scripts.p5_foley` | Trigger procedural audio from predicted scores and motion. Score events only after generation. |
| p6 | `scripts.submit_demo` and `scripts.p6_render` | Render the paired comparison and check the decoded waveform against the original synthesized samples. |

For individual training commands, work in a fresh shell with the repository as the current directory. The following example writes a new model ID. The replay command above offers an isolated alternative for all seven runs.

```bash
python -m scripts.p1_2_post_processing
python -m scripts.p2_create_dataset --features xyz
python -m scripts.p2_create_dataset --features travel
python -m scripts.p3_train_mlp --run course_repeat --features xyz
python -m scripts.p3_train_mlp --run weighted_repeat --features travel --balanced
python -m scripts.p4_predict --run course_repeat weighted_repeat --split val
```

## Data and experiment evidence

- [Manifest and credits](planning/manifest.csv) identifies the source, split, performer, recording group and label. Each class contributes 6 train, 3 validation and 1 test clip. The 45 public clips use disjoint development performers per split. T01–T05 are independent recordings from one new person in one indoor session. One personal clip changes accuracy by 20 percentage points.
- [Weizmann Actions](https://www.wisdom.weizmann.ac.il/~vision/SpaceTimeActions.html) supplied walking, running, jumps in place and the two-hand wave proxy for arm swinging via an [archived copy](https://huggingface.co/datasets/dronefreak/Weizmann-Actions). [KTH](https://www.csc.kth.se/cvap/actions/) supplied the first annotated outdoor segment of each selected hand-clapping recording. This creates a source bias for clapping.
- [Experiment decisions](planning/experiments.csv), [seed runs](runs/stability.csv) and [paired comparisons](runs/comparisons) document the validation study. Class order is Walking, Running, Jumping, Clapping, Arm_Swinging.
- [Frozen models](runs/freeze.json), [sound rules](runs/foley_freeze.json) and [test identities](runs/test_inputs.json) preserve the evaluated protocol. Inspect [test clips](runs/travel_weighted/test/clips.csv), [errors](runs/travel_weighted/test/diagnosis.md), [pose coverage](runs/quality/coverage.csv), [clap candidates](runs/quality/clap_gate.csv), [timing pairs](runs/quality/pairs.csv) and [impact metrics](runs/travel_weighted/foley/test_metrics.json).
- [Event marks](planning/events.csv) use zero-based source frames. The visual arm interval starts at the clip boundary and ends at 6.4 s. Its overlap is a motion proxy. Raw video timestamps, normalized image points, visibility and hip-relative 3D coordinates are in `data/raw_keypoints`. Test tracks with an initial detection threshold of 0.15 are isolated in [studies/recovery](studies/recovery). Both conditions retain tracking confidence 0.50 and the original weights.
- [Offline timing study](studies/sync/tables/summary.csv) uses reviewed intervals and provisional visual contact marks. [Forecast study](studies/forecast/results/validation.csv) uses a different target and tolerance. Run the following optional development-only experiments with fresh paths.

```bash
python -m scripts.sync_study --out private/sync
python -m scripts.train_forecast --out private/forecast
```

## Rebuild the cropped E-class sequence

```bash
python -m scripts.replay_retakes --out private/retakes
```

Open `private/retakes/Foley_Demo.mp4`. This runs the two frozen classifiers and renders the weighted MLP with a skeleton. The submitted MP4 uses local camera frames and the same synthesized samples. No microphone audio is mixed in. Set `PAPERLOGY_DIR` to the folder containing Paperlogy-5Medium and Paperlogy-7Bold if installed. The renderer can fall back to DejaVu Sans.

I filmed T06 (walking) and T07 (running) after evaluating T01–T05. They replace the two original gait clips only in the demonstration. I also reprocessed T04 (jumping) with the chair outside the crop. T03 and T05 retain their original tracks with tighter framing on screen. A uses the original detector settings. B lowers initial detection confidence to 0.15. The [follow-up files](studies/retakes) contain their own manifest, pose tracks, coverage tables and predictions. All seven personal recordings stayed outside model training. Do not pool repeated views or these retakes with the original test.

| Recording | Crop in source pixels (width × height, top-left) | Detected frames A / B | Weighted MLP A / B |
|---|---|---|---|
| T04 | 736 × 928, (144, 0) | 131 / 202 of 226 | Clapping / Clapping |
| T06 | 1280 × 900, (0, 0) | 25 / 175 of 228 | Unclassified / Clapping |
| T07 | 1280 × 900, (0, 0) | 61 / 149 of 221 | Unclassified / Unclassified |

The original T04 had 43 detected frames in A. Cropping increased coverage but did not recover a landing. More detections can still include incorrect joints. In B, only 36 consecutive valid samples were available for T06 and 15 for T07. A classification needs 30.

For the two gait retakes in B only, **Flow Foley** is an offline audio fallback. I selected the gait scenes for this demonstration. The algorithm measures the 96th percentile of downward optical flow in the lower image and finds a slowdown after a peak. It excludes the final second as the performer approaches the camera. Median spacing selects a sound. The stored motion traces let the public replay synthesize 11 steps per retake without footage. The displayed classifier decisions are unchanged. These 22 cues have no independent foot-contact labels and contribute nothing to timing scores. The [AAC check](studies/demo_alignment.json) verifies sample transfer only. It cannot establish physical contact accuracy.

## Live Foley

```bash
python -m scripts.live_foley --camera 0
python -m scripts.live_foley --pose data/raw_keypoints/T03.npz
python -m scripts.live_foley --video /path/to/a/local.mov
python -m scripts.live_foley --pose data/raw_keypoints/T03.npz --export private/clap.wav
```

Each command is independent. The first opens a camera and a mono 48 kHz output. The second replays saved landmarks with a skeleton. The third processes an original movie through MediaPipe Full. The last produces a device-free WAV and CSV simulation. It includes 450 ms for decay. The CSV lists discrete events only.

Start with hands apart, both shoes visible and the whole body in view. Keys **0** auto, **1** clap, **2** walk, **3** run, **4** land, **5** cloth, **F** toggle forecasts, **M** mute, **Q** quit. Manual modes constrain the instrument and have no role in reported action accuracy. Choose a device using `--device INDEX`. Use `--contacts-only` to start with forecasts disabled.

The online classifier uses a trailing 30 Hz context. A separate acceleration MLP sees 200 ms of past observations and proposes contacts 100 ms ahead. Hand closures can also trigger directly. A running floor estimate and arm speed drive other sounds. The mixer uses the output buffer clock. `--advance-ms` can reduce forecast lead by a measured delay between 0 and 100 ms. Observed contacts cannot be moved into the past. The code does not record the microphone.

This is a post-test prototype. All 13 triggers on the T03 Full replay came from observed closures. Its one-clip scheduled MAE was 33.3 ms. The system can mistake near misses for claps. Actual camera-to-speaker delay and generalization to new performers remain unmeasured.


## Supplementary stress test

I also generated 15 silent clips with Google Flow and Gemini, three per action. They served only for a post-test check of the live prototype. A change to the hand-closure rule reduced unintended clap triggers across three running videos from 13 to zero. The system still selected a walking sound 45 times during those runs. See the [event logs and limitations](studies/live/README.md). These clips contribute no examples to the official split.
