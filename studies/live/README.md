# Live controller observations

The scheduled output clock is the reference here. This replay uses no microphone or speaker. Neither the time it takes the camera to deliver a frame nor the time it takes an audio device to emit sound enters the error calculation.

## Personal recording

On T03, both replays produced 13 observed claps and no forecast claps. Against the 13 provisional marks in the event file, the mean absolute time differences were 30.8 ms for Heavy landmarks and 33.3 ms for Full video processing (one-to-one, ±66.7 ms). This is a post-test inspection on one familiar clip. These results leave the frozen comparison unchanged.

The Heavy log can be reproduced from the repository root.

```bash
python -m scripts.live_foley --pose data/raw_keypoints/T03.npz --export private/heavy_clap.wav
```

The Full replay used the private source movie. The median computation time on the local Mac was 13.7 ms per frame, excluding the first frame and I/O. The CSV format covers discrete triggers. Continuous cloth synthesis has no rows.

## Generated video check

I made 15 silent videos with Google Flow (11 clips) and Gemini (4 clips), three per intended action. The 128 seconds at 1280 × 720 and 24 fps never entered training, model selection or independent scoring. The generated scenes have no verified contact annotations. Scene names describe their intended appearance.

[Counts by clip](synthetic_comparison.csv) come from the event logs in [before](before) and [after](after). The file names match the original synthetic clip stems. In the three running clips, crossing arms produced 3, 7 and 3 clap triggers. Checking the frontal view and ongoing action removed all 13 on the same clips. The controller still chose 45 walking sounds, no running sounds and one landing. This is a failure analysis on reused clips. It cannot establish generalization. The repository excludes all videos and waveforms.
