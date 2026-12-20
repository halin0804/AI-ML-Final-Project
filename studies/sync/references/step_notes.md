# Preliminary visual references for foot contacts

An AI reviewer inspected all 448 decoded frames of the six silent local MP4s in sequence, then enlarged the shoe region around each candidate. No model outputs, pose coordinates, event detections or existing timing annotations were used. The reviewer looked for the first visible contact of any part of a swinging shoe with the pavement, checking the previous and following frames for motion and support. Either foot counts. Shoes already supporting the person at a clip boundary or an edit were skipped. Fully offscreen impacts were left unlabelled. These are visual estimates from 180 × 144 footage. Blur and shadows can shift an apparent onset by about a frame. They have no independent human or sensor validation.

Frame numbering starts at zero. Decoded presentation timestamps were checked against frame / 25 for every frame. Each time in the CSV corresponds to an actual decoded frame at 40 ms resolution. An uncertainty flag of 1 denotes a candidate whose onset is obscured by a clip or image boundary.

## Recommended coverage

Only wz_lyova_run supports scoring the full sequence with a clear opening and closing boundary. For the other clips use the following continuous windows. Apply each window to both references and predictions before matching. Exclude flagged rows. The windows contain 27 contacts.

| Clip | Inclusive frames | Contacts | Coverage note |
| --- | --- | ---: | --- |
| wz_lyova_walk | 6–49 | 3 | The leading heel at frame 0 is already near its shadow. Frame 1 is a possible contact. Skip the initial partial step. |
| wz_lyova_run | 0–35 | 4 | The leading shoe drops into support at frame 1. The other shoe is already leaving the ground at the start. |
| wz_moshe_walk | 0–77 | 6 | A cut at 78 repeats the approach. The next swing after the repeated strike goes offscreen to the right. |
| wz_moshe_run | 0–40 | 4 | A cut at 41 returns to a planted shoe. The subject later exits left. |
| wz_shahar_walk | 0–82 | 6 | A cut at 83 replays a prior step. The last partial heel at 110 is cropped. |
| wz_shahar_run | 0–44 | 4 | A cut at 45 replays a prior step. The next swing disappears at the right edge. |

The CSV records 33 candidates in total, including two flagged boundary cases and four visible contacts in repeated footage after edits. Repeated contacts have clear onsets but would count the same motion twice. Keep these rows outside the primary windows.
