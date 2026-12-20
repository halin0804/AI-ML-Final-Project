# Walking contacts for the training pilot

An AI reviewer inspected the lower body across all 503 native frames in six public training clips, then checked enlarged shoe crops around each apparent strike. The review used no pose tracks, contact detectors, model outputs or timing labels. The visual criterion was the first frame where any part of either swinging shoe appeared to touch the pavement. Adjacent frames helped distinguish the heel from its shadow and confirm support. Feet planted at the start and offscreen impacts were omitted.

Frame IDs start at zero. Every frame's presentation timestamp from ffprobe matched OpenCV's decoded time and frame / 25. The 180 × 144 resolution, clothing, motion blur and shadows can move an apparent strike by a frame (40 ms) or more. These are provisional AI estimates without human or sensor validation.

Use the inclusive interval in windows.csv for each clip and keep only uncertain = 0. Of 35 candidates, 31 remain, with counts of 7, 5, 5, 3, 6 and 5 in CSV clip order.

- Eli cuts at frame 72. Frame 77 repeats the strike at 64.
- Lena cuts at frame 73. Frames 83 and 97 repeat the strikes at 50 and 64.
- The other four clips have no obvious cuts. Ido frame 42 may be a strike, but the clip ends before support is visible. Treat overlapping forecast targets as unknown.
- Some early strikes have very little visible history. Construct input and target intervals wholly within each clip's retained window. Omit examples missing required history or future coverage.
