# Provisional visual reference for KTH handclapping

An AI reviewer judged the five silent training clips blind to predictions, other annotations and generated audio. These provisional judgements have no human validation or recorded audio reference. They support an exploratory check of visible timing. They cannot establish when a physical sound occurred.

The reviewer inspected all 541 decoded frames in consecutive, numbered contact sheets, with enlarged crops of the hands and additional nearest-neighbor views for close calls. OpenCV decoded the local files in presentation order. FFprobe supplied each frame's presentation timestamp in seconds. The two sets of timestamps agreed for every frame. All clips begin at zero and advance in 40 ms steps. No pose estimation, automated event selection, numeric visual thresholds or inferred beat times were used.

Each row in `clap_train.csv` marks the first visible palm contact following separation. Hands already together at the beginning and sustained contact have no additional onset. Frame numbering starts at zero. Offsets are blank because each row represents an instant. A value of 1 in `uncertain` flags ambiguity for qualitative review. Each such row explains the limitation.

| Clip | Source | All frames reviewed | Clear onsets | Uncertain onsets |
|---|---|---|---|---|
| kth11 | person11_handclapping_d1.mkv | 0–79 | 23, 46, 68 | None |
| kth12 | person12_handclapping_d1.mkv | 0–124 | 30, 93 | 62 |
| kth13 | person13_handclapping_d1.mkv | 0–123 | 21, 89 | 55, 123 |
| kth14 | person14_handclapping_d1.mkv | 0–111 | 54, 93 | 18 |
| kth16 | person16_handclapping_d1.mkv | 0–99 | 13, 80 | 46 |

The review covers every visible closure in all five files, with 11 clear onsets and 5 uncertain ones. Both kth11 and kth12 start with hands together. In kth12 the final approach still shows a gap at frame 124 and has no label. In kth13 the hands appear to meet on frame 123, the last available image. That possible contact remains uncertain because there is no subsequent frame.
