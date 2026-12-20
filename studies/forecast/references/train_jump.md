# Weizmann jump landing proxies

An AI reviewer inspected all 382 frames of the six training pjump clips in presentation order using numbered full-frame sheets and enlarged foot crops. No pose data, model outputs, inferred event times or audio were used. The reviewer checked adjacent frames for clearance, descent and settling. A landing is the first visible return of either foot to the pavement after both feet have been airborne. Each landing counts once, even if one foot settles later.

The labels are provisional visual estimates without independent human review or force measurements. The 180 × 144 images, motion blur and shadows can hide the first instant of contact. Seven of 25 labels have uncertain set to 1. The other 18 still have the temporal limits of 25 fps. The Ido clip starts in flight, so frame 5 is flagged for incomplete lead-in. No visible cuts or replays were found. All six windows cover the entire clip, including both endpoints.

Frames are zero-based. Each time_sec is the source presentation timestamp reported by FFprobe. These timestamps matched the OpenCV decode and advanced in 40 ms steps from zero. The reviewer used adjacent frames to confirm contact retrospectively. For a causal forecast, use these annotations as targets and restrict the forecast inputs to observations available by the prediction time.
