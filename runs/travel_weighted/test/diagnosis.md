# travel_weighted • Independent test

The model classified 1 of 5 clips correctly. The model abstained on 3. Clip accuracy was 20.0% and macro F1 was 0.200.

## Confused actions

The highest two-way error count was 1 for Jumping and Walking.

| A | B | A → B | B → A | Total | Clip IDs |
| --- | --- | --- | --- | --- | --- |
| Jumping | Walking | 0 | 1 | 1 | T01 |

Counts reflect class support. Inspect both directions and the original clips before proposing a cause.

## Class support and recall

| Reference | Clips | Errors | Abstentions | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Walking | 1 | 1 | 0 | 0.0% | 0.000 |
| Running | 1 | 1 | 1 | 0.0% | 0.000 |
| Jumping | 1 | 1 | 1 | 0.0% | 0.000 |
| Clapping | 1 | 0 | 0 | 100.0% | 1.000 |
| Arm_Swinging | 1 | 1 | 1 | 0.0% | 0.000 |

## Errors by subject

| Subject | Clips | Errors | Error rate | Error clip IDs |
| --- | --- | --- | --- | --- |
| T01_person | 5 | 4 | 80.0% | T01, T02, T04, T05 |

Subject counts alone cannot separate effects of person, action, camera or location.

## Coverage

233 of 1,223 original frames (19.1%) were covered by at least one valid classifier window. Uncovered frames occurred in 5 of 5 clips.

Coverage measures window availability. It gives no frame-level accuracy estimate.

| Clip | Covered frames | Total frames | Coverage | Prediction |
| --- | --- | --- | --- | --- |
| T02 | 0 | 196 | 0.0% | Unclassified |
| T04 | 0 | 226 | 0.0% | Unclassified |
| T05 | 0 | 212 | 0.0% | Unclassified |
| T01 | 34 | 360 | 9.4% | Jumping |
| T03 | 199 | 229 | 86.9% | Clapping |

## Smallest top-two score gaps

Up to five classified clips, ranked by the difference between the two highest mean window probabilities. Small gaps can occur on correct clips. The scores have no calibration guarantee.

| Clip | Reference | First | Score | Second | Gap |
| --- | --- | --- | --- | --- | --- |
| T01 | Walking | Jumping | 0.256 | Clapping | 0.014 |
| T03 | Clapping | Clapping | 0.499 | Arm_Swinging | 0.141 |

Keep the model fixed. Evaluate later changes on a new independent split.
