# travel_weighted • Independent test

The model classified 2 of 5 clips correctly. The model abstained on 1. Clip accuracy was 40.0% and macro F1 was 0.300.

## Confused actions

The highest two-way error count was 1 for Arm_Swinging and Clapping, Clapping and Walking.

| A | B | A → B | B → A | Total | Clip IDs |
| --- | --- | --- | --- | --- | --- |
| Arm_Swinging | Clapping | 1 | 0 | 1 | T05 |
| Clapping | Walking | 0 | 1 | 1 | T01 |

Counts reflect class support. Inspect both directions and the original clips before proposing a cause.

## Class support and recall

| Reference | Clips | Errors | Abstentions | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Walking | 1 | 1 | 0 | 0.0% | 0.000 |
| Running | 1 | 0 | 0 | 100.0% | 1.000 |
| Jumping | 1 | 1 | 1 | 0.0% | 0.000 |
| Clapping | 1 | 0 | 0 | 100.0% | 0.500 |
| Arm_Swinging | 1 | 1 | 0 | 0.0% | 0.000 |

## Errors by subject

| Subject | Clips | Errors | Error rate | Error clip IDs |
| --- | --- | --- | --- | --- |
| T01_person | 5 | 3 | 60.0% | T01, T04, T05 |

Subject counts alone cannot separate effects of person, action, camera or location.

## Coverage

540 of 1,223 original frames (44.2%) were covered by at least one valid classifier window. Uncovered frames occurred in 5 of 5 clips.

Coverage measures window availability. It gives no frame-level accuracy estimate.

| Clip | Covered frames | Total frames | Coverage | Prediction |
| --- | --- | --- | --- | --- |
| T04 | 0 | 226 | 0.0% | Unclassified |
| T01 | 87 | 360 | 24.2% | Clapping |
| T02 | 75 | 196 | 38.3% | Running |
| T05 | 151 | 212 | 71.2% | Clapping |
| T03 | 227 | 229 | 99.1% | Clapping |

## Smallest top-two score gaps

Up to five classified clips, ranked by the difference between the two highest mean window probabilities. Small gaps can occur on correct clips. The scores have no calibration guarantee.

| Clip | Reference | First | Score | Second | Gap |
| --- | --- | --- | --- | --- | --- |
| T01 | Walking | Clapping | 0.464 | Jumping | 0.015 |
| T02 | Running | Running | 0.334 | Jumping | 0.090 |
| T03 | Clapping | Clapping | 0.490 | Arm_Swinging | 0.113 |
| T05 | Arm_Swinging | Clapping | 0.545 | Jumping | 0.274 |

Keep the model fixed. Evaluate later changes on a new independent split.
