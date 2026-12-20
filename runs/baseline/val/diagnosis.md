# baseline • Validation

The model classified 13 of 15 clips correctly. There were no abstentions. Clip accuracy was 86.7% and macro F1 was 0.850.

## Confused actions

The highest two-way error count was 2 for Running and Walking.

| A | B | A → B | B → A | Total | Clip IDs |
| --- | --- | --- | --- | --- | --- |
| Running | Walking | 2 | 0 | 2 | wz_lyova_run, wz_shahar_run |

Counts reflect class support. Inspect both directions and the original clips before proposing a cause.

## Class support and recall

| Reference | Clips | Errors | Abstentions | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Walking | 3 | 0 | 0 | 100.0% | 0.750 |
| Running | 3 | 2 | 0 | 33.3% | 0.500 |
| Jumping | 3 | 0 | 0 | 100.0% | 1.000 |
| Clapping | 3 | 0 | 0 | 100.0% | 1.000 |
| Arm_Swinging | 3 | 0 | 0 | 100.0% | 1.000 |

## Errors by subject

| Subject | Clips | Errors | Error rate | Error clip IDs |
| --- | --- | --- | --- | --- |
| KTH_19 | 1 | 0 | 0.0% | None |
| KTH_20 | 1 | 0 | 0.0% | None |
| KTH_21 | 1 | 0 | 0.0% | None |
| WZ_lyova | 4 | 1 | 25.0% | wz_lyova_run |
| WZ_moshe | 4 | 0 | 0.0% | None |
| WZ_shahar | 4 | 1 | 25.0% | wz_shahar_run |

Subject counts alone cannot separate effects of person, action, camera or location.

## Coverage

1,066 of 1,118 original frames (95.3%) were covered by at least one valid classifier window. Uncovered frames occurred in 4 of 15 clips.

Coverage measures window availability. It gives no frame-level accuracy estimate.

| Clip | Covered frames | Total frames | Coverage | Prediction |
| --- | --- | --- | --- | --- |
| wz_moshe_run | 42 | 64 | 65.6% | Running |
| wz_shahar_run | 45 | 67 | 67.2% | Walking |
| wz_shahar_walk | 115 | 120 | 95.8% | Walking |
| wz_moshe_walk | 108 | 111 | 97.3% | Walking |

## Smallest top-two score gaps

Up to five classified clips, ranked by the difference between the two highest mean window probabilities. Small gaps can occur on correct clips. The scores have no calibration guarantee.

| Clip | Reference | First | Score | Second | Gap |
| --- | --- | --- | --- | --- | --- |
| wz_shahar_pjump | Jumping | Jumping | 0.502 | Clapping | 0.186 |
| wz_lyova_pjump | Jumping | Jumping | 0.553 | Clapping | 0.209 |
| wz_moshe_pjump | Jumping | Jumping | 0.560 | Clapping | 0.286 |
| wz_moshe_run | Running | Running | 0.625 | Walking | 0.300 |
| wz_lyova_run | Running | Walking | 0.734 | Running | 0.533 |

Review missed clips alongside correct examples of the same action. Record one observable difference and test one change on the same validation split.
