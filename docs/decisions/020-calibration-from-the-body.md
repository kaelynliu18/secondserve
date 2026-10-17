# 020: Calibrate the two phones from the player's body, not the court

Date: 2026-10-17. Status: accepted for the MVP (implemented and tested on synthetic data).

## Context

The design calibrated the cameras from court lines. With the two-phone layout of decision 017
(front phone about 5 m in front of the server facing back, side phone about 5 m to the side),
the front phone sees only lines along the baseline, which are collinear, and the side phone
does not see the service-line corners: court lines cannot fix either camera. A consumer may
also film away from a court.

## Choice

Use the player as the calibration pattern (`secondserve.capture.calibration`):
the same 30-plus keypoints seen by both phones over hundreds of frames give the relative pose
(essential matrix, MAGSAC); one known length gives the scale (the racket, or the player's
height, which the app asks for); the floor comes from each foot's lowest points while
standing. Focal length from the phone's video metadata.

## Results (synthetic serve, 2 virtual phones, 6 px keypoint noise plus 3% wild detections)

- Relative layout: spacing 8.507 m against 8.485 m, angle between views 90.4 against 89.9
  degrees (plain RANSAC was off by 24-38 degrees; MAGSAC within 0.5).
- Whole pipeline self-calibrated (no true cameras used): MPJPE 21.5 mm.
- Known gap: about 3 degrees of floor tilt from the player's forward lean (the test player's
  front toes are also raised). The ball toss is the planned gravity cue: a tossed ball
  accelerates straight down.

## Consequences

The filming guide's empty-court clip is no longer needed; the player's height is.
