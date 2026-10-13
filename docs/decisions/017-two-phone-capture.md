# 017: Two phones (front and side) as the capture target (M4)

Date: 2026-10-12. Status: accepted as the target by the user ("two is ideal for user end");
the brief (KICKOFF.md, three phones) still needs the user's edit.

## Context

The brief specifies three phones at 240 fps. Setting up three phones is the biggest burden
on the player; two (front and side) is what the user wants for the product.

## Study (scripts/camera_study.py, synthetic, public ground truth)

Joint centres and the racket head (or ball hand) from the fitted bodies on the Bath serve and
a Driveline pitch, projected into virtual 1080p phones 6 m away (front toward the net or
plate, side from the right), with 2D noise, motion blur, 2% gross errors, torso occlusion and
1 cm / 0.3 degree calibration error, triangulated and smoothed at 12 Hz. Three seeds each.

| Serve, 4 px noise | 2 phones | 3 phones |
| --- | --- | --- |
| Median 3D error | 38 mm | 32 mm |
| Hitting forearm direction, last 0.3 s to contact | 4.1 deg | 3.0 deg |
| Hitting upper arm, same window | 2.9 deg | 1.9 deg |
| Trunk, thighs, shanks | 1.4-1.9 deg | 1.1-1.6 deg |
| Keypoints lost (gaps > 0.1 s) | 1.2% | 0% |

With 8 px noise the hitting forearm reaches 6.1 against 4.6 degrees; on the pitch the two
layouts differ by under 1 degree except the short hand-to-ball segment.

## Choice and why

Two phones. The third phone buys about 1 degree on the hitting arm and 6 mm overall; the
quality of the 2D tracking (noise, blur) matters more than the third view. Mitigations: film
at 240 fps in good light (less blur), calibrate on a known object, and let the physics twin and
the consistency check (decision 016) reject physically impossible frames.

## Caveats (not yet tested)

Occlusion is modelled only for the torso (not arm over arm, not the racket edge-on); timing
sync, rolling shutter and real 2D-estimator errors are assumed, not measured. The real test is
the player's own two-phone capture against a reference.

## Consequences

- Proposed brief edit (KICKOFF.md section 2): "Two-phone capture at 240 fps (front and side)"
  in place of three; the user makes this edit.
- M4 builds for two views; a third phone stays optional for higher accuracy.
