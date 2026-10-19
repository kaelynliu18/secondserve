# The player's twin, version by version

One serve (SwingVision, 18 October practice, serve 2, ad side), one camera, about 30
frames per second. Every version is judged on the same four measures (targets set before the
iterations): the 3D serve's match to the video, how closely the twin follows that 3D serve,
how steady the twin is, and whether it finishes the serve. GIFs are in `media/archive/`
(local: the player's own footage).

| Measure | Target |
| --- | --- |
| 3D serve vs video (median per frame) | under 10 px (about 1.5% of the player's height) |
| Twin vs 3D serve, joint angles | at or under the lab twin, 5.1 deg |
| Twin wobble above 6 Hz | at or under the lab twin: joints 1.0 deg, pelvis 1.2 mm |
| Twin vs video (median per frame) | as close to the 3D serve's match as possible |
| Completes the serve with no outside help | always |

| Version | What changed | 3D vs video | Twin follows 3D | Wobble (joints, pelvis) | Twin vs video | Finished | Racket speed at contact (twin / 3D) | GIF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | First run: 3D serve straight into the twin | 14.7 px | 12.0 deg | n/a | n/a | No: fell at 1.4 s of 2.8 s | n/a | none |
| v1 | 3D serve smoothed before the twin (pelvis 4 Hz, orientation 6 Hz, joints 8 Hz; single-frame glitches removed): unsmoothed, the pelvis moved at up to 13.6 m/s | 12.2 px | 5.8 deg | 1.42 deg, 2.9 mm | 34.8 px | Yes | 14.7 / 16.7 m/s | `twin_kaelyn_serve2.gif`, `twin_overlay_v1.gif` |
| v2 | 3D serve fitted with the serve prior 4 times weaker (5 instead of 20 px per rad): on 13 serves it matched the video 40% closer | 8.4 px | 7.9 deg | 2.11 deg, 2.8 mm | 33.5 px | No: fell at 94%, in the landing | 21.1 / 20.5 m/s | `twin_overlay_v2.gif` |
| v3 | Racket tracked in the video (YOLOX-s box nearest the hand, a racket point in the 3D fit); twin commands penalised 3 times more for jerkiness (smoothness 1e-3) | 8.3 px | 5.7 deg | 1.86 deg, 3.0 mm | 23.5 px | Yes | 12.5 / 10.3 m/s at the estimated contact frame (peak near contact 23 m/s: the contact estimate is early) | `twin_overlay_v3.gif` |
