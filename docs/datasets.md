# Public datasets: what is in the files

Inspected by opening the files on 2026-10-10. Loaders: `packages/datasets/`. Licences:
`docs/licenses.md`. Both labs are z up with +x in the direction of play; the loaders rotate
+90° about z so play goes along world +y, scale to metres, and keep the lab origin
(`packages/datasets/frames.py`). Neither lab has a court, so positions are not baseline-relative.

## Bath tennis serve (`secondserve.datasets.bath`)

- Download: https://researchdata.bath.ac.uk/1454/ (21 MB). Put `Spatio-Temporal Serve Data/`
  and `Data Labels.xlsx` in `data/public/bath_serve/raw/`.
- 42 MAT files (the dataset page says 22), `Serves3D` (75 markers, xyz, 301 frames), mm,
  180 fps, so 1.667 s per serve. No gaps. Outcome labels for 41 (serve 115 unlabelled):
  In, Out, Net, with landing X, Y for In serves (units and origin not documented).
- One right-handed player, apparently, in every file. Racket peak speed 24 to 38 m/s,
  at frames 257 to 273.
- **No marker names.** Segments were inferred from rigid clusters (`bath.SEGMENTS`);
  every body segment stays rigid within 15 mm in every trial (median 0.4 to 7 mm).
  Feet have one marker each, so foot orientation is not observable.
- Flags: trials 86 and 95 have no swing in the window (`has_swing`); racket markers in
  trials 1, 6 and 50 are not rigid (`racket_ok`). Use the other 37 for tracking.
- Contact frame is estimated as the peak racket-marker speed; there is no ball marker.
- Not in the data: ball, ball speed, body mass, height, force plates.

## Driveline OpenBiomechanics pitching (`secondserve.datasets.driveline`)

- Download: clone https://github.com/drivelineresearch/openbiomechanics into
  `data/public/driveline/openbiomechanics` (pinned at `44b98da`), then
  `gh release download dataset-v1 --pattern pitching_c3d.zip` (185 MB, SHA-256 checked
  against `scripts/release_checksums.sha256`) and unzip into `data/public/driveline/c3d/`.
- 411 fastballs from 100 pitchers (328 right, 83 left) plus 100 static `*_model.c3d`.
  360 Hz, metres. 45 named markers (Plug-in-Gait style), read by name; some files prefix
  labels with `Skeleton_001_`. One trial has a few NaN samples.
- Metadata: mass, height, age, level, `pitch_speed_mph` (69.5 to 94.4 mph).
- Full-signal assets also downloaded (checksums verified): `force_plate.zip` (18 MB) and
  `joint_angles.zip` (35 MB), unzipped to `data/public/driveline/full_sig/`. Both are
  indexed by `session_pitch` and `time` from 0, aligned with the C3D frames (same count).
  They carry event times: peak knee height, 10% and 100% foot contact, max external
  rotation, ball release (`BR_time`), max internal rotation.
- Force plates: rear and lead, 1080 Hz, pre-filtered at 40 Hz by Driveline. 403 of 411
  pitches. Rear + x = toward home, lead + x = toward second base; lateral sign unresolved.
  **They miss part of the load at the start of each trial**: in the first 100 ms they read
  a median 40% of the vertical force the motion needs, and 8% of the trial's vertical
  impulse goes missing before peak knee height. From peak knee onward they agree with the
  motion within about 2% of impulse (decision 009, diagnosis).

## Visual checks

- `media/m1_bath_serve_58.gif`: segment-centroid stick figure, racket in red.
- `media/m1_driveline_1031_2.gif`: marker stick figure, throwing-hand finger in red.
- Regenerate: `uv run python scripts/render_public_clips.py`.
