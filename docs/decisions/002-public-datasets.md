# 002: Public datasets for M1 to M3 and scoreboard rows 1 and 2

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

The brief names a "Bath tennis serve dataset" and Driveline OpenBiomechanics pitching for M1,
and asks scoreboard row 1 for kinematics error "against ground truth on a public high-speed
sports dataset", with row 2 as an ablation on the same data. No dataset had been chosen.

## Options and findings (web pages read 2026-10-10; to be confirmed by opening the files in M1)

- **Bath serve dataset**, Durlind, Martinez-Hernandez and Assaf, DOI 10.15125/BATH-01454,
  https://researchdata.bath.ac.uk/1454/. Marker-based, 8-camera system at 180 fps, 22 serves,
  each a 75 x 3 x 301 MAT array (markers, xyz, frames), labels In/Out/Net with landing
  coordinates. 21 MB. CC BY 4.0. No video. Participant count, units, axes, marker names,
  racket markers and ball speed are not stated.
- **Driveline OpenBiomechanics**, https://github.com/drivelineresearch/openbiomechanics.
  411 fastball trials from 100 pitchers, C3D markers at 360 Hz, force plates at 1080 Hz,
  `pitch_speed_mph` in the POI table. Data licence CC BY-NC-SA 4.0 plus an exclusion for staff
  of professional sports organisations and financial firms. About 1.1 GB compressed for
  pitching plus hitting; the download script needs GitHub CLI authentication.
- **Row 1 candidates** (video plus 3D ground truth of fast motion):
  - AthletePose3D (arXiv 2503.07499): throws (javelin, discus, shot put), running, figure
    skating; 60 to 120 fps video; CC BY-NC-SA. Its paper labels the data "markerless", so how
    good the ground truth is needs checking.
  - SportsPose (arXiv 2304.01865): 7 views, 24 subjects, 5 sports, ground truth checked
    against a marker system at 34.5 mm mean error. The activities and licence could not be
    confirmed from the pages read.
  - Neither is tennis or 240 fps. Bath has no video, so it cannot serve row 1.

## Choice

- M1 serve data: the Bath dataset. M1 pitch data: Driveline pitching only.
- Rows 1 and 2: same dataset for both (row 2 is row 1 with and without the physics tracker).
  Pick between AthletePose3D and SportsPose at the start of M4, after opening both. Leaning
  AthletePose3D, for the overhead throwing arm, if its ground truth checks out.

## Why

- Bath is the only public marker-based serve dataset found, is small and has an open licence.
  It has no ball speed, so serve outcome checks use Driveline (row 3) and later the athlete's
  radar (row 4).
- Rows 1 and 2 need video, which only matters from M4. Choosing now would mean choosing
  without opening the data, against the "inspect, do not assume" rule.
- Driveline is over the 1 GB threshold for both sports together and needs a GitHub login:
  the user approves the download and authenticates.
