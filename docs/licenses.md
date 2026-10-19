# Datasets and models

Every dataset, model and set of weights the project uses, with its licence and source.
Add a row before the first use. "Gated" means registration or approval is required; never
work around a gate.

| Name | Type | Used for | Licence | Commercial use | Gated | Source | Local path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bath tennis serve dataset (Durlind et al. 2025), DOI 10.15125/BATH-01454 | Dataset, marker mocap | M1-M3 serve tracking | CC BY 4.0 | Yes, with attribution | No | https://researchdata.bath.ac.uk/1454/ | `data/public/bath_serve/raw/` |
| Driveline OpenBiomechanics, pitching | Dataset, marker mocap + force plates | M1-M3 pitch tracking, row 3 | Data: CC BY-NC-SA 4.0 + exclusion for pro sports orgs and financial firms; code: MIT. ShareAlike: published derivatives of the data carry the same licence | No | GitHub login for the download script | https://github.com/drivelineresearch/openbiomechanics | `data/public/driveline/` (pitching C3D, force plate, joint angles) |
| SMPL-X v1.0 (Pavlakos et al. 2019), neutral, male and female body models | Model, parametric body mesh | Display mesh for the twin (renders, viewer); body shape fit at M4 | SMPL-X Model License: non-commercial scientific research, education and artistic projects; no redistribution of the model files | No: a commercial licence is needed from Meshcapade / Max Planck before any paid product | Yes, registration and licence acceptance by the user | https://smpl-x.is.tue.mpg.de | `data/models/smplx/` (`SMPLX_*.npz`) |
| RTMW-x whole-body pose (OpenMMLab MMPose, `rtmw-dw-x-l_simcc-cocktail14_270e-384x288`) and YOLOX-m person detector (`yolox_m_8xb8-300e_humanart`), ONNX, run through `rtmlib` 0.0.16 | Models, 2D keypoint detection (133 whole-body points) | M4: 2D keypoints from the player's phone videos | Released with MMPose under Apache 2.0 (`rtmlib`: Apache 2.0); the weights have no separate licence text on the download page, and the training mix ("cocktail14", 14 public pose datasets) includes datasets with non-commercial terms | Unclear: check the training datasets' terms before any paid product | No | https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose, downloads from download.openmmlab.com | `data/models/rtmw/` (`*.onnx`, 229 MB + 101 MB) |
| PyAV 18.1.0 (Python bindings to FFmpeg), with the FFmpeg libraries its wheel bundles | Library, video and audio decoding | M4: frames, timestamps and sound from the phone videos (`capture/video.py`) | PyAV: BSD 3-Clause. Bundled FFmpeg: LGPL 2.1+, but this wheel includes libx264 (GPL), so treat the bundle as GPL | Fine for the research pipeline; a shipped app should decode with the phone's own video APIs or an LGPL-only FFmpeg build | No | https://pypi.org/project/av/ | Python environment (`uv.lock`) |
| CalTennis (Demler, Xie, Werner, Szczuka, Perona, Caltech 2026, arXiv 2606.20542) | Dataset, multi-view tennis video (2-14 synchronised iPhones, 1080p 60 fps, camera calibration, per-frame timestamps; no motion capture) | M4: first real phone video; test of calibration from the body against the given calibration; other players' serves | CC BY-NC 4.0 | No: research and testing only; needs the authors' permission before any paid product | No | https://huggingface.co/datasets/demalenk/caltennis | `data/public/caltennis/` (one session so far) |
| YOLOX-s (Megvii, release 0.1.1rc0), COCO-trained, ONNX (`yolox_s.onnx`, sha256 c5c2d13e…) | Model, object detection (80 COCO classes; class 38 tennis racket) | M4: racket position in each frame of one-phone video (`perception/racket.py`) | YOLOX code and weights: Apache 2.0; trained on COCO (annotations CC BY 4.0, images under Flickr terms) | Yes for the weights' licence; check COCO image terms before a paid product | No | https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 | `data/models/yolox/yolox_s.onnx` (36 MB) |

Both downloaded 2026-10-10. Terms read from the source pages on 2026-10-10; Driveline's
`LICENSE-DATA.md` was re-read at download. SMPL-X downloaded by the user on 2026-10-13. Its
licence also forbids publishing the model files, so meshes rendered from it may appear in
`media/` but the `.npz` files and any exported mesh assets stay out of git.

RTMW and YOLOX downloaded 2026-10-17 with the user's approval; not committed (`data/` is ignored).

CalTennis session `03_04_2026_16_30_court1` (4 phones, 1.8 GB) downloaded 2026-10-18 with the user's approval; not committed.

YOLOX-s downloaded 2026-10-19 (36 MB, under the 1 GB line; user asked for best judgement to get the model working); not committed.
