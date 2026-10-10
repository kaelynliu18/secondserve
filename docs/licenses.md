# Datasets and models

Every dataset, model and set of weights the project uses, with its licence and source.
Add a row before the first use. "Gated" means registration or approval is required; never
work around a gate.

| Name | Type | Used for | Licence | Commercial use | Gated | Source | Local path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bath tennis serve dataset (Durlind et al. 2025), DOI 10.15125/BATH-01454 | Dataset, marker mocap | M1-M3 serve tracking | CC BY 4.0 | Yes, with attribution | No | https://researchdata.bath.ac.uk/1454/ | `data/public/bath_serve/raw/` |
| Driveline OpenBiomechanics, pitching | Dataset, marker mocap + force plates | M1-M3 pitch tracking, row 3 | Data: CC BY-NC-SA 4.0 + exclusion for pro sports orgs and financial firms; code: MIT. ShareAlike: published derivatives of the data carry the same licence | No | GitHub login for the download script | https://github.com/drivelineresearch/openbiomechanics | `data/public/driveline/` (pitching C3D, force plate, joint angles) |

Both downloaded 2026-10-10. Terms read from the source pages on 2026-10-10; Driveline's
`LICENSE-DATA.md` was re-read at download.
