# Six-field reporting card

Template. Fill one row per reported number. The card is the artifact of
Section III-C of the protocol paper.

| Field | Value |
|---|---|
| 1. Initialization and pre-training overlap | model / checkpoint, corpus, benchmark train overlap % and val overlap % |
| 2. Effective object size e | median equivalent square side in px at the reported input side, with estimator and annotation count |
| 3. Coverage eta and fill | eta = d^2, constant fill value (gray / black), resampling factor d; content-bearing fills reported separately |
| 4. Input short side and long-side cap | short side in px, long-side cap in px |
| 5. COCO maxDets and detector query cap | COCO maxDets (per image and category), detector-side prediction cap |
| 6. Runs | number of training seeds and evaluation repeats |

## OVD extension (recommended)

| Field | Value |
|---|---|
| 7. Query vocabulary and prompt | class list, prompt template, synonym policy |
| 8. Matching and post-processing | score gate, IoU matching rule, NMS/TTA/tiling settings |

## Worked example (DOTAv2 both-missed experiment)

| Field | Value |
|---|---|
| 1. Initialization and overlap | GroundingDINO init, DOTAv2 32 epochs; DOTAv2 train overlap 83.7%, val overlap 0% |
| 2. Effective object size e | 17.8 px median equivalent square side at S = 800 |
| 3. Coverage and fill | eta = 1.0 (no resampling), gray fill |
| 4. Short side and long-side cap | 1152 / 1333 |
| 5. COCO maxDets and query cap | 100 / 300 |
| 6. Runs | one deterministic evaluation per checkpoint (no training-seed repeat) |
