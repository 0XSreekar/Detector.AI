# Models

Not in Git, because they are large. Copy them into this folder.

| File | What |
|---|---|
| `lids.pt` | Counter: finds capacitor tops and empty holes (YOLO26s, trained by us) |
| `rating.pt` | Reader for blurred, moving labels (trained by us) |
| `rating_heldback.pt` | The same reader without 7 of the labels. Only for tests |
| `lids_before_26dec.pt` | The older counter |

Without `lids.pt` the app counts with OpenCV circles. Without `rating.pt` it reads sharp labels only.
