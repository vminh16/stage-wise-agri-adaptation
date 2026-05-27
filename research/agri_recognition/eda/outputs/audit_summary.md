# TLU States Dataset Audit

## Overview

- Root: `data\tlu-states`
- Folder classes: 30
- Total files: 14447
- Image files: 6325
- XML annotation files: 5410

## Product-Level Counts

| Product | Image files |
| --- | ---: |
| apple | 1874 |
| grape | 1231 |
| orange | 580 |
| potato | 2322 |
| strawberry | 318 |

## Folder Classes

| Label | Origin | Product | Images | TXT | XML annotations |
| --- | --- | --- | ---: | ---: | ---: |
| america_apple | america | apple | 386 | 0 | 386 |
| america_grape | america | grape | 251 | 0 | 251 |
| america_orange | america | orange | 81 | 0 | 81 |
| australia_orange | australia | orange | 43 | 0 | 43 |
| china-potato | china | potato | 176 | 104 | 176 |
| china-strawberry | china | strawberry | 128 | 0 | 75 |
| china_apple | china | apple | 64 | 0 | 64 |
| china_grape | china | grape | 49 | 0 | 49 |
| china_orange | china | orange | 50 | 0 | 0 |
| chinese_apple | chinese | apple | 64 | 0 | 64 |
| chinese_grape | chinese | grape | 49 | 0 | 0 |
| chinese_orange | chinese | orange | 50 | 0 | 50 |
| dalat-potato | dalat | potato | 645 | 645 | 72 |
| dalat-strawberry | dalat | strawberry | 190 | 0 | 0 |
| japan_apple | japan | apple | 383 | 0 | 383 |
| japan_grape | japan | grape | 141 | 0 | 141 |
| japan_orange | japan | orange | 188 | 0 | 188 |
| korea_grape | korea | grape | 288 | 0 | 288 |
| korea_orange | korea | orange | 50 | 0 | 50 |
| netherlands_apple | netherlands | apple | 99 | 0 | 99 |
| newzealand_apple | newzealand | apple | 666 | 0 | 666 |
| other-potato | other | potato | 1501 | 1951 | 1501 |
| southafrica_apple | southafrica | apple | 112 | 0 | 112 |
| southafrica_grape | southafrica | grape | 147 | 0 | 147 |
| vietnam_apple | vietnam | apple | 50 | 0 | 50 |
| vietnam_grape | vietnam | grape | 256 | 0 | 256 |
| vietnam_orange | vietnam | orange | 59 | 0 | 59 |
| vietnamese_apple | vietnamese | apple | 50 | 0 | 50 |
| vietnamese_grape | vietnamese | grape | 50 | 0 | 50 |
| vietnamese_orange | vietnamese | orange | 59 | 0 | 59 |

## File Extensions

| Extension | Files |
| --- | ---: |
| .heic | 51 |
| .jpeg | 108 |
| .jpg | 6147 |
| .mov | 1 |
| .png | 19 |
| .py | 4 |
| .t7 | 4 |
| .txt | 2703 |
| .xml | 5410 |

## Existing Pair Split Files

- `test_pairs.txt`: china potato, dalat potato, other potato, china strawberry, dalat strawberry
- `train_pairs.txt`: china potato, dalat potato, other potato, china strawberry, dalat strawberry
- `val_pairs.txt`: china potato, dalat potato, other potato, china strawberry, dalat strawberry

## Research Decision

The main training label should be the raw folder label. Product-level labels are useful for analysis and ablation, but not the primary label for Stage 1.
