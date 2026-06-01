# Dataset Split Paper-v1

Ngày tạo: 2026-05-31

## Mục tiêu

Tạo split có thể dùng để chạy lại baseline mà không lặp lại leakage theo path
hoặc nội dung ảnh đã phát hiện trong audit.

## Quy tắc

1. Dataset nguồn dưới `data/tlu-states` không bị xóa hoặc đổi tên.
2. Manifest giữ đủ 6,325 file để bảo toàn provenance.
3. SHA-256 là khóa dedup chính xác.
4. Nếu nhiều path có cùng SHA-256 và cùng canonical label, chỉ giữ một đại diện
   xác định theo thứ tự path.
5. Nếu cùng SHA-256 nhưng khác canonical label, loại toàn bộ group khỏi split và
   ghi vào metadata để review thủ công.
6. Sau exact dedup, ảnh cùng canonical label được nối thành group nếu dHash có
   Hamming distance `<= 1`.
7. Mỗi perceptual group chỉ được gán nguyên khối vào một split.

## Lý do chọn dHash threshold 1

Screening trên dataset thật cho thấy:

| Threshold | Largest connected component |
| ---: | ---: |
| 0 | 12 |
| 1 | 221 |
| 2 | 543 |
| 4 | 1,437 |

Threshold `1` là mức bảo thủ cao nhất vẫn giữ được khả năng phân bổ validation
và test hợp lý cho class lớn nhất. Threshold `2` tạo component lớn hơn kích
thước validation mục tiêu và làm suy giảm chất lượng stratification.

## Kết quả sinh split

| Thuộc tính | Giá trị |
| --- | ---: |
| Source rows | 6,325 |
| Raw folders | 30 |
| Canonical classes | 24 |
| Unique SHA-256 contents | 5,878 |
| Same-label exact duplicates collapsed | 446 |
| SHA-256 label-conflict groups excluded | 1 |
| Eligible rows | 5,877 |
| Perceptual groups | 4,973 |
| Largest perceptual group | 58 |
| Train | 4,115 |
| Validation | 881 |
| Test | 881 |

## Kiểm chứng độc lập

| Kiểm tra | Kết quả |
| --- | ---: |
| Path overlap giữa các split | 0 |
| SHA-256 overlap giữa các split | 0 |
| Perceptual-group overlap giữa các split | 0 |
| Cặp cùng class có dHash distance `<= 1` đi xuyên split | 0 |
| Class coverage train / validation / test | 24 / 24 / 24 |

Metadata tái lập:

```text
artifacts/splits/split_metadata.json
```

Manifest SHA-256:

```text
673863da4508ce115f586680a452093a99fcf34d9d3ee828910da6a146db0430
```

## Lệnh tái sinh

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe datasets\tlu_states_manifest.py --root data\tlu-states --output artifacts\tlu_states_manifest.csv
C:\Users\USER\anaconda3\envs\swat\python.exe datasets\tlu_states_splits.py --manifest artifacts\tlu_states_manifest.csv --output-dir artifacts\splits --seed 42 --perceptual-hamming-threshold 1
```

## Giới hạn còn lại

Split paper-v1 đủ để chạy lại baseline với kiểm soát tốt hơn split cũ. Tuy
nhiên dHash là heuristic screening, không phải annotation nguồn chụp. Trước khi
chốt bảng Results cuối cùng, cần review thủ công burst sequence hoặc bổ sung
source-group metadata nếu dataset có thông tin nguồn.

