# Báo cáo Day 18

Mã số: 2A202604062
Link fork GitHub: https://github.com/phamphunguyenhung/K5-L2-DAY18-PhamPhuNguyenHung-2A202604062-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân · NVIDIA Quadro P1000 (4GB VRAM, CUDA 11.8)

## 1. Dữ liệu và rà nhãn

Kết quả chạy `python scripts/lab.py labels` sau khi rà bằng mắt toàn bộ 54 ảnh thật:
- Tập `test_real` (24 ảnh): tổng **109 `car`**, **31 `person`** · so với nhãn gán sẵn: **giữ nguyên 138, chỉnh 0, thêm 2, xóa 5**.
- Tập `real_train` (30 ảnh): tổng **151 `car`**, **11 `person`** · so với nhãn gán sẵn: **giữ nguyên 156, chỉnh 2, thêm 4, xóa 19**.

Lỗi phổ biến của bộ nhãn gán sẵn (YOLO26x) là gắn nhầm người đang điều khiển xe máy/xe đạp thành `person`, giữ lại các vật quá nhỏ (< 12×12 px) hoặc xe buýt cần bỏ theo guideline, và bỏ sót một số xe bị nhòe hoặc bị che một phần. Ca khó quyết định tiêu biểu là ảnh `r016` (tập test): vùng bên trái bị nhòe chuyển động và chói sáng mạnh nhưng vẫn nhận ra rõ đầu xe và thùng của một xe tải trắng (> 12×12 px) nên mình giữ nhãn `car`, đồng thời bổ sung xe con trắng và xe đỏ lấp ló phía sau, còn đốm mờ sát mép trái không rõ hình dạng thì bỏ qua. Ngoài ra ở `r019` và `r028`, các xe đỗ sát nhau hoặc bị cắt ở mép khung hình cần kéo box sát phần nhìn thấy để không bao trùm sang nền đường.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 57.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 55.2 | 61.4 | 49.0 | 80.4 |
| synth_only | 36.0 | 38.6 | 33.4 | 93.9 |

`synth_only` đạt tới **93.9 AP50** trên tập kiểm tra CARLA nhưng tụt xuống chỉ còn **36.0 AP50** trên ảnh thật (chênh lệch `93.9 - 36.0 = 57.9` điểm AP50, Recall chỉ 27.1%). Quan sát trực tiếp `results/synth_only_misses.jpg` cho thấy model bỏ sót hàng loạt xe ở `r028` (bỏ sót cả xe bán tải trắng lớn bị cắt mép phải lẫn dãy xe đỗ phía sau), `r019` (bỏ sót xe bán tải phía trước và hai xe đỗ bên phải) và `r020` (bỏ sót xe van trắng bên trái). Nguyên nhân chính là ảnh dashcam thật có phản chiếu kính lái, bóng cây râm/ngược sáng gắt, nhiều xe đỗ san sát và xe tải/bán tải đa dạng, trong khi ảnh CARLA có ánh sáng phẳng, bối cảnh trống và các mẫu xe/người lặp lại nên model không tổng quát hóa được sang ảnh thật.

## 3. Quá trình thử nghiệm

Toàn bộ các lượt đầu giữ nguyên `seed=0`, `iterations=400`, `imgsz=480`, `freeze=10` và mỗi lượt chỉ thay đổi một yếu tố để tách riêng nguyên nhân:

1. **`exp1_mix200` (`real=1`, `synth.count=200`)**
   - *Giả thuyết:* Tập `real_train` chỉ có 11 box `person`, nên trộn thêm 200 ảnh synthetic sẽ bổ sung mẫu `person` và tăng AP50 so với `real_only` (55.2).
   - *Kết quả:* AP50 thật tăng lên **62.6** (+7.4 điểm; `car` 67.5, `person` 57.7).
   - *Nhận xét & quyết định:* Đúng giả thuyết, đặc biệt `person` tăng +8.7 điểm. Thử giảm lượng synthetic xuống 100 ở lượt sau để xem tỉ lệ ảnh thật cao hơn có tốt hơn nữa không.

2. **`exp2_mix100` (`real=1`, `synth.count=100`)**
   - *Giả thuyết:* Giảm từ 200 xuống 100 ảnh synthetic giúp tăng tỉ lệ ảnh thật (30/130 thay vì 30/230), có thể giảm nhiễu domain.
   - *Kết quả:* AP50 thật đạt **60.3** (`car` 66.1, `person` 54.5), thấp hơn `exp1_mix200` 2.3 điểm.
   - *Nhận xét & quyết định:* Giảm xuống 100 làm thiếu hụt mẫu `person` và đa dạng góc nhìn. Chọn mốc `200` ảnh synthetic để thử tiếp các phép augmentation.

3. **`exp3_mix200_flip` (Augmentation đơn giản: `fliplr=0.5`)**
   - *Giả thuyết:* Lật ngang không làm biến dạng hình học hay màu sắc nhưng tăng gấp đôi đa dạng hướng xe và người đi bộ.
   - *Kết quả:* AP50 thật nhảy vọt lên **68.2** (+5.6 so với `exp1_mix200`; `car` 68.4, `person` **68.0**).
   - *Nhận xét & quyết định:* Kiểm tra `results/exp3_mix200_flip_batch.jpg` thấy các khung `car` và `person` sau khi lật đều sắc nét, khớp sát vật thể (`train-s-01-0030.jpg`, `train-s-04-0006.jpg`). Giữ `fliplr=0.5` làm thành phần cốt lõi.

4. **`exp4_mix200_mosaic` (Augmentation nâng cao: `mosaic=0.5`)**
   - *Giả thuyết:* Ghép 4 ảnh bằng Mosaic giúp model học đa tỷ lệ và bố cục vật thể bị che khuất tốt hơn.
   - *Kết quả:* AP50 thật tụt xuống **59.5** (`car` 68.6, `person` giảm mạnh còn 50.5).
   - *Nhận xét & quyết định:* Soi `results/exp4_mix200_mosaic_batch.jpg` thấy việc ghép 4 ảnh ở cỡ 480 px làm `person` nhỏ bị thu bé và một số box bị cắt sát mép (`train-s-04-0058.jpg`), trong khi 400 iterations chỉ chạy 14 epoch nên model không kịp hội tụ sạch ở các epoch cuối. Loại bỏ Mosaic.

5. **`exp5_mix200_fda` (Augmentation nâng cao: `offline.copies=1, apply_to="synth", style="fda"`)**
   - *Giả thuyết:* Dùng FDA mượn phổ tần số thấp từ `real_train` sang ảnh synthetic sẽ kéo màu sắc và ánh sáng gần ảnh thật hơn.
   - *Kết quả:* AP50 thật giảm còn **59.0** (`car` 65.8, `person` 52.2).
   - *Nhận xét & quyết định:* Soi `results/exp5_mix200_fda_augmented.jpg` thấy FDA khi lấy tham chiếu ảnh ban ngày của `real_train` áp lên ảnh đêm CARLA đã tạo ra các vệt lóa sáng xanh/trắng loang lổ trên mặt đường và làm mờ chi tiết xe. Ngoài ra `copies=1` tạo thêm 200 ảnh synth (tổng 400 synth vs 30 real) khiến domain thật bị loãng và chỉ còn 8 epoch. Không dùng FDA.

6. **`exp6_filtered` (Lọc synthetic bằng `experiments/synth_exclude.txt`)**
   - *Giả thuyết:* Phân tích `data/synth.csv` và `offline/synth.html` cho thấy 217/448 ảnh synthetic có `n_car=0` (đa số là xe buýt kèm 1 người đi sát/xuyên vào thân xe như `m001`, `m002`, `m004`, `m005`). Loại bỏ 217 ảnh này trong `experiments/synth_exclude.txt` và giữ 200 ảnh từ 231 ảnh còn lại (`n_car>=1`) sẽ giúp model học `car` sạch hơn.
   - *Kết quả:* AP50 thật đạt **62.4** (`car` tăng từ 67.5 lên **69.2**, nhưng `person` giảm từ 57.7 xuống 55.6).
   - *Nhận xét & quyết định:* Lọc bỏ `n_car=0` đúng là giúp `car` tăng +1.7 điểm, nhưng vô tình loại bớt nhiều frame có `person` rõ ở cự ly gần. Cần tăng lặp ảnh thật (`real=3`) để cân bằng tỷ lệ thật/giả.

7. **`exp7_filtered_flip` (`real=3`, `synth=200` đã lọc, `fliplr=0.5`)**
   - *Giả thuyết:* Kết hợp ảnh synthetic đã lọc, `fliplr=0.5` và tăng `real=3` (90 lượt ảnh thật vs 200 synth) sẽ giữ được độ chính xác của `car` lẫn `person`.
   - *Kết quả:* AP50 thật đạt **63.9** (`car` 66.9, `person` 60.8) — tốt hơn `exp1_mix200` và `exp6_filtered` nhưng chưa vượt `exp3_mix200_flip` (68.2) ở cùng mức 400 bước vì tổng số ảnh tăng lên 290 khiến số epoch giảm xuống 11 epoch.
   - *Nhận xét & quyết định:* Khi tăng `real=3` và giữ `200` synth, cần tăng `iterations` lên `800` và nâng `imgsz=640` để model đủ bước học và nhìn rõ vật nhỏ.

8. **`exp8_best_combo` (`real=3`, `synth=200` đã lọc, `fliplr=0.5`, `scale=0.3`, `hsv_s=0.4`, `hsv_v=0.4`, `iterations=800`, `imgsz=640`)**
   - *Giả thuyết:* Giữ bộ dữ liệu cân bằng (`90 thật + 200 synth đã lọc`), kết hợp `fliplr=0.5` với biến đổi tỷ lệ nhẹ (`scale=0.3`) và ánh sáng (`hsv_s=0.4, hsv_v=0.4`), đồng thời tăng `imgsz=640` và `800 iterations` (22 epoch) sẽ giúp phát hiện xe/người ở xa và trong vùng tối tốt hơn.
   - *Kết quả:* AP50 thật đạt **76.8** (`car` **79.5**, `person` **74.2**, Recall **65.7**, Precision **86.0**).
   - *Nhận xét:* Kiểm tra `results/exp8_best_combo_batch.jpg` xác nhận ảnh và box sau `fliplr`/`scale`/`hsv` rõ nét, không biến dạng (`r046.jpg`, `r052.jpg`, `r075.jpg`). Trong `results/exp8_best_combo_misses.jpg`, phần lớn xe bị sót trước đây ở `r019` (xe bán tải, xe hatchback trắng) đã được phát hiện chính xác.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 55.2 | 61.4 | 49.0 | 53.6 | 72.8 | 80.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.0 | 38.6 | 33.4 | 27.1 | 88.4 | 93.9 |
| exp8_best_combo | 90+200+0 | 800 | 640 | 10 | 76.8 | 79.5 | 74.2 | 65.7 | 86.0 | 100.0 |
| exp3_mix200_flip | 30+200+0 | 400 | 480 | 10 | 68.2 | 68.4 | 68.0 | 56.4 | 80.6 | 99.8 |
| exp7_filtered_flip | 90+200+0 | 400 | 480 | 10 | 63.9 | 66.9 | 60.8 | 52.1 | 84.9 | 99.8 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 62.6 | 67.5 | 57.7 | 52.1 | 80.2 | 99.8 |
| exp6_filtered | 30+200+0 | 400 | 480 | 10 | 62.4 | 69.2 | 55.6 | 53.6 | 79.8 | 99.8 |
| exp2_mix100 | 30+100+0 | 400 | 480 | 10 | 60.3 | 66.1 | 54.5 | 55.0 | 77.8 | 100.0 |
| exp4_mix200_mosaic | 30+200+0 | 400 | 480 | 10 | 59.5 | 68.6 | 50.5 | 51.4 | 77.4 | 99.8 |
| exp5_mix200_fda | 30+200+200 | 400 | 480 | 10 | 59.0 | 65.8 | 52.2 | 50.7 | 78.0 | 99.8 |

Cấu hình được chọn là **`exp8_best_combo`**, đạt **76.8 AP50** trên `test_real`, cải thiện **+21.6 điểm phần trăm** so với baseline `real_only` (55.2 AP50) và **+40.8 điểm** so với `synth_only` (36.0 AP50). Trong các yếu tố thử nghiệm đơn lẻ ở 400 bước và `imgsz=480`, lật ngang `fliplr=0.5` (`exp3_mix200_flip`, 68.2 AP50) kết hợp trộn 200 ảnh synthetic mang lại bước nhảy rõ rệt nhất; ngược lại Mosaic 480px và FDA không lọc ngày/đêm đều làm giảm chất lượng do thu nhỏ vật thể và gây lóa sáng.

**Giới hạn của bằng chứng:** Toàn bộ 10 cấu hình đều được so sánh và lựa chọn dựa trên cùng một tập `test_real` chỉ gồm **24 ảnh thật** (109 `car`, 31 `person`). Việc chọn cấu hình thắng sau nhiều lượt thử trên tập đánh giá nhỏ có nguy cơ thiên lệch lựa chọn (selection bias) và bám quá sát đặc điểm của 24 ảnh này; do đó mức tăng +21.6 điểm AP50 trên `test_real` không đồng nghĩa chắc chắn sẽ đạt mức cải thiện tương đương trên tập chấm độc lập của Coach.
