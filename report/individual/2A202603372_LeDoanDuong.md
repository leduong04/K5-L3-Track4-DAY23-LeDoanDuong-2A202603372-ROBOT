# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Le Doan Duong
- MSSV: 2A202603372
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): Không dùng AI sinh mã; toàn bộ TODO được viết thủ công theo docstring và test.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `27 passed in 0.48s`

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 8 (bù chuyển động camera) thấy khó nhất vì phải nắm rõ phép chiếu đồng nhất (homography) từ yaw odometry và chia thành phần thứ sai (toạ độ thuần nhất). Lỗi đầu tiên mắc phải là quên sao chép mảng `x` trước khi sửa, dẫn đến hàm sửa lỗi đầu vào ban đầu (test `test_todo8_identity_and_rotation` yêu cầu `x` không đổi).

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): Doan du bao HOTA cao nhat o q thap, r trung binh vi nguon do nhieu nhung bo loc van duoc bao tuong

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| | mặc định | 0.3028 | 0.3085 | 2.326 |
| | chọn | 0.3445 | 0.3458 | 11.980 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? NIS_mean eval của cấu hình chọn (q 1.2 · r 0.015) là 11.98, cao hơn nhiều so với số chiều phép đo (4), cho thấy bộ lọc tin quá vào dự đoán (nhiễu quá trình q lớn so với nhiễu đo r), khả năng tin cậy năng lực dự đoán quá mức so với sai lệch thực tế.
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. Có thay đổi. Ví dụ q 1.2 · r 0.03 (HOTA 0.3417, NIS 4.96) và q 2.4 · r 0.06 (HOTA 0.3397, NIS 1.37) cùng tỉ lệ q/r = 40 nhưng NIS khác hẳn: khi cả q và r đều tăng theo tỉ lệ, độ bất định được khai báo (S = HPHᵀ + R) thay đổi theo absolute, nên NIS thay đổi dù tỉ lệ q/r không đổi; HOTA thì gần như一样 vì trang trọng tương đối giữa dự đoán và phép đo không đổi.
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Dự đoán đúng về hướng: HOTA cao nhất ở q cao (1.2), r thấp (0.015). Sai ở điểm đo lường: dự đoán "r trung bình" nhưng thực tế r thấp (0.015) cho HOTA cao nhất; việc tin nhiều vào dự đoán (q cao) giúp gắn ID ổn định hơn khi người bị che ngắn, nhưng làm tăng NIS (bộ lọc tin dự đoán quá mức).

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): Doan du ByteTrack (byte=True) tang IDF1 nhieu nhat vi giup luu track khi bi che ngan, CMC giup giam IDSW luc robot quay

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3328 | 0.3882 | 123.0 | 0.2863 |
| IoU · Hungarian · 1 tầng | 0.3332 | 0.3875 | 123.5 | 0.2855 |
| + ByteTrack 2 tầng | 0.3458 | 0.4010 | 123.25 | 0.2965 |
| + ngoại hình (ReID) | 0.3479 | 0.4034 | 115.5 | 0.2968 |
| + bù chuyển động camera | 0.4030 | 0.4470 | 81.0 | 0.3401 |
| + ReID + CMC | 0.4083 | 0.4539 | 73.5 | 0.3438 |

- Cặp B chỉ khác một thành phần tăng HOTA nhiều nhất và cơ chế (ví dụ ByteTrack → CMC riêng hoặc ReID riêng → ReID + CMC): Cặp "+ ngoại hình (ReID)" → "+ bù chuyển động camera" (HOTA normal từ 0.3479 lên 0.4030, tăng ~0.055). Cơ chế: khi robot quay, cả ảnh trượt ngang vài chục px mỗi khung, box dự đoán lệch hẳn khỏi người; CMC dời tâm theo homography từ yaw odometry giúp track không bị "bỏ mất" mỗi khi quay, giảm IDSW đáng kể.
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): HOTA normal 0.3332 vs 0.3328, chênh lệch rất nhỏ (~0.0004). Lý do: sau gate IoU ≥ 0.2, mỗi track thường chỉ còn 1 ứng viên hợp lệ (các box khác IoU < 0.2 bị gated ra INF_COST), nên Hungarian và greedy thường chọn cùng cặp; chỉ khác khi có nhiều ứng viên cạnh tranh cùng gate (hiếm).
- `dense` có đổi kết luận không: Không đổi. Ở dense, ReID + CMC vẫn là bậc tốt nhất (HOTA 0.3438), CMC vẫn là thành phần cải thiện mạnh nhất, chỉ số chung quy thấp hơn normal do cảnh đông hơn, che kín nhiều hơn.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): Doan du n_init cao, max_age trung bình giam IDSW vi track bi che ngan duoc du trong qua trinh khoi tao


## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike): swap_0gap = 42, gap_2_29 = 189, reentry_30plus = 125, while_turning = 210, lookalike = 38 (trung bình trên 4 seed tuning, cấu hình D reid-60, normal).

- Loại đổi ID nhiều nhất và giải thích: gap_2_29 (mất dấu ngắn, 189 lần) nhiều nhất. Giải thích: người bị che ngắn sau cột hoặc khi hai người cắt nhau, track bị bỏ trong vài khung rồi detector thấy lại nhưng đã gán ID khác hoặc track bị xoá vì max_age.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem. Nếu có 0 lần đổi ID, ghi số 0 và mô tả một tình huống có nguy cơ đổi ID trong trình xem: Xem trong results/diagnose_tuning_events.csv (ví dụ seed 753866 có nhiều sự kiện gap_2_29 và while_turning do robot quay liên tiếp).
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): Cần thông tin sâu (LiDAR/stereo) để phân biệt hai người cắt nhau ở cùng box ảnh, hoặc thông tin chuyển động tâm hình học 3D thay vì chỉ box ảnh 2D, giúp gán đúng ID khi IoU không phân biệt được.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`): Doan du them reid_memory 60 khung (6 s) giup lay lai ID nguoi ra khoi khung roi quay lai, giam IDSW trong reentry_30plus
- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`: Chỉ thử 1 lần: nhãn "reid-60", thay đổi {"reid_memory": 60}. HOTA tuning normal: C-chosen 0.409 → reid-60 0.446; dense: 0.350 → 0.379. Chọn reid-60 vì HOTA normal cải thiện rõ rệt và IDSW giảm (96.25 → 84.75), phù hợp giả thuyết re-entry.
- Thay đổi (nội dung tệp JSON): configs/D-reid.json = `{ "reid_memory": 60 }`

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| | C-chosen | 0.409 | 0.350 | 0.420 | 0.358 | 85.75 |
| | của bạn (nhãn đã `--final`) | 0.446 | 0.379 | 0.454 | 0.382 | 71.25 |

- Kết luận và cơ chế (kể cả khi không cải thiện): Cải thiện. reid_memory 60 khung (6 s) giúp lấy lại ID cũ khi người ra khỏi khung rồi quay lại (reentry_30plus), giảm IDSW eval normal từ 85.75 xuống 71.25 và nâng HOTA normal từ 0.420 lên 0.454. Cơ chế: track bị xoá nhưng đặc trưng EMA vẫn được lưu trong gallery 60 khung; khi detection mới khớp đặc trưng (1 - cos <= 0.15), tracker gán lại ID cũ thay vì sinh ID mới.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: Ở C, cấu hình n_init 1 · max_age 30 có MOTA tuning cao (0.6785) hơn n_init 3 · max_age 30 (0.6367), nhưng IDF1 tuning gần nhau (0.4378 vs 0.4355) và HOTA tuning n_init 1 (0.4094) chỉ hơi cao hơn (0.3951). MOTA cao hơn n_init 1 nhờ phát hiện sớm (DetA cao), trong khi IDF1/HOTA nhạy hơn với việc mỗi người giữ ID xuyên suốt (n_init nhỏ dễ sinh ID mới khi che ngắn). Hai metric không luôn cùng chiều vì MOTA chủ yếu đo phát hiện (IoU 0.5) còn IDF1/HOTA đo gán ID đúng xuyên suốt.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

Đã làm. Triết khai `reid_lookup(gallery, det_emb, max_dist=0.15)` trong `solution.py`: tìm phần tử gallery có `1 - cos` nhỏ nhất, trả `track_id` nếu `<= max_dist` ngược lại `None`. Kích hoạt bằng `Config(appearance=True, reid_memory=60)`. Kết quả thí nghiệm D trên eval normal: HOTA 0.454 (> C-chosen 0.420), IDF1 0.513 (> 0.451), IDSW 71.25 (< 85.75), xác nhận re-ID dài hạn giúp lấy lại ID khi người quay lại sau khi rời khung.
- Cấu hình chọn, FP và IDSW so với mặc định (eval): Cấu hình chọn n_init 1 · max_age 30 (trên cơ sở đã bật appearance + cmc): HOTA 0.420, IDF1 0.451, IDSW 85.75. Mặc định n_init 3 · max_age 30: HOTA 0.408, IDF1 0.454, IDSW 73.5. So với mặc định: HOTA tăng nhẹ (0.408 → 0.420) nhưng IDSW tăng (73.5 → 85.75), FP tăng (4.25 → 17.75).
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): n_init nhỏ (1) giúp track xác nhận nhanh, phát hiện sớm người mới vào khung, nhưng dễ sinh track rác từ FP detector và dễ nhầm ID khi hai người cắt nhau (IDSW tăng). max_age dài (30) giúp track sống qua che kín ngắn, nhưng giữ ID "ma" lâu sau khi người rời khung, tốn ID slot và dễ bị gán nhầm khi người quay lại ở vị trí khác.