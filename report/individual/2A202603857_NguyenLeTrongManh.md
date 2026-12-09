# Day 23 · Báo cáo · nhánh AV

- Họ tên: Nguyễn Lê Trọng Mạnh
- MSSV: `2A202603857`
- Nhánh chính: AV
- Nền tảng tái lập: `python 3.14.6 · numpy 2.4.6 · Windows AMD64` (`solution_sha`: `f7404dbc9004`; seed tuning `[117070, 790322, 139734, 651531]`, seed eval `[219141, 324671, 120202, 249632]`)
- Dùng AI thế nào (nếu có): Sử dụng trợ lý AI (Antigravity) để đọc hiểu kiến trúc repo/luật lab, hoàn thiện các hàm TODO 1–7 và bonus ORU trong `src/av/av_lab/solution.py`, chạy các lệnh thí nghiệm và chẩn đoán qua CLI `run_lab.py`, kiểm tra lại số liệu từ `results.json`/`results/*.csv` và rà soát trình bày báo cáo. Ngoài ra dùng Claude Code để rà soát `solution.py` và soạn khung báo cáo từ tệp kết quả. Dùng ChatGPT/Codex để gợi ý cách diễn đạt dự đoán B, C, đối chiếu nội dung báo cáo với kết quả đã lưu và rubric, làm rõ cách diễn giải metric, chụp và chèn ảnh minh chứng từ trình xem của seed tuning `651531`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `24 passed in 2.25s` (đạt 100% test của TODO 1–7 và cả 2 test của hàm bonus `oru_reupdate`).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): Khó nhất là kết hợp `mahalanobis_cost` (TODO 3) và `associate` (TODO 4) sao cho vừa đúng toán học vừa không mất cặp hợp lệ. Ở TODO 4, nếu gọi `linear_sum_assignment` trước rồi mới lọc các cặp có `cost > max_cost`, thuật toán có thể ghép một cặp vượt ngưỡng để đổi lấy tổng cost nhỏ hơn ở hàng khác và làm mất cặp hợp lệ (như ma trận `[[0.49, 0.51], [0, 0.49]]` với `max_cost = 0.5`); do đó phải thay mọi ô `> max_cost` bằng `INF_COST` *trước* khi giải Hungarian rồi mới bỏ các cặp vượt ngưỡng. Ở TODO 3, khi vector hoá giải hệ `S u = y` bằng `np.linalg.solve` trên NumPy 2.x, cần mở rộng `y` thành `(T, D, 2, 1)` (`y[..., None]`) để tránh sai lệch quy tắc broadcasting giữa 1-D và batched 2-D.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): Tôi đoán HOTA (normal, trung bình 4 seed) sẽ cao nhất quanh sigma_a = 2-4 m/s^2 và r_scale = 2, thay vì mặc định (sigma_a = 1, r_scale = 1). Vì nhiễu LiDAR thực tế khi có mưa và che khuất lớn hơn nhiễu danh định và xe máy lượn/xe buýt phanh có gia tốc đáng kể, cấu hình mặc định làm bộ lọc quá tự tin (NIS trung bình > 2.4) khiến cổng chi-bình phương 9.21 loại nhầm phép đo đúng; tăng vừa Q và R sẽ đưa NIS gần 2 và tăng HOTA, còn tăng quá lớn (sigma_a = 8, r_scale = 3) làm cổng quá rộng, dễ ghép nhầm clutter/xe bên cạnh nên HOTA giảm.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `σa 1 · σR×1` | 0.4429 | 0.4521 | 2.6025 |
| chọn | `σa 4 · σR×3` | 0.6202 | 0.6103 | 0.5373 |

*(Các số trong bảng lấy từ `results.json → A`, mật độ `normal`, trung bình 4 seed. Trên lưới 12 cấu hình tuning, `σa 4 · σR×3` được chọn tự động vì có HOTA tuning cao nhất `0.6202`, kèm `IDSW 6.50`, `FP 5.75`, `RMSE_pos 0.2637 m`; trên eval đạt `HOTA 0.6103`, `AssA 0.6495`, `IDF1 0.7317`, `MOTA 0.6055`, `IDSW 7.25`, `FP 4.75`, `RMSE_pos 0.2730 m`, so với mặc định `IDSW 60.25`, `FP 3.50`, `RMSE_pos 0.2385 m`.)*

- **Q và R được chọn thế nào & NIS trung bình của cấu hình chọn so với 2 (số chiều phép đo):**
  - `sigma_a` và `r_scale` được chọn bằng quét lưới 12 cấu hình (`sigma_a ∈ {1, 2, 4, 8} m/s² × r_scale ∈ {1, 2, 3}`) theo `HOTA` trung bình trên 4 seed tuning (`normal`), cho kết quả tối ưu tại `sigma_a = 4.0 m/s²`, `r_scale = 3.0` (tức phương sai `R` nhân `9×` so với danh định).
  - Ở cấu hình chọn `σa 4 · σR×3`, `NIS_mean = 0.5373` (eval, normal, trung bình 4 seed; `NIS_in95 = 0.8788`; trên tuning là `0.5142`), thấp hơn số chiều phép đo `dof = 2` tới `-1.4627` và nhỏ hơn nhiều ngưỡng dưới `0.8 × 2 = 1.6`, nên `nis_check` kết luận **`underconfident`** trên cả 4/4 seed eval (`results/A.csv`). Ngược lại, mặc định `σa 1 · σR×1` có `NIS_mean = 2.6025` (eval, normal, trung bình 4 seed; tuning `2.6883`) lớn hơn `1.2 × 2 = 2.4` nên là **`overconfident`** trên 4/4 seed.
  - **Ảnh hưởng của gate và việc ghép cặp lên NIS:** (1) *Gate cắt đuôi trên:* `NIS` chỉ được tính trên các cặp **đã qua cổng** (`d² ≤ 9.21` ở tầng 1 và `d² ≤ 5.99` ở tầng 2 ByteTrack), nên các mẫu nằm ở đuôi trên phân phối χ²(2) bị loại bỏ, kéo `NIS_mean` lý thuyết xuống khoảng `1.9` thay vì `2.0`. (2) *Ghép nhầm:* Khi một track bị ghép vào detection của vật khác hoặc clutter, sai lệch `y = z - Hx` lớn bất thường làm `NIS` vọt cao. (3) *Vì sao HOTA chọn cấu hình `underconfident`:* Cấu hình duy nhất đạt `consistent` trên cả 4/4 seed tuning là `σa 8 · σR×1` (`NIS_mean = 2.2675`), nhưng HOTA tuning chỉ đạt `0.5467` (IDSW `33.00`). Trong kịch bản mưa (`rain = 0.6`), xe máy lượn ngang và bị che một phần, nhiễu thực tế có đuôi nặng và không Gauss; tăng `r_scale = 3` và `sigma_a = 4` làm phình `S = H P Hᵀ + R`, qua đó nới rộng cổng Mahalanobis trong không gian mét để giữ track không bị loại nhầm khi có biến động đột ngột (IDSW eval giảm từ `60.25` xuống `7.25`), dù làm bộ lọc quá thận trọng ở các khung chạy đều.

- **So hai ô của lưới A có cùng tỉ lệ `q / r` (cùng tỉ lệ `σa / σR`):**
  - Xét cặp có cùng tỉ lệ `σa / σR = 1` (tức cùng tỉ lệ phương sai `q / r`) trên lưới tuning (`normal`, trung bình 4 seed):
    - `σa 1 · σR×1`: `HOTA 0.4429`, `IDSW 43.75`, `NIS_mean 2.6883` (`overconfident`).
    - `σa 2 · σR×2`: `HOTA 0.6015` (`+0.1586`), `IDSW 7.50` (`-36.25`), `NIS_mean 1.1102` (`underconfident`).
  - Các cặp cùng tỉ lệ khác cho xu hướng y hệt: tỉ lệ `2` (`σa 2 · σR×1` vs `σa 4 · σR×2`) có `HOTA 0.4855 → 0.6058` và `NIS_mean 2.5885 → 0.9268`; tỉ lệ `4` (`σa 4 · σR×1` vs `σa 8 · σR×2`) có `HOTA 0.5382 → 0.6082` và `NIS_mean 2.4238 → 0.8257`.
  - **Giải thích:** Trong bộ lọc Kalman đơn lẻ ở trạng thái ổn định (không có cổng), nhân đồng thời `Q` và `R` lên `k² = 4` lần giữ nguyên hệ số khuếch đại Kalman `K` nhưng làm ma trận hiệp phương sai innovation `S` tăng gấp `4` lần, khiến `NIS = yᵀ S⁻¹ y` giảm mạnh (giảm ~2.4–2.9× thay vì đúng 4× vì hiệp phương sai vận tốc khởi tạo `P₀[2:,2:] = 10² I` không nhân theo `k²`, và cổng rộng hơn giữ lại thêm các phép đo có sai lệch lớn hơn). Quan trọng hơn, trong tracker có **cổng cố định `d² ≤ 9.21`**, nhân `S` lên ~4× làm **bán kính chấp nhận trong không gian mét tăng khoảng ~2×**; nhờ đó `σa 2 · σR×2` tránh được việc loại nhầm phép đo khi xe lượn/che khuất, giảm IDSW từ `43.75` xuống `7.50` và tăng mạnh HOTA dù tỉ lệ `q / r` không hề đổi.

- **Dự đoán đúng hay sai, ở điểm nào, và vì sao?**
  - **Đúng** ở hai điểm cơ chế: (i) cấu hình mặc định `σa 1 · σR×1` quá tự tin (`NIS_mean = 2.6883` tuning / `2.6025` eval) khiến cổng 9.21 loại nhầm phép đo đúng và làm HOTA thấp nhất bảng; (ii) đẩy nhiễu lên quá lớn ở `σa 8 · σR×3` làm HOTA tuning giảm ngược lại từ `0.6202` xuống `0.5873` (`IDSW` tăng `6.50 → 10.50`, `FP` tăng `5.75 → 7.50`) do cổng quá rộng gây ghép nhầm.
  - **Sai** ở vị trí cực trị: tôi đoán HOTA cao nhất ở `r_scale = 2` (với NIS gần 2), nhưng thực tế HOTA chọn `σa 4 · σR×3` với `NIS_mean = 0.5373` (eval, `underconfident`). Nguyên nhân là HOTA nhạy mạnh với việc mất track/đứt chuỗi liên kết ở các khung cơ động và che khuất (giá trị `AssA` nhảy từ `0.4353` lên `0.6495`), nên lợi ích từ việc nới rộng cổng ở `r_scale = 3` lớn hơn chi phí nhỏ về độ mịn vị trí (`RMSE_pos` eval chỉ tăng `0.2385 → 0.2730 m`).

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): Tôi đoán trên thang B (eval, trung bình 4 seed, cả normal và dense), bước tăng HOTA nhiều nhất sẽ là thêm ByteTrack 2 tầng, vì xe máy ở xa và xe bị che một phần sau xe buýt/xe tải thường có điểm tin cậy dưới 0.5; ghép tầng 2 với cổng chặt 5.99 giữ lại được phép đo thật đó nên giảm FN và IDSW mà không mở track ma từ bụi nước. Mahalanobis sẽ nhỉnh hơn Euclid 2 m nhờ cổng co giãn theo độ bất định P khi vật bị mất dấu tạm thời. Hungarian dự đoán chỉ hơn greedy rất ít ở normal (có thể rõ hơn nhẹ ở dense) vì sau khi qua cổng phần lớn ma trận cost đã thưa, mỗi track chỉ còn 1 ứng viên trừ lúc hai xe máy chạy sát nhau.

*(Bảng dưới trích từ `results.json → B.eval_means`, trung bình 4 seed eval; dùng nhiễu chọn ở A là `sigma_a = 4.0`, `r_scale = 3.0`.)*

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.5377 | 0.6399 | 12.75 | 0.4688 |
| `Mahalanobis · greedy · 1 tầng` | 0.5573 | 0.6662 | 16.25 | 0.4943 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.5636 | 0.6692 | 12.25 | 0.5125 |
| `+ ByteTrack 2 tầng` | 0.6103 | 0.7317 | 7.25 | 0.5498 |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.5880 | 0.6998 | 8.25 | 0.5211 |

*(Bổ sung trên `eval dense`: `IDF1` tăng lần lượt `0.5592 → 0.5996 → 0.6161 → 0.6729` ở `+ ByteTrack 2 tầng` và `0.6288` ở `Euclid 2 m · Hungarian · 2 tầng`; `IDSW` lần lượt là `16.75 → 25.25 → 20.25 → 15.25` và `11.00`.)*

- **Bậc tăng HOTA nhiều nhất và cơ chế:** Trên `eval normal`, bậc tăng HOTA mạnh nhất là **`+ ByteTrack 2 tầng`** (so với `Mahalanobis · Hungarian · 1 tầng`): HOTA tăng **`+0.0467`** (`0.5636 → 0.6103`), `IDF1` tăng `+0.0625` (`0.6692 → 0.7317`), `DetA` tăng `+0.0655` (`0.5103 → 0.5758`), `AssA` tăng `+0.0257` (`0.6238 → 0.6495`), `FN` giảm mạnh từ `1344.00` xuống `1153.75` và `IDSW` giảm từ `12.25` xuống `7.25` (chỉ tăng nhẹ `FP` từ `1.50` lên `4.75`). Cơ chế: dưới trời mưa và che khuất một phần sau xe buýt/xe tải, nhiều phép đo LiDAR thật của xe máy hoặc vật ở xa có điểm tin cậy rơi vào `[0.1, 0.5)`. Tầng 1 bỏ qua toàn bộ nhóm này làm track mất cập nhật và đứt đoạn; tầng 2 của ByteTrack dùng chúng để duy trì các track `confirmed` còn sót với cổng chặt `5.99` (χ² 95%), trong khi không cho phép detection điểm thấp chưa ghép khởi tạo track mới nên ngăn bụi nước/clutter tạo track giả. Ngoài ra, ở cùng mức Hungarian + 2 tầng, Mahalanobis vẫn vượt `Euclid 2 m` tới `+0.0223` HOTA trên `eval normal` (`0.6103` vs `0.5880`) vì cổng Mahalanobis tự mở rộng theo hiệp phương sai `P` sau các khung mất dấu để bắt lại track đã coast.
- **Hungarian so với greedy:** Trên `eval normal` (Mahalanobis, 1 tầng), Hungarian chỉ tăng HOTA thêm **`+0.0063`** (`0.5573 → 0.5636`), `IDF1` tăng `+0.0030` (`0.6662 → 0.6692`), dù giúp giảm `IDSW` từ `16.25` xuống `12.25` (`-4.00`). Trên `tuning normal`, hai phương pháp thậm chí gần như trùng khớp (`0.5798` vs `0.5812`). Lý do chênh lệch nhỏ: sau khi qua cổng Mahalanobis (`gate = 9.21`), ma trận cost rất thưa — kiểm tra trên 4 seed tuning (`normal`) cho thấy **88.3%** hàng có ứng viên qua cổng chỉ có **đúng 1 ứng viên** (trung bình `1.121` ứng viên/hàng), chỉ `11.7%` hàng có từ 2 ứng viên trở lên. Khi phần lớn đồ thị gán tách thành các cặp độc lập 1–1, greedy và Hungarian cho cùng kết quả; Hungarian chỉ tạo lợi thế ở số ít khung hai xe máy đi sát nhau tạo xung đột 2×2.
- **`dense` có đổi kết luận không?** **Không đổi kết luận chính**: trên `eval dense`, `+ ByteTrack 2 tầng` vẫn là bậc tăng HOTA lớn nhất (`+0.0373`, từ `0.5125 → 0.5498`; `IDF1` tăng `+0.0568` lên `0.6729`; `IDSW` giảm từ `20.25` xuống `15.25`) và vẫn dẫn đầu toàn bảng. Tuy nhiên, ở `dense` (16 xe máy thay vì 10), **vai trò của Hungarian và Mahalanobis rõ nét hơn**: chênh lệch Hungarian so với greedy trên `eval dense` tăng gần gấp 3 lần (`+0.0182` HOTA, `0.4943 → 0.5125`, `IDSW` giảm `25.25 → 20.25`), và khoảng cách giữa Mahalanobis với Euclid 2 m ở mức 2 tầng tăng từ `+0.0223` (`normal`) lên `+0.0287` (`dense`, `0.5498` vs `0.5211`). Kết quả khớp hoàn toàn với dự đoán ban đầu.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): Tôi đoán trên lưới C (normal, trung bình 4 seed), cấu hình tốt nhất theo HOTA sẽ nằm ở n_init = 1 hoặc 3 và max_age = 10 (hoặc 40 nếu che khuất kéo dài 1-4 giây), trong khi n_init = 5 và max_age = 3 sẽ kém nhất. Vì n_init nhỏ (1) bỏ được độ trễ khởi tạo nên giảm FN và tăng Recall nhưng tăng FP từ biển báo/clutter điểm cao; n_init lớn (5) làm trễ xác nhận hoặc rơi mất xe máy đứt đoạn nên tăng FN và giảm HOTA. Với max_age = 3 (0.3 s), track bị xoá quá sớm mỗi lần mất phép đo ngắn nên IDSW tăng vọt; còn max_age = 40 (4 s) dù giúp nối qua che khuất dài sau xe buýt nhưng với sigma_a = 4 m/s^2 phương sai P phình rất lớn sau vài giây, dễ làm track sống sót cướp nhầm phép đo của xe khác và tạo IDSW mới.

- **Cấu hình chọn, FP và IDSW so với mặc định (eval, normal, trung bình 4 seed):**
  - Cấu hình chọn trên tuning là **`n_init 1 · max_age 10`** (`{'sigma_a': 4.0, 'r_scale': 3.0, 'n_init': 1, 'max_age': 10}`), đạt `HOTA tuning 0.6439` (so với mặc định `n_init 3 · max_age 10`: `0.6202`).
  - Trên **`eval` (`normal`, trung bình 4 seed)**:
    - Mặc định `n_init 3 · max_age 10`: `HOTA 0.6103`, `AssA 0.6495`, `IDF1 0.7317`, `MOTA 0.6055`, `FN 1153.75`, **`FP 4.75`**, **`IDSW 7.25`**.
    - Chọn `n_init 1 · max_age 10`: `HOTA 0.6302` (`+0.0199`), `AssA 0.6571` (`+0.0076`), `IDF1 0.7477` (`+0.0160`), `MOTA 0.6341` (`+0.0286`), `FN 1045.25` (`-108.50`), nhưng **`FP` tăng gần 5 lần lên `23.50` (`+18.75`)** và **`IDSW` tăng nhẹ lên `10.00` (`+2.75`)** (dù trên tuning `IDSW` giảm `6.50 → 5.75`).
- **Đánh đổi thấy trên lưới C (tuning, normal, trung bình 4 seed):**
  - **`n_init` nhỏ (`1` vs `3` vs `5`, giữ `max_age = 10`):** xác nhận track ngay ở khung đầu tiên giúp giảm `FN` mạnh (`1062.50 → 937.50 → 868.00`), đẩy `DetA` (`0.5779 → 0.6249 → 0.6459`) và `HOTA` (`0.5900 → 0.6202 → 0.6439`) lên cao nhất; nhưng đánh đổi bằng **`FP` tăng từ `5.00` (n_init 5) / `5.75` (n_init 3) lên `28.00` (n_init 1)** do các phép đo điểm cao đơn lẻ từ biển báo bên đường (`score ≥ new_thresh = 0.6`) không còn bị bộ lọc `3` khung liên tiếp loại bỏ. Ngược lại, `n_init = 5` giữ `FP` rất thấp (`0.00` ở `max_age = 3`, `5.00` ở `max_age = 10`) nhưng gây trễ khởi tạo 0.5 s và bỏ lỡ xe máy đứt đoạn, khiến `HOTA` thấp nhất lưới (`0.5467` ở `n_init 5 · max_age 3`).
  - **`max_age` ngắn (`3` = 0.3 s) vs vừa (`10` = 1.0 s) vs dài (`40` = 4.0 s):**
    - `max_age = 3` xoá track quá sớm ngay khi mất phép đo 0.4 s nên `IDSW` tăng vọt (`5.75 → 18.00` ở `n_init = 1`; `6.50 → 12.25` ở `n_init = 3`) và `HOTA` sụt sâu (`0.6439 → 0.5723`).
    - `max_age = 40` **làm xấu cả HOTA, IDSW lẫn FP trên cả 3 giá trị `n_init`** (ở `n_init = 1`: `HOTA 0.6439 → 0.6348`, `IDSW 5.75 → 12.25`, `FP 28.00 → 44.50`; ở `n_init = 3`: `HOTA 0.6202 → 0.6120`, `IDSW 6.50 → 10.75`, `FP 5.75 → 22.25`). Cơ chế: với `sigma_a = 4.0 m/s²`, track sống quá lâu mà không có phép đo sẽ có hiệp phương sai `P` phình rất lớn; cổng Mahalanobis mở rộng khiến track "bóng ma" cướp nhầm phép đo của xe khác (tăng `IDSW`) và bám nhầm vào bụi nước/clutter điểm thấp ở tầng 2 ByteTrack (làm reset `time_since_update = 0` và phát ra `FP`).
  - Đối chiếu dự đoán: Khớp chính xác cả cấu hình tốt nhất (`n_init = 1, max_age = 10`), kém nhất (`n_init = 5, max_age = 3`), và mọi cơ chế đánh đổi đã nêu trước.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (từ `results/diagnose_tuning.csv`, lần chạy cuối cho cấu hình D `oru` (tuning), `normal`, 4 seed và dòng tổng; cấu hình này chỉ khác C-chosen ở `oru=True`):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 117070 | 7 | 1 | 3 | 3 | 6 | 1 | 3 | 0 | 410 |
| 790322 | 5 | 1 | 2 | 2 | 5 | 0 | 2 | 2 | 295 |
| 139734 | 2 | 0 | 0 | 2 | 1 | 1 | 1 | 0 | 417 |
| 651531 | 12 | 3 | 4 | 5 | 11 | 1 | 8 | 5 | 522 |
| **Tổng (4 seed)** | **26** | **5** | **9** | **12** | **23** | **3** | **14** | **7** | **1644** |

- **Loại đổi ID nhiều nhất và giải thích:**
  - Theo khoảng mất dấu: **`gap_11plus` chiếm nhiều nhất (`12/26 = 46.2%`)**, tiếp theo là `gap_2_10` (`9/26 = 34.6%`) và `swap_0gap` (`5/26 = 19.2%`). Vì `max_age = 10` bước (`1.0 s`), mọi trường hợp xe mất dấu `≥ 11` khung (trong `results/diagnose_tuning_events.csv` kéo dài từ `19` tới `254` bước, tức `1.9–25.4 s`) đều khiến track cũ đã bị xoá trước khi xe tái xuất, buộc tracker sinh track ID mới.
  - Theo loại vật và cờ ngữ cảnh: **`bike` chiếm tới `23/26` (`88.5%`)**, trong đó cờ **`pair_bikes` đi kèm nhiều nhất (`14/26 = 53.8%`)** và **`after_occlusion` chiếm `7/26` (`26.9%`)**. Xe máy nhỏ, dễ bị xe buýt/xe tải che khuất và thường lượn sát nhau; riêng cặp xe máy song song cách nhau chỉ `1.0–1.2 m` (nhỏ hơn bán kính cổng Mahalanobis khi `r_scale = 3, sigma_a = 4`) nên rất dễ hoán đổi ID khi mất vài khung phép đo hoặc khi giảm tốc/vượt nhau.
- **Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) lấy từ `results/diagnose_tuning_events.csv` và xem trong trình xem 3D (`results/view_tuning3_normal.html`):**
  - **Seed `651531`, `t = 12.1 s`, `actor 17` (`bike`, `pair_bike=True`, `after_occlusion=True`): ID cũ `4` → ID mới `7` (`gap_steps = 3`)**, mở đầu cho chuỗi hoán đổi qua lại liên tiếp trên cùng `actor 17` tại `t = 12.7 s` (`7 → 4`, `gap_steps = 3`) và `t = 13.3 s` (`4 → 7`, `gap_steps = 6`), cũng như trên xe máy song song `actor 18` tại `t = 13.7 s` (`7 → 10`, `gap_steps = 5`).
  - Quan sát trong trình xem 3D (`results/view_tuning3_normal.html`, tương ứng `--index 3`) giai đoạn `t = 11.8–13.7 s`: xe buýt `actor 1` đã dừng hẳn ở làn phải tại `(104.7 m, -3.5 m)`; cặp xe máy `actor 17` (`y = -1.6 m`) và `actor 18` (`y = -2.7 m`) đi song song chỉ cách nhau `1.1 m` theo phương ngang, cùng phanh gấp từ `6.6 m/s` (`t = 12.1 s`) xuống `3.7 m/s` (`t = 12.7 s`) và `2.0 m/s` (`t = 13.3 s`) ngay phía sau đuôi xe buýt trong tình trạng `actor 17` bị che khuất `occ = 0.55`. Do hai xe ở quá sát nhau, mô hình vận tốc không đổi (CV) dự đoán trượt về phía trước khi phanh gấp và thiếu phép đo `3–6` bước, vùng cổng Mahalanobis của hai track `4` và `7` chồng lên nhau làm tracker tráo ID giữa hai xe máy liên tục. (Ngoài ra, trên `results/view_tuning0_normal.html`, seed `117070`, `t = 36.5 s`, `actor 17` đổi từ ID `9 → 17` sau `gap_steps = 227` minh hoạ rõ nhóm `gap_11plus`.)
Ảnh minh chứng được chụp từ `src/av/results/view_tuning3_normal.html`, cấu hình chọn ở C, seed tuning `651531`, mật độ `normal`. Đối tượng được chọn là `actor 17`, thuộc nhóm `bike` trong bảng chẩn đoán. Trình xem dùng nhãn hiển thị `Car 17` cho đối tượng này. Ô thông tin góc trái cho biết track đang ghép, thanh thời gian cho biết thời điểm.

![Actor 17 ở 12.1 giây, được ghép với track 7](images/651531-actor17-12-1s.png)

*Ở `t = 12.1 s`, actor 17 được ghép với track `#7`. Sự kiện trong `diagnose_tuning_events.csv` ghi nhận đổi ID `4 → 7`, cách lần ghép trước `3` bước, với `pair_bike=True` và `after_occlusion=True`.*

![Actor 17 ở 12.7 giây, được ghép lại với track 4](images/651531-actor17-12-7s.png)

*Ở `t = 12.7 s`, cùng actor 17 được ghép với track `#4`. Bảng sự kiện ghi nhận đổi ID `7 → 4`, cách lần ghép trước `3` bước. Hai ảnh cho thấy danh tính gắn với cùng xe thay đổi trong lúc cặp xe máy chạy sát nhau phía sau xe buýt.*

- **Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt):**
  1. *Đặc trưng ngoại hình / hình học cụm điểm 3D (Re-ID từ camera hoặc kích thước hộp L×W×H và mật độ điểm LiDAR):* hiện tracker chỉ nhận tâm 2D `[px, py]` hoàn toàn vô danh; có đặc trưng ngoại hình/hình học giúp phân biệt hai xe máy song song khi cổng vị trí chồng nhau và tái nhận dạng xe xuất hiện lại sau che khuất dài `> 1 s` (`gap_11plus`).
  2. *Phép đo vận tốc trực tiếp (Radar Doppler) hoặc mô hình chuyển động đa chế độ (IMM / Constant Acceleration):* giúp phát hiện ngay trạng thái phanh gấp sau xe buýt thay vì dự đoán thẳng với vận tốc cũ theo CV, giảm sai số dự đoán giữa hai xe đi sát nhau.
  3. *Bản đồ che khuất (occlusion / ray-casting awareness):* nhận biết một track biến mất vì đi vào bóng khuất sau xe buýt dừng để đóng băng hoặc giữ track lâu hơn trong vùng khuất mà không mở rộng cổng bừa bãi cướp phép đo của vật ở ngoài vùng khuất.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép nguyên văn `predictions.D.text` trong `results.json`): Giả thuyết: Bật oru=True (OC-SORT observation-centric re-update) so với cấu hình chọn ở C (max_age=10, sigma_a=4, r_scale=3, n_init=1) sẽ chỉ thay đổi HOTA rất nhỏ hoặc hơi giảm nhẹ (trung bình 4 seed, cả normal và dense), chứ không cải thiện mạnh IDSW hay HOTA. Cơ chế: phân tích diagnose trên tuning cho thấy 50% số lần đổi ID (12/24) có gap >= 11 bước vượt quá max_age=10 nên track đã bị xoá trước khi tái xuất và ORU không bao giờ chạy; còn trong các lần tái ghép thực tế kích hoạt ORU (gap >= 2), 88.8% có gap <= 3 bước (0.2-0.3 s, trung vị 2 bước) nên bộ lọc KF chưa trôi vận tốc đáng kể, trong khi cập nhật lặp bằng phép đo ảo nội suy tuyến tính với cùng R có thể làm co phương sai P quá mức và nhạy với nhiễu đo ở hai đầu mút.
- **Các lần thử trên tuning và lý do chọn nhãn `--final`:**
  - Lần thử `oru` (`configs/D-oru.json`, thay đổi duy nhất `oru: true` so với `C-chosen`): đạt `HOTA tuning normal 0.6432` (so với `C-chosen` `0.6439`, `-0.0007`), `HOTA tuning dense 0.5691` (so với `C-chosen` `0.5715`, `-0.0024`), `IDSW tuning normal 5.75` (không đổi), `IDSW tuning dense 12.75` (so với `11.75`), `NIS_mean` tăng từ `0.5013 → 0.5240` (`normal`) và `0.5847 → 0.6010` (`dense`).
  - Chọn nhãn `oru` chạy `D --final` một lần trên `eval` để kiểm chứng trọn vẹn giả thuyết ORU (đúng một thay đổi chính) và hoàn thiện đánh giá Bonus ORU trên cả `normal` và `dense`.
- **Thay đổi (nội dung tệp `src/av/configs/D-oru.json`):**

```json
{
  "oru": true
}
```

*(Bảng dưới trích từ `results.json → D.final.means`, trung bình 4 seed.)*

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.6439 | 0.5715 | 0.6302 | 0.5768 | 10.00 |
| của bạn (`oru`) | 0.6432 | 0.5691 | 0.6247 | 0.5696 | 10.25 |

*(Các chỉ số eval bổ sung: ở `eval normal`, `AssA` giảm `0.6571 → 0.6430`, `IDF1` giảm `0.7477 → 0.7389`, `MOTA` gần như không đổi `0.6341 → 0.6336`, `NIS_mean` tăng `0.5068 → 0.5268`; ở `eval dense`, `AssA` giảm `0.6005 → 0.5871`, `IDF1` giảm `0.7016 → 0.6937`, `IDSW` tăng `18.75 → 22.25`, `FP` giảm `32.00 → 27.75`, `NIS_mean` tăng `0.6142 → 0.6390`.)*

- **Kết luận và cơ chế (trung thực, không cải thiện):**
  - Bật `oru=True` **không cải thiện mà làm giảm nhẹ HOTA và tăng IDSW** trên cả `eval normal` (`HOTA 0.6302 → 0.6247`, `-0.0055`; `IDSW 10.00 → 10.25`) lẫn `eval dense` (`HOTA 0.5768 → 0.5696`, `-0.0072`; `IDSW 18.75 → 22.25`), đúng với giả thuyết đặt ra trước khi chạy.
  - **Ba cơ chế định lượng từ phân tích độ dài quãng mất dấu trên 4 seed tuning (`normal`):**
    1. *Phần lớn quãng kích hoạt ORU quá ngắn để KF kịp trôi:* Trong `8082` lần cập nhật track trên 4 seed tuning (`normal`), có `1935` lần (`23.9%`) có `gap ≥ 2` kích hoạt ORU, nhưng **70.5% (`1364/1935`) là `gap = 2`** (chỉ mất đúng 1 khung = `0.1 s`), **88.8% (`1719/1935`) có `gap ≤ 3`** (trung vị `2.0` bước, trung bình `2.51` bước), và chỉ **`2.4%` (`46/1935`) có `gap ≥ 6`** (`6..11` bước). Sau `0.2–0.3 s` dự đoán mù, vận tốc của KF hầu như chưa trôi đáng kể.
    2. *Các quãng che khuất dài thực sự lại vượt `max_age = 10`:* Từ `results/diagnose_tuning_events.csv`, đúng `46.2%` (`12/26`) số lần đổi ID nằm ở `gap_11plus` (`19–254` bước = `1.9–25.4 s`; quãng che khuất hoàn toàn `occ ≥ 0.75` trong vùng chấm ở 4 seed tuning dài tới `102` bước = `10.2 s`). Vì `max_age = 10` đã xoá track sau `1.0 s`, ở những quãng bị che đủ dài để ORU phát huy tác dụng thì track đã chết trước khi tái xuất.
    3. *Cập nhật ảo lặp lại làm co hiệp phương sai `P` nhân tạo và nhạy nhiễu đo:* ORU chạy lại `gap` bước cập nhật với các điểm nội suy tuyến tính `z_i` dùng cùng ma trận `R` như thể đó là `gap` phép đo độc lập mới. Hậu quả là hiệp phương sai `P` bị thu hẹp giả tạo — thể hiện trực tiếp qua việc **`NIS_mean` tăng nhất quán trên cả 4 tổ hợp split × density** (`0.5013 → 0.5240` tuning normal, `0.5847 → 0.6010` tuning dense, `0.5068 → 0.5268` eval normal, `0.6142 → 0.6390` eval dense). Với `gap = 2–3`, ước lượng vận tốc bị kéo theo sai phân hai đầu mút nhiễu `(z_new − z_last) / (gap · dt)` trong khi cổng Mahalanobis ở các khung kế tiếp bị thu hẹp lại, làm tăng xác suất đứt/hoán đổi ID đặc biệt khi mật độ xe máy dày (`eval dense`: `IDSW 18.75 → 22.25`). Do đó, trong kịch bản AV với `max_age = 10` và nhiễu LiDAR mưa lớn này, **không nên bật ORU** mà giữ cấu hình `C-chosen`.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao:

Các số dưới đây lấy từ `B.eval_means` và `C.tuning_means` trong `results.json`. Runner tính metric riêng trên từng seed rồi lấy trung bình 4 seed. Với mỗi seed, `MOTA = 1 − (FN + FP + IDSW) / GT`, còn `IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)` dùng phép gán danh tính 1–1 trên toàn chuỗi. HOTA cân bằng phát hiện và liên kết bằng `sqrt(DetA_alpha × AssA_alpha)` tại từng ngưỡng, sau đó lấy trung bình 19 ngưỡng từ `0.05` đến `0.95`.

1. **Trên tập `eval` (Thí nghiệm B, `dense`, trung bình 4 seed):** So sánh `Euclid 2 m · Hungarian · 2 tầng (dense)` với `+ ByteTrack 2 tầng (dense)` (dùng Mahalanobis):
   - **`MOTA` gần như không khác biệt** (`0.5348` vs `0.5407`, chỉ chênh `+0.0059`), thậm chí Euclid còn có **`IDSW` thấp hơn rõ rệt (`11.00` vs `15.25`)** và `FP` thấp hơn (`4.75` vs `5.50`). Nếu chỉ nhìn `MOTA` và `IDSW`, rất dễ kết luận hai cấu hình tương đương hoặc Euclid giữ ID tốt hơn.
   - Ngược lại, **`IDF1` và `HOTA` cho thấy Mahalanobis vượt trội rõ rệt**: `IDF1` đạt `0.6729` so với `0.6288` (`+0.0441`), `HOTA` đạt `0.5498` so với `0.5211` (`+0.0287`), và thành phần liên kết `AssA` đạt `0.5908` so với `0.5369` (`+0.0539`).
   - **Vì sao?** `MOTA = 1 − (FN + FP + IDSW) / GT` chịu ảnh hưởng lớn nhất từ `FN` (`1738.00–1767.25` trên `GT = 3860.50`, lớn hơn `IDSW` trên 100 lần). Euclid có `IDSW` thấp hơn nhưng `IDTP` cũng thấp hơn (`1895.50` so với `2030.25`), cho thấy ít khung giữ đúng danh tính theo phép gán toàn chuỗi hơn. Một cơ chế phù hợp là cổng Euclid 2 m cố định bỏ lỡ phép đo khi track chỉ dự đoán qua quãng mất dấu, trong khi cổng Mahalanobis mở theo độ bất định. Vì `IDF1` ghép 1–1 toàn cục cả quỹ đạo và `AssA` đo mức liên kết nhất quán theo thời gian, hai metric này nhạy với độ dài phần quỹ đạo mang sai danh tính. Chỉ đếm `IDSW` chưa thể hiện đầy đủ thiệt hại đó.

2. **Minh hoạ đảo chiều trực tiếp trên `tuning` (Thí nghiệm C, `normal`, trung bình 4 seed):** Giữa `n_init 1 · max_age 3` và `n_init 5 · max_age 10`, **`MOTA` của `n_init 1 · max_age 3` cao hơn `+0.0298`** (`0.6319` so với `0.6021`), nhưng **`IDF1` (`0.6363` so với `0.7076`, `-0.0713`) và `HOTA` (`0.5723` so với `0.5900`, `-0.0177`) đều thấp hơn**. Xác nhận sớm giúp giảm `FN` từ `1062.50` xuống `972.75`, đủ bù mức tăng `FP` từ `5.00` lên `19.25` và `IDSW` từ `5.50` lên `18.00` trong MOTA. Tuy nhiên, xoá track sớm ở `max_age = 3` làm giảm độ liên tục danh tính, phù hợp với `AssA` giảm từ `0.6049` xuống `0.5372`. Nếu dùng `GT` trung bình để ước lượng quy mô tác động, phần tăng IDSW tương ứng khoảng `(18.00 − 5.50) / 2664 = 0.0047` MOTA. Đây là phép ước lượng, vì metric báo cáo là trung bình các tỉ số tính riêng trên từng seed.

## 8. Bonus (không bắt buộc) · ORU (`oru_reupdate`)

- **Kiểm thử hàm:** Đã hoàn thiện `oru_reupdate` trong `src/av/av_lab/solution.py` (quay về `(x_last, P_last)`, chạy lại `gap` bước `kf_predict` + `kf_update` với phép đo ảo nội suy tuyến tính `z_i = z_last + (z_new - z_last) * i / gap` cho `i = 1..gap`). Cả hai bài test `test_bonus_oru_follows_virtual_trajectory` và `test_bonus_oru_fixed_values` đều qua (`python -m pytest -q tests` báo `24 passed in 2.25s`, không có test bị skip).
- **Thực nghiệm và kết luận trong D:** Đã bật `oru=True` trong thí nghiệm D (`src/av/configs/D-oru.json`, nhãn `oru`), đo đầy đủ trên cả `tuning` và `eval`, ở cả mật độ `normal` và `dense` (xem bảng và phân tích chi tiết ở Mục 6). Kết quả cho thấy `oru=True` không cải thiện (`HOTA eval normal: 0.6302 → 0.6247`, `HOTA eval dense: 0.5768 → 0.5696`, `IDSW eval dense: 18.75 → 22.25`), do (i) độ dài quãng mất dấu thực tế khi ORU kích hoạt rất ngắn (trung vị `2.0` bước, `88.8% ≤ 3` bước trên 4 seed tuning), (ii) các quãng che khuất dài thực sự (`gap_11plus`, chiếm 46% số lần đổi ID và tới `102` bước che khuất toàn phần) đều vượt `max_age = 10` nên track đã bị xoá trước khi ORU kịp chạy, và (iii) các phép đo ảo làm co phương sai `P` quá mức (đẩy `NIS_mean` tăng nhất quán ở mọi điều kiện) đồng thời khuếch đại nhiễu vị trí thành nhiễu vận tốc ở các quãng 2–3 bước.
