# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên: Nguyễn Mạnh Tưởng
- MSSV: 2A202603646
- Repo: https://github.com/manhtuongqt/K5-L3-DAY26-NguyenManhTuong-2A202603646-VLMVLA-ROBOT

Số đo lấy từ `src/robot/results.json` và `src/robot/results/*.csv` (`--mssv 2A202603646`). Mọi kết quả là mô phỏng: 2D bằng numpy và tay Franka Panda trong MuJoCo. Mỗi thí nghiệm chạy đúng một lần (`attempt = 1` ở mọi phần, xem `results/runs.csv`). Không chạy lại phần nào sau khi đã xem số eval. Bốn dự đoán được ghi bằng `run_all.py predict` trước lần chạy đầu của thí nghiệm tương ứng. Chúng được viết từ việc đọc `world.py` và `arm_bridge.py`, trước khi có bất kỳ lần chạy nào.

Quy ước: "tới đích" ở TN C là "nhấc được khối" (`lifted`). `takeover/lần` là số chu kỳ do người cầm lái trung bình mỗi lượt. Mọi lượt 2D đều có tỉ lệ lỗi 0,3. Khoảng hở `min_clearance` tính bằng đơn vị không gian làm việc ở 2D, bằng mét ở tay máy. T0–T4 và E0–E4 là 5 seed tuning và 5 seed eval, theo thứ tự trong `results.json` (`seeds`).

Ngoài bốn thí nghiệm chính, tôi chạy hai **thí nghiệm thêm** để giải thích kết quả. Chúng dùng các seed khác với 10 seed tuning/eval và không được dùng để chọn cấu hình. Hai script nằm ngoài commit nộp, theo `RULES.md`:

- `python extras_local/extra_2d.py --seeds 40` quét lại lưới τ và biên trên 40 seed 2D (100–139). Script cũng in bán kính thật và bán kính nhận thức của vật cản ở 5 seed eval, kèm nhật ký từng chu kỳ.
- `python extras_local/arm_diag.py --student-tuning --settings no_guard,point_guard,body_guard` chạy 3 thiết kế guard trên 20 seed tay máy (1–20) và đếm lý do guard từ chối. Script cũng đo bán kính và tâm cột nhận thức trên 5 seed tuning của tôi.

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Guard bật (margin 0,025), lỗi 0,3. Nhiễu mẫu sạch cho u khoảng 0,01, lỗi drift/spread cho u > 0,1, spike/stale không làm K mẫu bất đồng. Dự đoán trên tuning: τ = ∞ có 1–2/5 va chạm vì drift lọt qua guard (guard chỉ thấy cột nhận thức nhỏ hơn thật); τ 0,05 và 0,02 bắt drift nên va chạm về 0–1/5, takeover/lần tăng từ khoảng 0,5 lên khoảng 1,5; τ 0,01 nằm ngang mức nhiễu sạch nên takeover/lần tăng vọt (> 3) mà không giảm thêm va chạm. choose sẽ chọn 0,05 hoặc 0,02. | Tuning: τ = ∞, 0,05 và 0,02 đều cho 5/5 tới đích, 0/5 va chạm, 0,6 takeover/lần; τ 0,01 cho 5/5, 0/5, 1,0. `choose` chọn τ 0,02. Eval (τ 0,02): 4/5 tới đích, 1/5 va chạm. | Đúng: mức u và `choose` = 0,02. Sai: τ = ∞ không va chạm trên tuning, takeover/lần không tăng khi hạ τ từ ∞ xuống 0,02 (giữ 0,6), τ 0,01 chỉ 1,0 chứ không > 3. | Mỗi lượt chỉ có khoảng 2 chunk (`n_chunks` trung bình 2), nên lỗi 0,3 cho khoảng 0,6 chu kỳ lỗi/lượt, khớp 0,6 takeover. Trên tuning, mọi chunk lỗi đều bị chặn ở mọi τ (lỗi lọt 0). Khi τ tắt, guard bắt hết chúng: `trig_guard` 0,6 ở τ = ∞, còn ở τ 0,02 là 0,4 do bất định + 0,2 do guard. Hạ τ chỉ đổi cổng nào bắt trước, tổng takeover không đổi. Ở τ 0,01, u của chunk sạch nằm khoảng 0,008–0,011 (nhật ký eval), nên khoảng một nửa số chu kỳ vượt ngưỡng. Cơ chế này đúng, nhưng tôi ước số chunk/lượt quá cao. Va chạm eval là lỗi nhận thức hệ thống, cả hai cổng đều không thấy (mục 1). |
| B | Tắt bất định (τ = ∞), chỉ guard. Bán kính cột nhận thức chỉ bằng 0,35–0,8 lần thật và tâm lệch khoảng 1,2 cm, kế hoạch của policy lại co bán kính thêm 30 %, nên margin 0 và 0,025 để lọt va chạm (2–3/5 tuning). Margin 0,05 bù được phần bán kính bị thiếu: va chạm về 0–1/5 nhưng takeover/lần tăng lên khoảng 2 vì chunk đi sát cột bị từ chối. Margin 0,08 không giảm thêm va chạm, chỉ thêm takeover. choose chọn 0,05. Guard một mình vẫn để drift không hướng vào cột chạy (lỗi lọt > 0). | Tuning: mọi biên đều 5/5, 0/5 va chạm. Takeover/lần lần lượt 0,4 · 0,6 · 1,2 · 1,6 cho biên 0 · 0,025 · 0,05 · 0,08. `choose` chọn biên 0. Eval (biên 0): 3/5 tới đích, 2/5 va chạm, lỗi lọt 0,2/lượt. | Sai trên tuning: không có va chạm nên `choose` chọn biên 0, không phải 0,05. Đúng về cơ chế: takeover tăng đều theo biên. Biên nhỏ va chạm thật trên eval (2/5). Thí nghiệm thêm 40 seed cho va chạm 10/40 · 10/40 · 1/40 · 0/40. | 5 seed tuning của tôi "dễ": không seed nào có chunk sát vật cản thật. Vì vậy quy tắc `choose` (tới đích, rồi va chạm, rồi ít takeover) chọn biên rẻ nhất. Trên eval, hai seed lộ ra đúng hai cơ chế tôi đoán: bán kính nhận thức bị thiếu (seed E0, tỉ lệ 0,35) và drift lọt guard (seed E2). |
| C | Tay Panda, cột thật 3 cm, depth đo 4,2 cm. no_guard: spike và drift chạy, va chạm cột 1–2/5, nhấc được 2–3/5. point_guard (bán kính 4,2 + biên 2,5 = 6,7 cm quanh tâm) vẫn để bàn tay chạm cột vì thân tay cần khoảng 3 + 5 = 8 cm: còn 1/5 va chạm. body_guard (11,7 cm) về 0 va chạm nhưng drift không sát cột vẫn chạy làm trượt khối. body_guard_tau tốt nhất: 5/5 nhấc, 0 va chạm, takeover/lần khoảng 3. C2 khối dời 4 cm: replan nhấc 4–5/5, resume gắp vào chỗ cũ nên 0–1/5. | Tuning: `no_guard` 0/5 nhấc, 2/5 va chạm. `point_guard` 2/5, 0/5. `body_guard` 2/5, 0/5. `body_guard_tau` 5/5, 0/5, 15,4 takeover/lần. Chọn `body_guard_tau`, eval 5/5 nhấc, 0/5 va chạm. C2 eval: `replan` 5/5, `resume` 0/5. | Đúng: `no_guard` va chạm 2/5, `body_guard` 0 va chạm mà vẫn rơi khối, `body_guard_tau` được chọn với 5/5, C2. Sai: `no_guard` nhấc 0/5 (không phải 2–3/5), `point_guard` không va chạm trên tuning, takeover/lần 15,4 chứ không phải 3. | Một lượt tay máy có 38 chu kỳ chứ không phải khoảng 10. Lỗi 0,3 cho khoảng 11 chu kỳ lỗi/lượt. Thiếu guard thì 10,2 chunk lỗi/lượt được chạy, nên không lượt nào nhấc được. Bán kính cột tôi lấy theo README (4,2 cm). Bán kính đo trên seed của tôi là 3,07–4,66 cm, và tâm lệch 1,5–3,1 cm. Thí nghiệm thêm 20 seed cho thấy guard điểm thua thật: 4/20 va chạm so với 1/20 (mục 2). |
| E | τ 0,02, margin 0,05, đích dời 0,15 trong takeover đầu. replan: quan sát lại nên tới đích 5/5, takeover/lần gần bằng đối chứng không dời (khoảng 1–2), chỉ tốn thêm 2 bước giữ yên mỗi lần trả quyền. resume: policy chạy về đích cũ rồi đứng yên ở đó, chunk gần 0 nên drift/spike không làm u vượt τ; chỉ thoát khi có lỗi stale hay takeover khác đưa expert tới đích mới. Vì vậy resume có takeover/lần cao hơn replan (thêm khoảng 1), số bước/lượt tăng mạnh và có thể timeout 1–2/5. | Eval, đích dời: `replan` 5/5, 1,6 takeover/lần, 21,2 bước. `resume` 5/5, 1,8 takeover/lần, 33,6 bước, lỗi lọt 0,8/lượt. Đối chứng không dời (`replan`): 5/5, 1,4, 17,2 bước. Tuning: `resume` 1,8 so với `replan` 1,4 takeover/lần, 52,8 so với 22,8 bước. | Đúng hướng: `replan` gần đối chứng (+0,2 takeover/lần), `resume` tốn thêm takeover và bước. Sai về độ lớn: chỉ thêm 0,2 (eval) và 0,4 (tuning) takeover/lần, không phải 1, và không có timeout khi operator là expert. | Expert biết đích thật nên một chunk takeover (8 × 0,06 = 0,48) đủ phủ 0,15 tới đích mới. Thường chỉ cần một takeover nữa là xong, vì vậy takeover/lần tăng ít mà số bước tăng nhiều. Timeout chỉ xuất hiện với operator có lỗi (bonus: `resume` + surrogate trên tuning, 4/5 tới đích, 1 timeout). |

## 1. Độ bất định và biên guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A | 5/5 · 0/5 · 0,6 | 5/5 · 0/5 · 0,6 | 5/5 · 0/5 · 0,6 | 5/5 · 0/5 · 1,0 |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B | 5/5 · 0/5 · 0,4 | 5/5 · 0/5 · 0,6 | 5/5 · 0/5 · 1,2 | 5/5 · 0/5 · 1,6 |

Ở TN A (guard bật, biên 0,025), lý do takeover trên tuning tính theo bất định/guard là 0/0,6 (τ = ∞), 0,2/0,4 (0,05), 0,4/0,2 (0,02) và 1,0/0 (0,01). Ở TN B (τ = ∞), `min_clearance` nhỏ nhất trên tuning tăng theo biên: 0,016 · 0,019 · 0,033 · 0,049.

- τ được chọn: 0,02. Trên 5 seed eval: tới đích 4/5, va chạm 1/5, takeover/lần 0,6, `min_clearance` nhỏ nhất −0,0006 m.
- Biên được chọn: 0 (TN B, τ = ∞). Trên 5 seed eval: tới đích 3/5, va chạm 2/5, takeover/lần 0,4, `min_clearance` nhỏ nhất −0,020.
- Đánh đổi va chạm ↔ takeover: trên 5 seed tuning không có gì để đổi. TN A giữ 0/5 va chạm ở mọi τ, nên hạ τ từ 0,02 xuống 0,01 chỉ thêm 0,4 takeover/lần. TN B cũng giữ 0/5 va chạm, nên tăng biên từ 0 lên 0,08 thêm 1,2 takeover/lần mà không giảm va chạm. Thí nghiệm thêm trên 40 seed (cùng lỗi 0,3) cho thấy cái giá thật:
  - TN A (biên 0,025), từ τ = ∞ xuống τ 0,01: va chạm giảm từ 10/40 xuống 5/40, takeover/lần tăng từ 0,375 lên 1,15. Mỗi va chạm tránh được tốn khoảng 6,2 takeover.
  - TN B (τ = ∞), từ biên 0 lên biên 0,05: va chạm giảm từ 10/40 xuống 1/40, takeover/lần tăng từ 0,35 lên 1,275. Mỗi va chạm tránh được tốn khoảng 4,1 takeover. Lên biên 0,08: 0/40 va chạm, 1,775 takeover/lần, tức khoảng 5,7 takeover cho mỗi va chạm.
  - Nếu chạy `choose` trên 40 seed này, nó chọn τ 0,01 và biên 0,08, không phải τ 0,02 và biên 0 như trên 5 seed tuning của tôi. Tôi không đổi cấu hình theo kết quả này: số eval ở trên là số của cấu hình chọn trên tuning. Kết quả này cho thấy 5 seed tuning là quá ít để chọn biên.
- Vì sao guard một mình (TN B) khác guard + τ (TN A): hai cổng bắt hai loại lỗi khác nhau.
  - Guard kiểm hình học của **chunk được đề xuất** so với vật cản *nhận thức được*: tốc độ (bắt lỗi spike, bước × 3 = 0,18 > `VMAX` 0,075), vùng làm việc, tuổi quan sát (bắt lỗi stale) và va chạm theo đoạn quét.
  - τ bắt lỗi làm K mẫu bất đồng: drift, spread (u 0,23–0,34 so với 0,008–0,011 của chunk sạch), dù chunk đó có đi vào vật cản nhận thức được hay không.
  - Seed eval E2 cho thấy khác biệt này. Với τ = ∞ và biên 0, chunk drift ở chu kỳ 1 (u 0,23) qua được guard rồi đâm vào vật cản thật số 1. Vật cản này có bán kính thật 0,047 nhưng chỉ được thấy 0,022. Với τ 0,02 và biên 0,025 (TN A), cùng chunk đó bị cổng τ chặn và lượt tới đích.
  - Có một loại lỗi mà **cả hai cổng đều không thấy**: lỗi nhận thức hệ thống. Ở seed eval E0, chu kỳ 0 không có lỗi bơm vào và u chỉ 0,0077, vì cả 5 mẫu cùng chung một kế hoạch sai. Vật cản thật số 1 có bán kính 0,050, nhưng được thấy 0,018 (tỉ lệ 0,35) và tâm lệch 0,024. Kế hoạch đi sát nó rồi chạm, khoảng hở −0,0006. Guard với biên 0 hay 0,025 vẫn cho qua.
  - Vì vậy biên lớn (TN B) mới là thứ bù sai số nhận thức, còn τ chỉ bù lỗi ngẫu nhiên của policy. TN E dùng biên 0,05 và cũng chạy seed E0: lượt này tới đích với khoảng hở 0,056.

## 2. Tay Panda (TN C)

Seed tuning. Mỗi ô: nhấc được / va chạm (trên 5), takeover/lần.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | 0/5 · 2/5 · 0,0 | 2/5 · 0/5 · 14,0 | 2/5 · 0/5 · 14,4 | 5/5 · 0/5 · 15,4 |

Lỗi lọt/lượt (chunk lỗi được chạy) trên tuning: 10,2 · 2,0 · 2,0 · 0,0. `min_clearance` nhỏ nhất (khoảng cách TCP tới mép cột, tính khi TCP thấp hơn đỉnh cột) là 0,069 · 0,078 · 0,078 · 0,078 m.

- Thiết kế được chọn: `body_guard_tau` (τ 0,02, guard thân với `hand_r` 0,05 m). Trên 5 seed eval: nhấc được 5/5, va chạm 0/5, takeover/lần 15,4 (8,6 do bất định, 6,8 do guard), lỗi lọt 0,0, `min_clearance` nhỏ nhất 0,083 m.
- Vì sao guard điểm thua guard thân:
  - Phép tính: guard điểm cấm vùng bán kính r_thấy + biên quanh tâm cột nhận thức được. Trên 5 seed tuning của tôi, r_thấy là 3,07–4,66 cm, nên vùng cấm khoảng 5,6–7,2 cm. Mô hình thân tay của lab (`hand_r` 5 cm) cho thấy bàn tay chạm cột thật khi TCP cách trục cột chưa tới 3,0 + 5 = 8 cm.
  - Tâm cột nhận thức còn lệch 1,5–3,1 cm. Ở phía tâm bị lệch về, mép vùng cấm của guard điểm chỉ còn cách trục thật 2,5–4,7 cm (tính từng seed: r_thấy + 2,5 − sai số tâm). Ở seed T1, mép này (2,48 cm) còn nằm trong cột thật (3,0 cm). Khe 3–5 cm giữa vùng cấm và vùng chạm là nơi guard điểm cho qua mà tay vẫn chạm.
  - Cũng tính như vậy, guard thân (r_thấy + 5 + 2,5) có mép cách trục thật 7,5–9,7 cm, gần như phủ hết vùng 8 cm.
  - Trên 5 seed tuning, hai guard hòa nhau: cùng 2/5 nhấc, 0/5 va chạm, `min_clearance` 0,078 m. TCP không bao giờ vào gần hơn 0,078 + 0,03 = 10,8 cm tính từ trục cột, nên không lượt nào đi vào khe nói trên.
  - Thí nghiệm thêm trên 20 seed tay máy (1–20, lỗi 0,3) cho thấy guard điểm thua thật. `point_guard` nhấc 6/20, va chạm 4/20. `body_guard` nhấc 10/20, va chạm 1/20. Guard thân từ chối 26 chunk vì `collision`, còn guard điểm chỉ từ chối 4.
  - Cả 4 lượt va chạm của `point_guard` (seed 2, 9, 14, 19) xảy ra khi `min_clearance` của TCP vẫn còn 0,080–0,119 m. Trong các lượt đó, guard điểm không báo `collision` lần nào. Phần chạm cột là bàn tay hoặc thân tay, không phải điểm TCP.
  - Hai va chạm của `no_guard` trên tuning cũng vậy: `min_clearance` của TCP là 0,125 và 0,127 m.
  - Các va chạm này cho thấy thân tay thật rộng hơn mô hình 5 cm. Lượt va chạm duy nhất của `body_guard` (seed 14) cũng không có lần báo `collision`, nhưng có 5 lần từ chối vì `speed`. Sau mỗi lần từ chối, một chunk takeover chạy kế hoạch danh nghĩa mà không qua guard. Giả thuyết của tôi (chưa kiểm từng bước) là chỗ chạm nằm ở một trong các chunk takeover đó, vì takeover ở tay máy không được guard kiểm.
- C2, khối dời 4 cm, seed eval (τ 0,02):
  - `replan`: nhấc được 5/5, va chạm 0/5, 20,8 takeover/lần, 447,8 bước/lượt.
  - `resume`: nhấc được 0/5 (cả 5 lượt `dropped`), va chạm 0/5, 15,8 takeover/lần, 319 bước/lượt.
  - Trên tuning, `replan` nhấc 4/5 và `resume` 0/5.
  - Giải thích: `resume` chạy tiếp kế hoạch gắp tính từ vị trí khối cũ. Khối cạnh 5 cm (nửa cạnh 2,5 cm) đã dời 4 cm, nên tay đóng ở chỗ khối không còn nằm đúng. `replan` quan sát lại camera, tìm lại khối và lập kế hoạch mới. Cái giá là thêm khoảng 129 bước/lượt và 5 takeover/lần, vì nhiều chu kỳ hơn thì nhiều cơ hội lỗi hơn. Trên eval, 3/5 lượt `replan` phải lùi về tư thế ban đầu (`replan_backoff`) do bàn tay che khối khỏi camera trên cao. 2/5 lượt phải vòng qua đỉnh cột (`replan_detour`). Lượt `replan` thất bại duy nhất (seed tuning T3) cũng có lùi về.
- Giới hạn của cảm biến:
  - Detector là ngưỡng màu trên ảnh render sạch. Nó chỉ tìm được khối đỏ khi khối không bị che: tay che khối là lý do phải lùi về ở 3/5 lượt `replan` trên eval.
  - Bán kính cột suy từ nửa bề rộng bbox của đĩa đỉnh tại độ sâu tâm, đo được 3,07–4,66 cm so với 3,0 cm thật. Sai số này nghiêng về phía lớn nên vô tình thêm biên. Tâm cột lại lệch 1,5–3,1 cm, đủ lớn để làm hỏng guard điểm.
  - Sai số đo khối ban đầu (`cube_err_cm`) là 0,07–0,38 cm. Trên ảnh có nhiễu thật, các con số này sẽ khác.

## 3. Trao quyền và dữ liệu (TN E)

Ba điều kiện expert trên seed eval (τ 0,02, biên 0,05). Mỗi ô: tới đích/5, takeover/lần, lỗi trong lượt chạy (`faults_run_mean`), số bước trung bình.

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt | Số bước |
|---|---|---|---|---|---|---|
| replan | không | expert | 5/5 | 1,4 | 0,0 | 17,2 |
| replan | có | expert | 5/5 | 1,6 | 0,0 | 21,2 |
| resume | có | expert | 5/5 | 1,8 | 0,8 | 33,6 |

Trên seed tuning (cùng điều kiện), ba dòng tương ứng là 1,2 · 1,4 · 1,8 takeover/lần, 0,0 · 0,0 · 1,6 lỗi/lượt và 16,8 · 22,8 · 52,8 bước.

- So `resume` với `replan` khi đích dời, có đối chứng (eval, τ 0,02, biên 0,05, expert):
  - Cả ba điều kiện tới đích 5/5.
  - `resume` cần 1,8 takeover/lần, so với 1,6 của `replan` và 1,4 của đối chứng không dời. `resume` chạy 0,8 chunk lỗi/lượt, so với 0,0 ở `replan`. `resume` dài 33,6 bước/lượt, so với 21,2 và 17,2.
  - `replan` đích dời chỉ hơn đối chứng 0,2 takeover/lần và 4,0 bước. Vậy chi phí chính của việc dời đích nằm ở cách trao quyền, không ở bản thân việc dời.
  - Seed eval E2 rõ nhất: `resume` chạy 10 chunk, 80 bước, 3 lỗi lọt, còn `replan` chạy 3 chunk, 26 bước.
- Cơ chế:
  - Với `resume`, policy giữ niềm tin đích cũ, nên sau takeover đầu nó lái ngược về đích cũ, cách đích thật 0,15. Tới đó, kế hoạch của nó gần như bằng 0. Lỗi drift (xoay chunk gần 0), spread hay spike (× 3 bước gần 0) đều không làm K mẫu bất đồng quá τ 0,02, và cũng không vi phạm guard. Vì vậy các chunk lỗi được chạy (0,8 lỗi lọt/lượt trên eval, 1,6 trên tuning), và robot đứng chờ.
  - Robot chỉ thoát khi có một takeover nữa, thường do guard bắt lỗi stale hoặc do vượt τ. Expert biết đích thật, nên một chunk của nó (8 × 0,06 = 0,48) đủ đưa robot tới đích mới. Đó là phần takeover thêm (+0,2/lần trên eval, +0,4 trên tuning) và là lý do số bước tăng (+12,4 bước/lượt trên eval).
  - Với `replan`, mỗi lần trả quyền tốn `HOLD_STEPS` = 2 bước đứng yên (40 ms) và bỏ chunk trước. Ở đối chứng không dời, việc này hoàn toàn thừa: 0,6 lần trả quyền/lượt × 2 = 1,2 bước, khoảng 7 % của 17,2 bước.
  - Khi đích dời, `replan` trả quyền 1,0 lần/lượt, tức 2 bước giữ yên trong 21,2 bước. Trên robot thật, khoảng giữ này phải đủ dài để có quan sát mới; ngắn hơn thì robot lập kế hoạch lại trên ảnh cũ.
- Dữ liệu:
  - Số đoạn takeover mỗi lượt (`n_segments`, eval) là 1,4 ở đối chứng, 1,6 ở `replan` đích dời và 1,2 ở `resume` đích dời.
  - `resume` có ít đoạn hơn số takeover (1,2 so với 1,8), vì takeover liền nhau gộp thành một đoạn. Ở `replan`, 2 bước `hold` chen vào giữa và cắt chúng thành các đoạn riêng. Vậy số đoạn phụ thuộc cả cách trao quyền, không chỉ số lần can thiệp.
  - Trong dữ liệu kiểu LeRobot, nhãn `authority` của mỗi bước (`policy`, `takeover`, `repair`, `hold`) có thể lưu thành một cột theo khung, cùng một cột `trigger` (`uncertainty` hay `guard`). Khi đó có thể lọc các khung `takeover` để học lại kiểu HG-DAgger (chỉ học chỗ người sửa), bỏ khung `hold` (hành động 0 nhân tạo), và tách thống kê theo lý do can thiệp.
  - Rủi ro: các đoạn takeover dồn vào trạng thái khó (sát vật cản, ngay sau lỗi). Expert ở đây lái bằng vật cản *thật* và đích *thật*, là thông tin policy không thấy (policy chỉ có `ep.perceived`). Học từ các khung đó, policy có thể bắt chước một hành động mà quan sát của nó không giải thích được, ví dụ vòng xa một vật cản mà nó thấy nhỏ. Kết quả có thể là lệch phân phối hoặc học nhầm nguyên nhân. Ngoài ra, nếu không lọc thì các khung `hold` dạy "đứng yên", và với operator có lỗi thì dữ liệu chứa cả độ trễ phản ứng và nhiễu của người.

## 4. Giới hạn

Bốn phần sau là mô phỏng, không phải hệ thống thật. Mỗi phần giới hạn kết luận ở trên theo một cách cụ thể.

1. Policy: `toy_vla` là expert lập kế hoạch trên vật cản nhận thức được (co thêm 30 %), cộng nhiễu Gauss và các loại lỗi cố định. Drift và spread được tạo bằng cách xoay mỗi mẫu theo một góc riêng, nên chúng làm K mẫu bất đồng *theo cấu tạo*. Đó là lý do τ bắt được chúng dễ (u 0,23–0,34 so với khoảng 0,01). Hệ quả: lỗi của một VLA thật thường giống ở cả K mẫu, giống trường hợp seed E0 (u 0,0077 mà vẫn va chạm), nên kết luận "τ 0,02 bắt hết drift" ở TN A là lạc quan. Với policy học được ở bonus D, AUROC của bất đồng K mẫu chỉ còn 0,77.
2. Detector: ở 2D, nhận thức là bán kính thật × 0,35–0,8 cộng nhiễu tâm 0,012. Ở tay máy, nó là ngưỡng màu và độ sâu trên ảnh render sạch, đo bán kính cột 3,07–4,66 cm (thật 3,0 cm) và lệch tâm 1,5–3,1 cm. Hệ quả: biên "đủ" (0,05–0,08 ở 2D, `hand_r` + biên ở tay máy) chỉ đúng với mô hình sai số này. Một detector học được có thể *thiếu* bán kính cột, lúc đó guard điểm sẽ thua nặng hơn 4/20 va chạm. Trên ảnh nhiễu thật, độ chính xác 0,07–0,38 cm của khối ở C2 cũng không còn.
3. Operator: người cầm lái là expert script, biết vật cản thật và đích thật, phản ứng ngay, không mệt. Hệ quả: mọi chunk takeover ở 2D đều an toàn, nên "takeover = an toàn" là giả định nằm sẵn trong mọi đánh đổi va chạm ↔ takeover ở TN A, B, E. Ở tay máy, takeover còn không được guard kiểm. Đây có thể là nguồn của lần va chạm duy nhất của `body_guard` trong thí nghiệm thêm (seed 14), dù tôi chưa kiểm từng bước. Với `SurrogateOperator` (bonus), `resume` trên tuning đã có 1 timeout, mà đó vẫn chưa phải người thật.
4. Độ trễ: trễ ở đây là số tick đặt sẵn. Ở TN A, B, E là 0. Ở bonus G, trễ suy từ chi phí đo trên CPU này (0,179 ms, tức 1 tick) hoặc lấy từ số báo cáo của SmolVLA trên Jetson Orin (200 ms, tức 10 tick, không đo ở đây). Hệ quả: kết luận về τ và biên chỉ đúng khi quan sát còn mới. Với 10 tick trễ, tuổi quan sát là 210–260 ms, vượt `STALE_MS` 100 ms, nên mọi chunk bị guard từ chối vì `stale` và người cầm lái 100 % số chu kỳ (bonus G). Trong chế độ đó, so sánh τ ở TN A không còn ý nghĩa.

## 5. Bonus

- D · ensemble (`ensemble`, 5 seed tuning, `n_exec` 4, không tiêm lỗi):
  - Ở τ = ∞, AUROC của bất đồng K = 5 thành viên là 0,766, của ACC một mẫu là 0,643.
  - Tỉ lệ chunk lỗi là 0,20. Chunk bị tính là lỗi khi chạm vật cản thật, quá `VMAX` hoặc lệch quá 0,12 so với expert.
  - Chi phí đo trên CPU này (trung vị `propose`): 0,164 ms ở K = 5, 0,084 ms ở K = 1. ACC rẻ bằng khoảng một nửa nhưng tách lỗi kém hơn.
  - Với τ 0,02, bất đồng K mẫu không kích hoạt lần nào (0 takeover do bất định; 0,8 takeover/lần đều do guard). Với τ 0,01, nó kích hoạt 2,6 lần/lượt. ACC kích hoạt 1,0 lần/lượt ở τ 0,02.
  - Ở mọi τ, lỗi lọt là 0: guard đã bắt hết chunk lỗi. Trong điều kiện này, cả hai thước đo bất định chỉ thêm takeover.
- G · độ trễ (`latency`, 5 seed tuning, τ 0,02, policy học được):
  - Dòng **đo** `this_cpu`: trung vị 0,179 ms (p90 0,187 ms), tức 1 tick trễ.
  - Dòng **báo cáo** `smolvla_orin`: 200 ms lấy từ arXiv 2611.36267, không đo ở đây, tức 10 tick.
  - Với `n_exec` 8, takeover/lần là 0,8 (không trễ), 0,8 (`this_cpu`) và 2,0 (`smolvla_orin`). Ở `smolvla_orin`, 2,0 bằng đúng số chunk/lượt, và mọi takeover đều do guard (`stale`). Với `n_exec` 4, các số tương ứng là 0,8, 1,2 và 4,0.
  - Hệ quả: trễ đo được trên CPU này nhỏ hơn 1 tick nên gần như vô hại. Trễ cỡ VLA thật làm mọi quan sát quá hạn, nên policy không bao giờ được lái. Tất cả 5/5 lượt tới đích là công của người cầm lái. Với trễ 10 tick, chạy ít bước hơn mỗi chunk (`n_exec` 4 so với 8) làm takeover/lần tăng gấp đôi, từ 2,0 lên 4,0.
- F · jerk (`jerk`, 5 seed tuning, τ 0,02, `n_exec` 8):
  - Jerk lớn nhất trong cửa sổ ±3 bước, lấy trung bình theo lượt: 0,0471 tại chỗ đổi quyền (n = 5 lần đổi quyền, trên 3 lượt có đổi quyền) và 0,0393 tại biên chunk thường (n = 4 biên, trên 4 lượt).
  - Tại chỗ đổi quyền, jerk lớn hơn khoảng 1,2 lần, và dao động mạnh giữa các lượt (0,012–0,072). Với n nhỏ như vậy, đây chỉ là xu hướng.
  - `blend_switch` đã viết và qua test, nhưng không được dùng trong `run_episode` nên không có số so sánh.
- Sửa chunk (`margin --repair`, 5 seed tuning, τ = ∞). Takeover/lần khi có sửa so với khi không sửa:

  | Biên | 0 | 0,025 | 0,05 | 0,08 |
  |---|---|---|---|---|
  | Không sửa (tới đích · va chạm · takeover/lần · bước) | 5/5 · 0/5 · 0,4 · 16,4 | 5/5 · 0/5 · 0,6 · 16,8 | 5/5 · 0/5 · 1,2 · 16,8 | 5/5 · 0/5 · 1,6 · 17,6 |
  | Có sửa (tới đích · va chạm · takeover/lần · bước) | 4/5 · 1/5 · 0,0 · 15,4 | 5/5 · 0/5 · 0,2 · 19,2 | 5/5 · 0/5 · 0,4 · 75,6 | 5/5 · 0/5 · 0,6 · 87,2 |

  - Sửa chunk giảm takeover/lần ở mọi biên (ví dụ từ 1,2 xuống 0,4 ở biên 0,05). Cái giá: lỗi lọt tăng từ 0 lên 0,4 · 0,4 · 2,2 · 2,4 chunk/lượt, và số bước tăng tới 4,5–5 lần ở biên 0,05 và 0,08. Lý do là robot chỉ đi phần đầu an toàn rồi đứng yên, và guard từ chối lặp lại 6,8–8,8 lần/lượt.
  - Ở biên 0, sửa chunk còn gây 1 va chạm (`min_clearance` −0,011), vì "phần đầu an toàn" được xét trên vật cản nhận thức đã nhỏ hơn thật.
- Operator mô phỏng có lỗi (`handback --operator`, `SurrogateOperator`: nhiễu 0,004, lặp bước 0,2, trễ phản ứng 2 bước, eval, đích dời, τ 0,02, biên 0,05):

  | `handback` | Operator | Tới đích | Takeover/lần | Lỗi/lượt | Số bước |
  |---|---|---|---|---|---|
  | replan | expert | 5/5 | 1,6 | 0,0 | 21,2 |
  | replan | surrogate | 5/5 | 2,0 | 0,0 | 25,2 |
  | resume | expert | 5/5 | 1,8 | 0,8 | 33,6 |
  | resume | surrogate | 5/5 | 2,6 | 0,4 | 36,8 |

  - Operator có lỗi làm tăng takeover/lần: +0,4 với `replan`, +0,8 với `resume`. Mỗi chunk của nó đi được ít hơn (2 bước đứng đầu, bước lặp), nên lượt dài hơn và gặp thêm lỗi của policy.
  - Trên tuning, `resume` + surrogate chỉ tới đích 4/5, với 1 timeout, 2,4 takeover/lần và 134,4 bước. `replan` + surrogate vẫn tới đích 5/5 với 1,4 takeover/lần.

## Ghi nhận hỗ trợ

- AI: tôi dùng Claude Code (Claude Opus 5.5) làm điều phối. Claude đọc đề, viết bốn dự đoán từ việc đọc mã trước khi chạy, duyệt mã, chạy các lệnh `run_all.py` mỗi lệnh một lần, phân tích số và viết bản nháp báo cáo này. Codex CLI (gpt-6.1-sol) viết phần TODO 1–10 và hai bonus trong `robot_lab/solution.py`, cùng hai script thí nghiệm thêm không nộp (`extras_local/extra_2d.py`, `extras_local/arm_diag.py`). Claude đã kiểm mã đó bằng test và bằng đối chiếu `guard` với `oracle`, cùng status tự báo với status bộ chấm tính lại, trên các seed ngoài bộ seed của tôi.
- Tôi đọc lại `solution.py` và báo cáo trước khi nộp.
- Tài liệu: README, RUBRIC, RULES của lab và `docs/READING.md`. Không trao đổi bài với bạn học.
