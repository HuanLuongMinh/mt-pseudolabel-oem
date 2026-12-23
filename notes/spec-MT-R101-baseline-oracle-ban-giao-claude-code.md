# Spec: baseline mean-teacher DeepLabV3+/R101 trên OEM, kèm oracle trần (bàn giao Claude Code)

Ghi chú · 08/12/2026 (sửa 09/12: nguồn code sạch license) · Hướng nghiên cứu mới của Huan: student nhẹ + trọng tài đóng băng cắm được vào nhiều host. Spec này **chỉ dựng baseline B và ba oracle O1–O3** để đo dư địa; chưa có trọng tài. Sơ đồ: `notes/MT_R101_baseline_oracle_pipeline.svg`. Tham chiếu split/eval: `notes/spec-tai-lap-CCVC-OEM-ban-giao-claude-code.md`, kết quả CCVC: `notes/CCVC-OEM-nhat-ky-ket-qua.md`.

---

## 0. Mục tiêu và nguyên tắc

**Mục tiêu.**
1. mIoU của mean-teacher DeepLabV3+/R101 trên OEM ở split 1/8 và 1/4 (cùng split, cùng val với các run CCVC đã có). CCVC chỉ là thí nghiệm phụ: so với số CCVC (55,46 / 57,30) **chỉ để tham khảo**, không cần tương đương từng dòng code.
2. Trần dư địa của hai bài toán: (1) teacher tự tin mà sai, (2) pixel không tự tin mà đúng bị bỏ phí. Đo bằng ba oracle O1–O3.
3. Có sẵn **ổ cắm `weight_fn`** để sau này gắn trọng tài mà không sửa vòng train.

**Nguyên tắc nguồn gốc (bắt buộc).**
- Code viết mới trong repo riêng của Huan. **Không chép bất kỳ file nào không có license rõ ràng.** Upstream `xiaoyao3302/CCVC` không có file LICENSE (đã kiểm 09/12), nên mọi file gốc từ upstream (kể cả bản đã sửa trong CCVC_Demo: `resnet.py`, `deeplabv3plus.py`, `transform.py`, `valid.py`) **không được chép**.
- Chỉ được dùng lại phần Huan tự viết trong CCVC_Demo: `prepare_oem.py`, `run_utils`, `vis`, `plot_run`, `tif_io`, các test.
- Mọi siêu tham số có nguồn công khai, ghi trong README (mục 3).
- Chỉ chạy trên Kaggle.

### 0.1 Repo tham chiếu và nguồn từng thành phần

**Bước 0 (bắt buộc, trước khi viết code):** kiểm license của `https://github.com/LiheYoung/UniMatch` bằng GitHub API (file LICENSE + README). Ghi kết quả vào `PROVENANCE.md`.

| Thành phần | Nếu UniMatch có license mở (MIT, Apache-2.0, BSD) | Nếu UniMatch không có license rõ |
|---|---|---|
| ResNet-101 deep-stem | Lấy từ UniMatch, giữ header license + ghi công | Viết mới theo paper ResNet / ResNet-D (deep stem); được tham khảo torchvision (BSD-3) |
| DeepLabV3+ (ASPP, decoder, OS16, dilation 6/12/18) | Lấy từ UniMatch, giữ license | Viết mới theo paper DeepLabV3+; được tham khảo `segmentation_models_pytorch` (MIT) |
| Aug weak/strong + CutMix | Lấy từ UniMatch, giữ license | Viết mới theo mô tả ở mục 2.2 (phép chuẩn, ngắn) |
| mIoU (cộng dồn ∩/∪ theo lớp) | Viết mới (vài chục dòng) | Viết mới |

- Tên module của ResNet phải khớp key của `resnet101.pth` (trọng số deep-stem công khai, link trong README UniMatch) để nạp được ≥ 95% key. Khớp tên key là tương thích định dạng, không phải chép code.
- Không mở, không đọc mã nguồn upstream CCVC khi viết các thành phần trên (viết từ paper và từ nguồn có license).

**Kết quả Bước 0 (09/12/2026):** UniMatch có **MIT License** ("Copyright (c) 2022 Lihe Yang"), commit mốc `0324f3dd4a22128105a5eb135d2586c0bb3cc647` (main, 2024-10-15). Lấy `model/backbone/resnet.py`, `model/semseg/deeplabv3plus.py`, `dataset/transform.py`. Không lấy `dataset/semi.py` và các script train.

Lưu ý khi dùng file UniMatch:
- MIT: giữ nguyên văn bản license (header từng file **và** `third_party/UniMatch_LICENSE`).
- `deeplabv3plus.py` của UniMatch có nhánh nhiễu đặc trưng (`need_fp`, dropout trên đặc trưng) là thành phần của phương pháp UniMatch. B **không dùng**: bỏ hoặc khóa tắt, kèm test kiểm nhánh này không chạy.
- Giá trị augmentation lấy theo **spec này** (mục 2.2: ColorJitter(0.5, 0.5, 0.5, 0.25) p = 0.8, Grayscale p = 0.2, blur p = 0.5, CutMix **p = 1.0**), không theo giá trị mặc định của UniMatch nếu khác. Ghi mọi chỗ khác mặc định UniMatch vào `PROVENANCE.md`.
- UniMatch không có EMA teacher: teacher, `weight_fn`, oracle, vòng train đều viết mới.

**Được lấy code:**
- Phần Huan tự viết trong `https://github.com/HuanLuongMinh/CCVC_Demo` (xem mục 0).
- UniMatch, **chỉ khi** Bước 0 xác nhận license mở.
- Repo có license mở được nêu ở bảng trên (torchvision, segmentation_models_pytorch), giữ header license.

**Chỉ đọc để đối chiếu công thức, không chép code:** `https://github.com/CuriousAI/mean-teacher` (công thức EMA a_t = min(1 − 1/(t+1), α) và giá trị α).

**Thư viện (pip):** `fvcore` (`https://github.com/facebookresearch/fvcore`) để đo GMACs trong TRIAL.

**Không dùng:** code upstream CCVC và các file gốc upstream trong CCVC_Demo; code của nhóm cũ (H7, `S4_SelfTraining`, script offline trên P40); repo DAPN; thư mục `ccvc_code_logs`. Muốn thêm nguồn khác → dừng và hỏi Huan (mục 9).

---

## 1. Môi trường và dữ liệu

Giữ nguyên mục 1 và 2 của spec CCVC:
- Kaggle 2×T4, AMP, PyTorch 2.x.
- Dataset OEM mirror `aletbm/global-land-cover-mapping-openearthmap`. Đếm ảnh train/val từ thư mục, không hard-code.
- Ánh xạ lớp: 0 → 255 (ignore), 1..8 → 0..7, `nclass = 8`.
- Trọng số `resnet101.pth` (ResNet deep-stem của UniMatch/CCVC) trong Kaggle dataset `model_lab`. Kiểm tra số key khớp ≥ 95%, nếu không thì dừng.
- `data_report.json` dùng lại cách kiểm tra của CCVC (phần Huan tự viết: `prepare_oem.py`, `tif_io`).

### 1.1 Split
- Dùng **đúng `prepare_oem.py` của CCVC** với `SPLIT_SEED=0`: hoán vị cố định, k = floor(N/mẫu số) ảnh đầu có nhãn, phần còn lại không nhãn, 1/8 ⊂ 1/4.
- Nếu `/kaggle/working/exp` còn file split của các lần chạy CCVC thì **dùng lại nguyên file** và kiểm tra trùng khớp (in md5). Kỳ vọng với mirror hiện tại: 1/8 = 287 có nhãn / 2.016 không nhãn; 1/4 = 575 / 1.728; val 384. Nếu số đếm khác thì cảnh báo và dừng: dataset đã đổi phiên bản, không còn so được với CCVC.
- **Không** dùng file `splits_biased/*` hay con số 187 ảnh.
- **Mốc đã xác nhận (dry-run 09/12):** 2303 train / 384 val, nhãn 0..8; 1/8 = 287 / 2016. md5: `labeled.txt` 558e4e14…, `unlabeled.txt` ccf98102…, `val.txt` 1031157d…. Ghi vào README; lần chạy sau khác md5 → dừng.

### 1.2 Thành phố, seen/unseen
- Lấy tên thành phố từ tên file (phần trước `_<số>`). In bảng: thành phố → số ảnh có nhãn / không nhãn / val.
- Thành phố **seen** = có ≥ 1 ảnh nhãn trong split; **unseen** = không có. Ghi `cities_<split>.json`.
- Nếu tên file không tách được thành phố thì dừng và báo, không đoán.
- **Ghi nhận 09/12:** ở 1/8, 70/75 thành phố đã có ảnh nhãn; unseen chỉ còn 5 thành phố (bogota, kinshasa, pointenoire, rosario, warminsko-mazurskie) với 5 ảnh val. Ở 1/4 nhóm này còn nhỏ hơn hoặc trống. **Cột unseen chỉ mô tả, không dùng để kết luận.** Quyết định của Huan: không đổi định nghĩa nhóm ở giai đoạn này (xem mục 5 và nhật ký).

---

## 2. Phương pháp: mean-teacher (B)

### 2.1 Mô hình
- Student f_θ: DeepLabV3+ với backbone ResNet-101 deep-stem, giống CCVC nhưng **một nhánh**, không có mapping, không L_dis.
- Teacher f_θ': cùng kiến trúc, khởi tạo bằng bản sao student, cập nhật bằng EMA, luôn ở `eval()`, không gradient.

### 2.2 Một bước train
1. **Có nhãn:** (x_l, y_l), weak aug → student → L_sup = CE(p_l, y_l), ignore 255.
2. **Không nhãn, view weak:** x_u, weak aug → teacher (no_grad) → p^t, ŷ = argmax p^t, κ = max p^t.
3. **View strong:** từ cùng crop weak: ColorJitter(0.5, 0.5, 0.5, 0.25) p = 0.8, RandomGrayscale p = 0.2, blur p = 0.5, rồi CutMix p = 1.0 giữa hai ảnh không nhãn trong batch.
4. **Trộn mục tiêu:** áp **cùng hộp CutMix** lên ŷ, κ, mặt nạ padding, và (chỉ khi oracle) GT ẩn y_u.
5. `w = weight_fn(...)` (mục 4).
6. Student trên view strong → p^s. L_u = (1/|Ω|) Σ_{i∈Ω} w_i · CE(p^s_i, ŷ_i). Ω = mọi pixel không phải padding của crop strong; **chia cho |Ω|, không chia cho Σw**.
7. L = L_sup + λ_u(t) · L_u. Một bước SGD, rồi cập nhật EMA teacher.

Weak aug: resize ngẫu nhiên tỉ lệ (0.5, 2.0) → crop 512 → lật ngang (như CCVC). Tập có nhãn được nhân bản cho bằng số ảnh không nhãn (như CCVC). 1 epoch = 1 lượt hết tập không nhãn.

### 2.3 Hành vi cần giữ
- Teacher **không** nhận ảnh strong. Student **không** nhận ảnh weak không nhãn trong lượt có gradient.
- B không bao giờ đọc GT của ảnh không nhãn. Loader CCVC có đọc file nhãn của ảnh không nhãn để đánh dấu padding (254); giữ nguyên việc này nhưng **chỉ trả ra mặt nạ padding**. Khi `ORACLE=none`, đối tượng GT ẩn không được tạo; thêm `assert` để kiểm.

---

## 3. Siêu tham số

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Optimizer | SGD, lr 0.001, backbone ×1 / phần còn lại ×10, momentum 0.9, wd 1e-4, poly 0.9 | CCVC (paper + upstream) |
| Batch | 2 có nhãn + 2 không nhãn mỗi GPU, 2 GPU → 4 + 4 mỗi bước; không scale lr | như lần chạy CCVC trên Kaggle |
| Crop | 512 | CCVC |
| Ngưỡng τ | **0.95**, so với **xác suất softmax** | FixMatch (Sohn et al., NeurIPS 2020); UniMatch (Yang et al., CVPR 2023) |
| EMA | a_t = min(1 − 1/(t+1), **0.99**) | Mean Teacher (Tarvainen & Valpola, NeurIPS 2017). Huan kiểm lại giá trị trong paper trước khi chạy |
| λ_u | **1**, tăng tuyến tính λ_u(t) = min(1, t / T_ramp), T_ramp = 1 epoch | lựa chọn thiết kế; giữ giống nhau cho mọi run |
| Lịch | `ITERS` (mặc định 20000), eval mỗi `EVAL_EVERY_ITERS` (mặc định 2000) + iteration cuối | mục 6 |

- Mọi giá trị trên **giống hệt nhau** cho B và O1–O3. Không chỉnh theo từng run.
- Ngoại lệ duy nhất: nếu B sụp lớp hoặc không hội tụ, dừng và báo Huan. Không tự chỉnh.
- `config.json` ghi đủ các giá trị, kèm cột nguồn.

---

## 4. Ổ cắm `weight_fn` và oracle

### 4.1 Giao diện (cố định để sau này cắm trọng tài)
```python
w = weight_fn(
    y_hat,      # (B, H, W) long, nhãn giả của host trên crop đã trộn
    conf,       # (B, H, W) float, κ của host (softmax), đã trộn
    m_host,     # (B, H, W) float, 1[κ ≥ τ], đã trộn
    meta,       # dict: id ảnh gốc, scale, toạ độ crop, flip, hộp CutMix và chỉ số ảnh nguồn
    gt=None,    # (B, H, W) long, GT ẩn đã trộn; chỉ có khi ORACLE != none
)               # → (B, H, W) float ≥ 0
```
- Loader trả `meta` cho **mọi** ảnh không nhãn, đủ để ánh xạ pixel crop về toạ độ ảnh gốc (cần cho trọng tài dùng bảng tra theo token sau này).
- Pixel padding: w = 0 bất kể `weight_fn` trả gì.
- `weight_fn` chọn bằng biến `ORACLE` trong `run.sh`.

### 4.2 Các run
| `ORACLE` | w | Ý nghĩa |
|---|---|---|
| `none` (B) | m_host | mean-teacher thường |
| `o1` | m_host · 1[ŷ = gt] | bỏ pixel tự tin mà sai: trần bài toán 1 |
| `o2` | m_host + (1 − m_host) · 1[ŷ = gt] | giữ thêm pixel không tự tin mà đúng: trần bài toán 2 |
| `o3` | 1[ŷ = gt] | cả hai: trần của trọng tài hoàn hảo |

- Pixel gt = 255: w theo B (m_host), không coi là đúng hay sai.
- **Không run nào thay ŷ bằng gt.** Nhãn học luôn là ŷ của teacher.

### 4.3 Kiểm tra ổ cắm
- `weight_fn` trả m_host (B) và cài đặt cũ (nhân thẳng m) phải cho **L_u trùng nhau** trên cùng batch, cùng seed (kiểm ở mục 8).

---

## 5. Log

**`train_log.csv`** (mỗi 50 iter): iter, epoch, lr, L_sup, L_u, λ_u, s/iter, và trên pixel không padding của batch:
- `frac_conf` = mean(m_host);
- `w_mean` = mean(w);
- `kish` = (Σw)² / (Σw² · |Ω|);
- chỉ khi oracle: `frac_conf_wrong`, `frac_unconf_right` (tỉ lệ trên |Ω|).

Không log thêm bảng 4 ô theo lớp (Huan đã quyết định không làm).

**`eval_log.csv`** (mỗi `EVAL_EVERY_ITERS` + cuối):
- mIoU + IoU 8 lớp, cho **student** và **teacher**;
- mIoU trên val tách theo thành phố **seen / unseen** (mục 1.2), cộng dồn ∩/∪ trong từng nhóm, ghi rõ "mô tả, n ảnh = …". Nhóm nào có < 10 ảnh val thì cảnh báo.
- **Chỉ số chính để so B với O1–O3 là mIoU overall** (student, iteration cuối). `collect_results.py` **không** tính Δ trên cột unseen.

**`per_image/eval_it<iter>.npz`** (mỗi lần eval, cho student và teacher; đã triển khai 09/12): tên ảnh, thành phố, **ma trận nhầm lẫn 8×8 của từng ảnh val**. Thay cho `val_per_image.npz` dự kiến ban đầu (chứa nhiều thông tin hơn: suy ra được ∩/∪ và nhầm lẫn giữa các lớp).
- `tools/group_miou.py`: gom lại mIoU theo nhóm từ file này, không cần GPU (theo số ảnh nhãn của thành phố, từng thành phố, hoặc nhóm tự định nghĩa). Đã kiểm khớp với `eval_log.csv`. **Quy tắc dùng:** nhóm nào dùng để kết luận phải được định nghĩa và ghi vào nhật ký **trước** khi tính Δ theo nhóm; các cách nhóm khác chỉ là mô tả.
- `tools/eval_offline.py`: đo một checkpoint bất kỳ (dùng cho các `teacher_<iter>.pth` khi thiết kế trọng tài). Đã kiểm: đo lại `final.pth` ra đúng mIoU chính.

**`final_eval.json`:** số chính = **mIoU student ở iteration cuối**; teacher và best-on-val chỉ tham khảo.

Eval chế độ `original` (toàn ảnh) như CCVC, AMP, sliding window khi OOM; ghi chế độ đã dùng.

**Checkpoint:** `last.pth`, `final.pth`, và teacher EMA tại mỗi mốc eval (`teacher_<iter>.pth`, chỉ state_dict), để sau này đo offline mà không phải train lại. In dung lượng `/kaggle/working` định kỳ; nếu thiếu chỗ thì chỉ giữ các mốc 2k, 6k, 10k, 20k và báo.

---

## 6. Giao diện `run.sh`

```bash
SPLIT=1_8            # 1_8 | 1_4 — một split mỗi lần
ORACLE=none          # none | o1 | o2 | o3
TRIAL=0              # 1 = chạy thử TRIAL_ITERS rồi eval một lần
TRIAL_ITERS=300
ITERS=20000          # chốt T = 20k (08/12)
EVAL_EVERY_ITERS=2000
SEED=0
SPLIT_SEED=0
TAU=0.95
EMA=0.99
LAMBDA_U=1.0
DATA_ROOT=""; PRETRAINED_DIR=""
OUT_ROOT=/kaggle/working/exp/oem_mt
```
- Thư mục: `$OUT_ROOT/<split>_s<SPLIT_SEED>/mt_<ORACLE>/it<ITERS>/seed<SEED>/`.
- Đã có `final_eval.json` thì bỏ qua, trừ khi `FORCE=1` (đổi tên thư mục cũ, không xóa).
- Resume đầy đủ (model, teacher, optimizer, GradScaler, iter, RNG). Cấu hình khác `config.json` thì dừng.
- **TRIAL** ghi `trial_report.json`: số ảnh, md5 file split, bảng thành phố seen/unseen, s/iter (trung vị, bỏ 20 iter đầu), VRAM đỉnh khi train/eval, thời gian một lần eval, và **dự kiến**: tổng thời gian = ITERS × s/iter + số lần eval × thời gian eval, số phiên Kaggle 12 giờ.
- **TRIAL còn đo chi phí mô hình** → `model_cost.json` (một lần, sau 300 iter):
  - số tham số student: tổng và có `requires_grad`;
  - GMACs bằng `fvcore` (`FlopCountAnalysis`) với đầu vào 1×3×512×512 và 1×3×1024×1024, mô hình ở `eval()`; ghi rõ là MACs (fvcore đếm một phép nhân-cộng là 1) và liệt kê các op fvcore bỏ qua;
  - FPS suy luận của student: batch 1, fp16 (AMP), 512 và 1024, 20 lần khởi động + 100 lần đo, có `torch.cuda.synchronize()`, ghi GPU;
  - VRAM đỉnh khi suy luận ở 1024;
  - nếu `fvcore` không cài được trên Kaggle thì ghi `null` kèm lý do, không dừng TRIAL.
- `tools/model_cost.py` chạy độc lập được với bất kỳ checkpoint hay kiến trúc nào (tham số `--arch`), để sau này đo cùng cách cho student nhẹ hơn và cho mô hình nền khi so sánh.
- `tools/collect_results.py`: gom mọi `final_eval.json` → `results_summary.csv` (split, oracle, iters, seed, mIoU student/teacher, seen/unseen, IoU lớp), và in Δ1 = O1 − B, Δ2 = O2 − B, Δmax = O3 − B cho từng split, chỉ khi các run cùng split/iters/seed.

---

## 7. Thứ tự chạy (Huan)

**Chốt (Huan, 08/12): T = 20000 cho mọi run.** Oracle không phụ thuộc kết quả B, nên chạy nối tiếp ngay, không chờ đọc B.

1. `SPLIT=1_8 TRIAL=1` → đọc `trial_report.json` (tính lại thời gian) và `model_cost.json` (tham số, GMACs, FPS của student).
2. Chạy lần lượt, mỗi run một phiên Kaggle, cùng `ITERS=20000`, theo thứ tự ưu tiên:
   1. `ORACLE=none` (B)
   2. `ORACLE=o3` (trần tổng Δmax)
   3. `ORACLE=o1` (trần bài toán 1)
   4. `ORACLE=o2` (trần bài toán 2)
3. **Điểm dừng sớm:** nếu Δmax = O3 − B (mIoU student, iteration cuối) < 1 điểm thì dừng, không chạy O1/O2, và báo Huan: trọng tài hoàn hảo cũng gần như không còn gì để cải thiện ở cấu hình này.
4. Lặp lại bước 1–3 cho `SPLIT=1_4`.
5. **Để sau (ablation, Huan quyết định khi có kết quả):** tăng T (ví dụ 40k) cho B và các oracle để xem dư địa thay đổi theo độ dài huấn luyện. Thư mục đã tách theo `it<ITERS>` nên không ghi đè kết quả 20k.

Không tách hai T4 thành hai run song song: batch sẽ đổi từ 4 + 4 xuống 2 + 2, không còn so được với B.

Ước lượng (từ CCVC 1/8: 22 giờ / 40.320 iter ≈ 1,96 s/iter; mean-teacher ước 0,3–0,5 lần → 0,6–1,0 s/iter; **thay bằng số TRIAL**): mỗi run 20k khoảng 3,3–5,6 giờ; 4 run một split khoảng 13–22 giờ, hai split khoảng 27–45 giờ. 20k iter ≈ 40 epoch ở 1/8 (504 iter/epoch), ≈ 46 epoch ở 1/4 (432 iter/epoch). Oracle tốn GPU như B vì là một lần train đầy đủ.

---

## 8. Kiểm thử của Claude Code (CPU, trước bàn giao)

1. Dữ liệu giả (32 ảnh train tên `<city>_<n>.tif`, 8 ảnh val, 1024×1024, nhãn 0..8) và `.pth` giả đúng key ResNet deep-stem.
2. Split: 1/8 ⊂ 1/4; không ảnh nào vừa có nhãn vừa không nhãn; bảng thành phố seen/unseen đúng.
3. `ORACLE=none`: không có tensor GT ẩn nào được tạo (assert); L_u bằng cài đặt nhân thẳng m (sai số ≤ 1e-6).
4. CutMix: hộp áp giống hệt lên ảnh, ŷ, κ, padding, gt (kiểm bằng ảnh tổng hợp có vùng màu biết trước).
5. `meta`: ánh xạ ngược một pixel crop về ảnh gốc đúng toạ độ sau scale/crop/flip.
6. O1/O2/O3 trên batch tổng hợp với ŷ và gt biết trước → w đúng bảng 4.2; pixel gt = 255 theo m_host.
7. Teacher: không có `requires_grad`; sau một bước, θ' = a·θ'_cũ + (1 − a)·θ.
8. `TRIAL=1, TRIAL_ITERS=5` → đủ trường; resume; `FORCE=1`; `collect_results.py`.
9. `model_cost.py` trên CPU với đầu vào nhỏ: số tham số khớp với tổng `numel()`; GMACs không âm; thiếu `fvcore` → ghi `null`, không lỗi. (FPS chỉ đo trên GPU.)
10. **Mô hình viết mới:** nạp `.pth` giả có đúng bộ key của ResNet-101 deep-stem → khớp 100%; in số key khớp/thiếu/thừa. Output DeepLabV3+ ở 512×512 có shape (B, 8, 512, 512); stride đầu ra backbone đúng OS16.
11. **mIoU viết mới:** so với cách tính thô bằng numpy (đếm ∩/∪ từng lớp trên toàn tập) trên dữ liệu ngẫu nhiên có pixel 255 → trùng khít; lớp không xuất hiện được xử lý đúng như mô tả trong README.
12. **Aug:** weak chỉ biến đổi hình học (ảnh và nhãn khớp nhau sau scale/crop/flip); strong không đổi hình học so với weak ngoài CutMix.

---

## 9. Phải dừng và hỏi lại

- Số ảnh đếm được khác với split CCVC đã có, hoặc md5 file split khác.
- Không tách được thành phố từ tên file.
- Trọng số khớp < 95% key.
- OOM với AMP + batch 2/GPU (không tự giảm crop/batch).
- B sụp lớp hoặc L_u NaN.
- Phát hiện chỗ nào phải dùng code không thuộc các nguồn nêu ở mục 0.1, hoặc license của một nguồn không rõ.
- Nạp `resnet101.pth` thật khớp < 95% key với ResNet viết mới.

## 10. Bàn giao

- Repo mới (đề xuất tên `mt_oem_arbiter`), lịch sử commit, `mt_oem.zip` cho Kaggle.
- `README_OEM_MT.md`: cách chạy, ý nghĩa biến bash, bảng siêu tham số + nguồn (mục 3).
- `PROVENANCE.md`: kết quả kiểm license (Bước 0, ngày kiểm); với **từng file** trong repo: viết mới / lấy từ đâu (repo, commit hash, license), đã sửa gì. Ghi rõ: upstream CCVC không có license nên không có file nào lấy từ đó.
- `KAGGLE_NOTEBOOK.md`.
- Kết quả kiểm thử mục 8.

## Tài liệu trích dẫn cho README
- Tarvainen, Valpola. Mean teachers are better role models. NeurIPS 2017.
- Sohn et al. FixMatch. NeurIPS 2020.
- Yang et al. Revisiting Weak-to-Strong Consistency in Semi-Supervised Semantic Segmentation (UniMatch). CVPR 2023.
- Yun et al. CutMix. ICCV 2019.
- Chen et al. Encoder-Decoder with Atrous Separable Convolution (DeepLabV3+). ECCV 2018.
- Wang et al. Conflict-Based Cross-View Consistency for Semi-Supervised Semantic Segmentation (CCVC). CVPR 2023.
- Xia et al. OpenEarthMap. WACV 2023.

(Venue/năm cần Huan kiểm lại trước khi đưa vào bài.)
