# Spec: train DAWF và đối chứng τ = 0,80 trên baseline B (bàn giao Claude Code)

23/12/2026 · Huan duyệt trước khi giao (mục 12).

**Bộ ba file, đọc cùng nhau:**
1. Spec này.
2. Sơ đồ: `notes/MT_R101_DAWF_train_pipeline_VI.svg`. Mỗi khối có mã kiểm T1–T13.
3. Ví dụ có đáp số: `notes/MT_R101_DAWF_train-vi-du-nho.md`. Mỗi mã T ứng với một test.

Nền: `notes/spec-MT-R101-baseline-oracle-ban-giao-claude-code.md` (spec B), `notes/tong-hop-do-offline-DAW-tren-B.md` (kết quả offline).

> Sơ đồ và ví dụ cũ (`MT_R101_DAW_pipeline_VI.svg`, `MT_R101_DAW-vi-du-1-iteration.md`) có thêm DA. **Không dùng cho lần này.** Khi khác nhau, theo spec này.

---

## 1. Mục tiêu

| Run | Quy tắc trọng số | Trả lời câu hỏi |
|---|---|---|
| **DAWF** | w = 1[κ ≥ t\*], t\* cập nhật theo thời gian | DAWF có hơn B không? |
| **TAU080** | w = 1[κ ≥ 0,80], cố định | Nếu DAWF hơn B, công là của ngưỡng thích nghi hay chỉ do hạ ngưỡng? |

B **không chạy lại**: dùng kết quả đã có (code commit `7772bdbd712884b155bf7ce1353622be2420ef43`). Vì vậy code mới **không được làm đổi hành vi của B** (mục 7).

**Không làm trong spec này:** DA, trọng số mềm, sửa nhãn giả, R1, góc nhìn thứ hai, t\* thực nghiệm, seed thứ hai.

## 2. Nguyên tắc

1. Hai run mới chỉ khác B ở **trọng số w**. Split, seed, số iteration, augmentation, optimizer, λ_u, EMA teacher, eval: giữ nguyên spec B.
2. Hai run chạy **cùng một đường code**, chỉ khác `WEIGHT_RULE` và `TAU`.
3. Không chép code từ `yuisuen/DAW` (không có license), chỉ đọc để đối chiếu. Được dùng lại code tự viết trong `Offline/daw_offline/` (`formulas.py`, `hist.py`).
4. GT của ảnh không nhãn chỉ được đọc trong mô-đun chẩn đoán (mục 6), không bao giờ vào loss, trọng số hay việc chọn checkpoint.

## 3. Một iteration (theo sơ đồ)

**① Ảnh có nhãn**
1. Student forward x_l → L_sup, như B.
2. Teacher forward **cùng crop** x_l: `eval()`, `no_grad`, softmax ở fp32 → ŷ, κ.
3. Tách pixel, bỏ GT = 255: đúng (ŷ = y) → κ⁺; sai (ŷ ≠ y) → κ⁻. **[T1]**
4. Mỗi nhóm lấy (n, Σκ, Σκ²) ở **fp64**, `all_reduce` cộng qua 2 GPU, rồi mới tính μ̂ và phương sai không lệch (chia n − 1). **[T2]**
5. Nhóm có n < 10 **sau khi gộp**: không cập nhật μ, σ² của nhóm đó.
6. EMA: μ ← 0,99·μ + 0,01·μ̂; σ² ← 0,99·σ² + 0,01·σ̂². EMA trên **phương sai**, không phải độ lệch chuẩn. **[T3]**
7. Tính t\* (mục 4). **[T4]**

**② Ảnh không nhãn**
1. Teacher forward view weak → ŷ, κ, như B. Không có DA.
2. CutMix cùng hộp lên ảnh strong, ŷ, κ, mặt nạ padding, như B. **[T6]**
3. `weight_fn`: `fixed` → w = 1[κ ≥ TAU]; `dawf` → w = 1[κ ≥ t\*], t\* vừa tính ở ① **trong cùng iteration**. Padding: w = 0. **[T7]**

**③ Student và cập nhật**
1. L_u = (1/|Ω|) Σ w·CE(p^s, ŷ). Chia cho |Ω| (pixel không phải padding), **không** chia Σw. **[T8]**
2. L = L_sup + λ_u(t)·L_u → SGD → EMA teacher, như B. **[T9]**

**Thống kê bóng.** Run `fixed` cũng thực hiện đủ ①.2–①.7 và ghi log t\*, nhưng **không dùng** t\*. Nhờ vậy hai run cùng đường code, và ta thấy t\* của DAW sẽ ở đâu khi train bằng τ = 0,80.

## 4. Công thức t\*

Với σ² là phương sai, α = 1, C_lớp = 8:

- A = σ₊² − σ₋²
- B = 2(μ₊σ₋² − μ₋σ₊²)
- C = μ₋²σ₊² − μ₊²σ₋² + σ₊²σ₋²·ln(σ₋²/σ₊²)
- Δ = B² − 4AC; nghiệm t\* = (−B + √Δ)/(2A), kẹp vào [1/8, 1]
- Δ ≤ 0 → giữ t\* của iteration trước, tăng bộ đếm `n_delta_le0`

**Bắt buộc dùng dạng ổn định số.** Offline cho thấy A **đổi dấu** trong lúc train (10k: +0,0015; 20k: −0,0018), nên sẽ có lúc A ≈ 0 và công thức trên chia cho gần 0. Cùng nghiệm đó, viết lại:

```python
r = sqrt(delta)
t = -2*C / (B + r) if B >= 0 else (-B + r) / (2*A)
```

Tính ở fp64. Đây **không** phải biến thể mới: hai dạng bằng nhau về đại số. Không thêm eps như `daw.py`; ghi vào `PROVENANCE.md`.

**Khởi tạo:** μ₊ = μ₋ = 1/8; σ₊² = σ₋² = 0,5; t\* = 0,95.

### 4.1 Hành vi lúc khởi động: biết trước, không phải lỗi

Vì μ, σ² khởi tạo bằng giá trị giả, ngay iteration đầu t\* rơi từ 0,95 xuống khoảng **0,15**, tức là gần như dùng mọi pixel. Mô phỏng với thống kê cố định của B ở 2k **[T5]**:

| iteration | 1 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|
| t\* | 0,150 | 0,367 | 0,501 | 0,631 | 0,699 | 0,701 |

λ_u tăng dần trong 504 iteration đầu nên giảm bớt tác hại, nhưng không xóa hết (iteration 100: λ_u ≈ 0,2).

**Quyết định mặc định: giữ đúng như DAW**, vì đây là baseline. Không tự thêm warm-up hay hiệu chỉnh. Ghi log dày ở giai đoạn này (mục 6) để nếu DAWF kém, ta kiểm được có phải do khởi động hay không.

**Phải đối chiếu với `daw.py`** (commit `3d1e093f8a8b04c1ad2fd28d17b827cdae1aae59`) và ghi vào `PROVENANCE.md`: (a) DAW có cập nhật t\* ngay từ iteration đầu không; (b) t\* dùng trong cùng iteration hay iteration sau. Khác spec → dừng và hỏi Huan.

## 5. Giao diện

```bash
WEIGHT_RULE=dawf      # fixed | dawf
TAU=0.95              # chỉ dùng khi fixed
STATS_M=0.99          # EMA của mu, var
MIN_GROUP=10
SHADOW_STATS=1        # 1 = run fixed cũng tính t* để ghi log
DIAG_EVERY=500        # 0 = tắt
DIAG_N=50
ORACLE=none           # giữ nguyên; bắt buộc none trong spec này
SPLIT=1_8; SEED=0; SPLIT_SEED=0; ITERS=20000; EVAL_EVERY_ITERS=2000
```

- Chữ ký `weight_fn(y_hat, conf, m_host, meta, gt=None)` **giữ nguyên**. t\* đi qua một đối tượng trạng thái `ThresholdState`, không thêm tham số.
- `ORACLE != none` cùng `WEIGHT_RULE=dawf` → báo lỗi, dừng.
- Thư mục: `.../1_8_s0/mt_dawf/it20000/seed0/` và `.../1_8_s0/mt_tau080/it20000/seed0/`. Không ghi vào `mt_none`.
- `config.json` thêm các khóa mới và md5 của ba file (spec, sơ đồ, ví dụ).

**Checkpoint.** `last.pth` phải chứa thêm μ±, σ²±, t\*, các bộ đếm; resume phải khôi phục đúng **[T11]**. Lưu `teacher_<iter>.pth` như B, **tối thiểu 2k, 6k, 10k, 20k**: cần để đo lại vùng 1 và vùng 2 trên teacher mới.

## 6. Log và chẩn đoán

**`train_log.csv`** (mỗi 50 iteration như B; riêng run mới ghi **mỗi 10 iteration trong 1000 iteration đầu**), thêm cột:
`thr_used`, `t_star`, `mu_pos`, `var_pos`, `mu_neg`, `var_neg`, `n_pos`, `n_neg`, `n_delta_le0`, `n_clamped`, `n_skip_pos`, `n_skip_neg`, `t_outside_mu` (1 nếu t\* ngoài [μ₋, μ₊]).

**`diag_log.csv`** (mỗi `DIAG_EVERY` iteration + iteration cuối) **[T13]**:
- Tập probe: **50 ảnh đầu của `design.txt`** (md5 `313a5d98e2e83a57ec1d9551ef8b03f6`). Không dùng ảnh của `confirm.txt`.
- Teacher forward ảnh nguyên, chế độ `original`, lưới (4i+2, 4j+2), như phép đo offline.
- Ghi: tỉ lệ bốn vùng (ranh giới 0,95); E1, E2 tại ngưỡng đang dùng, tại 0,80 và 0,95; t\*_oracle; AUROC trong vùng κ < 0,95; precision của pixel được dùng, chung và theo từng lớp.
- Chạy ở rank 0, rank 1 chờ. Loader riêng, generator riêng: bật hay tắt chẩn đoán **không được làm đổi** thứ tự dữ liệu hay loss **[T10]**.

**`warnings.log`** (chỉ cảnh báo, không dừng), tính từ iteration 1000:
- t\* bị kẹp biên, hoặc Δ ≤ 0, liên tục ≥ 200 iteration;
- t\* ngoài [μ₋, μ₊] liên tục ≥ 200 iteration;
- `w_mean` > 0,98 hoặc < 0,02 liên tục ≥ 500 iteration.

**Eval:** như B (student và teacher, mỗi 2000 iteration, `per_image/eval_it*.npz`).

## 7. Kiểm thử, theo thứ tự

**Bước A. Test CPU.** Mỗi mã T một test, đáp số lấy từ khối JSON trong file ví dụ. Tên test chứa mã (`test_T04_...`). In bảng T1–T13 đạt/trượt.

| Mã | Khối trên sơ đồ | Kiểm gì |
|---|---|---|
| T1 | Tách pixel theo GT | đúng/sai, bỏ 255 |
| T2 | Gộp 2 GPU | gộp (n, Σκ, Σκ²) rồi mới tính phương sai; n < 10 thì bỏ qua |
| T3 | EMA | trên μ và σ² |
| T4 | t\* | đáp số ví dụ; 4 bộ thống kê thật của B; A ≈ 0; Δ ≤ 0 |
| T5 | Khởi động | quỹ đạo t\* bảng 4.1 |
| T6 | CutMix | ŷ, κ, padding cùng hộp |
| T7 | weight_fn | ba quy tắc, padding |
| T8 | L_u, L | chia \|Ω\|; pixel w = 0 không có gradient |
| T9 | EMA teacher | như B |
| T10 | Cách ly | teacher không đổi trọng số/BN sau forward x_l và probe; `weight_fn` không nhận GT; tắt/bật chẩn đoán và thống kê bóng cho loss giống hệt |
| T11 | Resume | chạy liền N bước = chạy, dừng, resume (cả μ, σ², t\*) |
| T12 | Hồi quy với B | `fixed`, τ = 0,95 cho loss giống hệt code commit `7772bdbd` trên CPU, dữ liệu giả, ≥ 20 bước |
| T13 | Chẩn đoán | bốn vùng và E1/E2 đúng đáp số |

T2 phải chạy thêm bằng 2 tiến trình `gloo` thật.

**Bước B. Hồi quy trên GPU.** `fixed`, `TAU=0.95`, 300 iteration, **giữ `ITERS=20000` cho lịch lr**, so với `train_log.csv` của B tại iteration 50, 100, …, 300. Dừng và báo nếu ở ≥ 2 mốc: L_sup lệch tương đối > 10%, hoặc `frac_conf` lệch > 0,02. In thêm phiên bản torch/CUDA so với `config.json` của B (torch `2.11.0+cu130`). GPU không tất định nên không đòi khớp tuyệt đối.

**Bước C. Chạy thử DAWF** 300 iteration: không NaN; t\* có dạng giống bảng 4.1 (rơi xuống thấp rồi tăng dần; **không cần** trùng số); s/iter, VRAM, dự kiến thời gian.

A, B, C đều đạt mới train chính.

## 8. Chạy trên Kaggle

```bash
STAGE=check  bash run_dawf.sh    # bước A, B, C
STAGE=dawf   bash run_dawf.sh    # run chính 1
STAGE=tau080 bash run_dawf.sh    # run chính 2
STAGE=all    bash run_dawf.sh    # check, đạt thì dawf rồi tau080
```

- 2×T4, một run dùng cả hai GPU, như B. Không tách hai run lên hai GPU.
- Thứ tự: **DAWF trước, TAU080 sau**.
- Thời gian ước tính: bốn run trước đi được khoảng 64.000 iteration trong 11 giờ, tức khoảng 0,62 s/iteration kể cả eval. Cộng forward ảnh có nhãn và chẩn đoán, mỗi run khoảng 3,5–4,5 giờ. **Thay bằng số đo ở bước C.** Nếu tổng vượt giới hạn phiên thì lưu và resume như B.
- OOM: dừng và báo, không tự giảm batch hay crop.

## 9. Cách đọc kết quả (ghi trước khi có số)

**Số chính:** trung bình mIoU **student** ở 16k, 18k, 20k. Mốc đã có: B = **57,93**; O2 (trần khi biết GT) = 60,64. Số phụ: mIoU student ở 20k (B = 58,40).

Áp dụng cho cả ba hiệu DAWF − B, TAU080 − B, DAWF − TAU080:

| \|Δ\| | Đọc là |
|---|---|
| > 1,8 | khác biệt rõ |
| 0,5 đến 1,8 | vùng xám: cần thêm seed trước khi kết luận |
| < 0,5 | không khác |

| Kết quả | Ý nghĩa | Bước tiếp |
|---|---|---|
| DAWF hơn B, và hơn TAU080 | ngưỡng thích nghi có giá trị | DAWF làm host cho giải pháp của Huan |
| Cả hai hơn B, ngang nhau | lợi ích đến từ hạ ngưỡng | dùng τ = 0,80 làm host (đơn giản hơn); không viết "DAW cải thiện" |
| TAU080 hơn DAWF | t\* thích nghi không giúp ở đây | xem log khởi động và t\*; τ = 0,80 làm host |
| Cả hai không hơn B | thêm pixel không đủ, nhãn sai triệt tiêu lợi ích | củng cố lý do cho R1 / góc nhìn thứ hai |
| Cả hai kém B | nhãn sai gây hại | như trên; xem lớp nào giảm |

Báo kèm: IoU từng lớp (chú ý Bareland), KTC 95% bootstrap ghép cặp theo ảnh val từ `per_image/`. KTC này chỉ phản ánh việc chọn ảnh val, không phản ánh dao động giữa các seed. **Một seed: mọi kết luận là thăm dò.**

## 10. Dừng và hỏi Huan

- Test T bất kỳ trượt, hoặc bước B vượt ngưỡng.
- md5 split hoặc `design.txt` khác; thiếu `resnet101.pth`.
- `daw.py` khác spec ở điểm chưa ghi.
- Loss NaN/Inf; OOM.
- Phải sửa phần code dùng chung với B ngoài ổ cắm trọng số và thống kê.

Không tự chỉnh siêu tham số để kết quả đẹp hơn.

## 11. Gửi lại cho Huan

Với mỗi run: `config.json`, `train_log.csv`, `diag_log.csv`, `warnings.log`, `eval_log.csv`, `final_eval.json`, `per_image/`, `log.txt`; các `teacher_<iter>.pth` để lại trong output Kaggle. Kèm bảng T1–T13, báo cáo bước B và C, `PROVENANCE.md`, `results_summary.csv` có B, DAWF, TAU080.

## 12. Huan xác nhận trước khi giao

| Điểm | Mặc định trong spec |
|---|---|
| Khởi động t\* | giữ đúng DAW, không warm-up (mục 4.1) |
| Ngưỡng đọc kết quả | 0,5 và 1,8, trung bình 3 mốc cuối (đã chốt 21/12); áp dụng thêm cho DAWF − TAU080 |
| Tập probe | 50 ảnh đầu của `design.txt` |
| Thứ tự | DAWF rồi TAU080, cùng phiên nếu đủ giờ |
