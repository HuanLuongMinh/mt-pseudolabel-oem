# dawf_train: gắn ngưỡng DAW (DAWF) và đối chứng τ = 0,80 vào baseline mean-teacher B

Bài toán: phân đoạn ngữ nghĩa bán giám sát trên **OpenEarthMap**.
- 8 lớp. Split 1/8: 287 ảnh có nhãn, 2016 ảnh không nhãn, 384 ảnh val.
- Mô hình mean-teacher **DeepLabV3+ / ResNet-101**, 20.000 iteration, 2×T4 trên Kaggle.

Repo này chỉ thêm **một thứ** vào baseline B: **cách đặt trọng số cho pixel nhãn giả**.
Mọi thứ còn lại giữ nguyên như B: split, seed, augmentation, CutMix, optimizer, λ_u, EMA teacher, eval.

> - Spec: `notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md`
> - Sơ đồ: `notes/MT_R101_DAWF_train_pipeline_VI.svg`
> - Ví dụ có đáp số: `notes/MT_R101_DAWF_train-vi-du-nho.md`
> - **Chạy trên Kaggle: [HUONG_DAN_KAGGLE.md](HUONG_DAN_KAGGLE.md)**
> - Nguồn gốc code: [PROVENANCE.md](PROVENANCE.md). Kiểm thử: [TEST_REPORT.md](TEST_REPORT.md)

---

## 1. Vấn đề

Ở baseline B, với mỗi pixel không nhãn, teacher cho nhãn giả ŷ = argmax p và độ tự tin κ = max p.
Student chỉ học các pixel có **κ ≥ τ = 0,95** (quy tắc của FixMatch/UniMatch).

Đo offline trên teacher của B (thư mục `Offline/`, các mốc 2k–20k) cho thấy ngưỡng cố định này gây hai vấn đề:
- Nó bỏ phí rất nhiều nhãn giả **đúng**: **vùng 1**, không tự tin mà đúng.
- Nếu hạ ngưỡng thì lại kéo theo nhãn giả **sai**: **vùng 2**, không tự tin và sai.

Câu hỏi đặt ra: nên đặt ngưỡng ở đâu, và ngưỡng có nên **thay đổi theo quá trình train** không?

**DAW** (Distribution-Aware Weighting) trả lời bằng ảnh có nhãn. Trên pixel có nhãn ta biết teacher đúng hay sai,
nên có thể mô hình hai phân phối độ tự tin:

- κ⁺ = độ tự tin khi teacher **đúng**, xấp xỉ N(μ₊, σ₊²)
- κ⁻ = độ tự tin khi teacher **sai**, xấp xỉ N(μ₋, σ₋²)

Ngưỡng **t\*** là giao điểm của hai mật độ trên. **DAWF** là dạng cứng: w = 1[κ ≥ t\*].
DAW gốc có thêm DA và trọng số mềm; spec này không dùng hai phần đó.

## 2. Trọng tâm: DAW được gắn vào mean-teacher như thế nào

Một iteration gồm ba khối ①②③ theo sơ đồ. Mã T là mã test tương ứng.

```
① ẢNH CÓ NHÃN x_l (đúng crop mà student dùng để tính L_sup)
   teacher f_θ' (eval, no_grad, softmax fp32) → ŷ, κ                               [T10: teacher không đổi]
   tách theo GT:  ŷ = y → κ⁺ ;  ŷ ≠ y → κ⁻ ;  bỏ GT = 255                             [T1]
   mỗi GPU (n, Σκ, Σκ²) ở fp64 → all_reduce cộng 2 GPU → μ̂, σ̂² (chia n − 1)         [T2]
   nhóm có n < 10 → không cập nhật
   EMA 0,99 trên μ và trên PHƯƠNG SAI σ²                                              [T3]
   t* = giao điểm N(μ₊,σ₊²) và N(μ₋,σ₋²), dạng ổn định số, kẹp [1/8, 1]               [T4]
   (Δ ≤ 0 → giữ t* cũ)

② ẢNH KHÔNG NHÃN: teacher trên view weak → ŷ, κ ; CutMix cùng hộp cho ŷ, κ, padding   [T6]  (như B)
   weight_fn:  fixed → w = 1[κ ≥ TAU]     dawf → w = 1[κ ≥ t*]  (t* từ ① CỦA CHÍNH iteration này)  [T7]
   padding → w = 0

③ L_u = (1/|Ω|) Σ w·CE(p_s, ŷ)   (|Ω| = số pixel không phải padding, KHÔNG chia Σw)    [T8]  (như B)
   L = L_sup + λ_u(t)·L_u → SGD → EMA teacher                                         [T9]  (như B)
```

Cách giữ nguyên B:

- `mt_oem/`, `tools/`, `configs/` là code B ở commit `7772bdbd`, chép nguyên và **không sửa dòng nào**.
  md5 từng file nằm trong `B_VENDOR_MANIFEST.json`, có test kiểm.
- Bước mới `mt_dawf/losses.py` làm ① trước, rồi **gọi nguyên hàm `mt_losses()` của B** với quy tắc trọng số mới.
  - Quy tắc mới cắm vào ổ cắm có sẵn của B, `weight_fn(y_hat, conf, m_host, meta)`, chữ ký giữ nguyên.
  - t\* được truyền qua một đối tượng `ThresholdState`.
- `fixed` với TAU = 0,95 tái lập đúng B. Test T12 kiểm trên CPU (≥ 20 bước, giống hệt); bước B kiểm trên GPU (300 iteration).
- Run `fixed` vẫn tính t\* nhưng không dùng (**thống kê bóng**). Nhờ vậy hai run chạy cùng đường code, và ta biết t\* của DAW sẽ ở đâu khi train bằng τ = 0,80.

## 3. Hai run

| Run | Quy tắc | Trả lời câu hỏi |
|---|---|---|
| **DAWF** | w = 1[κ ≥ t\*], t\* cập nhật mỗi iteration | DAWF có hơn B không? |
| **TAU080** | w = 1[κ ≥ 0,80], cố định | Nếu DAWF hơn B, công là của ngưỡng **thích nghi** hay chỉ do **hạ ngưỡng**? |

B **không chạy lại**; dùng kết quả đã có:
- trung bình mIoU student ở 16k, 18k, 20k = **57,93**;
- mIoU student ở 20k = 58,40;
- trần khi biết GT: O2 = 60,64.

## 4. Hành vi lúc khởi động: biết trước, không phải lỗi

μ và σ² được khởi tạo bằng giá trị giả: μ = 1/8, σ² = 0,5.
- Ở iteration 1, t\* rơi từ 0,95 xuống khoảng **0,15**.
- Sau đó tăng dần: 0,37 ở iteration 50; 0,50 ở 100; 0,63 ở 200; 0,70 từ khoảng 500.

Đây là hành vi gốc của DAW. Ta giữ nguyên và ghi log dày (mỗi 10 iteration trong 1000 iteration đầu) để kiểm lại sau.

## 5. Các chốt an toàn

- **Chống leak dữ liệu:**
  - GT của ảnh không nhãn chỉ được đọc trong mô-đun chẩn đoán, trên 50 ảnh probe đầu của `design.txt`.
  - GT đó không bao giờ vào loss, trọng số, t\* hay việc chọn checkpoint.
  - Không bao giờ đọc `confirm.txt`.
  - labeled, unlabeled và val được kiểm là rời nhau, md5 khớp với B và với phép đo offline.
  - Không chọn checkpoint "tốt nhất trên val".
- **Resume qua nhiều phiên Kaggle:**
  - `last.pth` chứa model, optimizer, RNG, μ±, σ²±, t\* và các bộ đếm.
  - Trước khi hết giờ phiên, code tự lưu và thoát với mã 3.
  - Lần "Save Version" sau (có gắn output phiên trước làm input) tự khôi phục bản đi xa nhất rồi chạy tiếp; stage đã xong được bỏ qua.
- **Dừng thay vì đoán:**
  - Dừng khi có test trượt, hồi quy lệch B, NaN/Inf, OOM, hoặc md5 sai.
  - Không tự giảm batch, crop hay chỉnh siêu tham số.

## 6. Cấu trúc thư mục

```
mt_oem/ tools/ configs/ third_party/   baseline B @7772bdbd (chép nguyên, chỉ đọc)
mt_dawf/                               code mới: threshold, rules, thống kê ảnh có nhãn, bước train, run context, chẩn đoán, train, viz
dawf_tools/                            tìm input, design.txt, restore, hồi quy với B, kiểm bước C, tổng hợp kết quả
tests_dawf/                            test CPU T1–T13 + chống leak + hình
run_dawf.sh                            FILE CHẠY DUY NHẤT: STAGE=check|dawf|tau080|all
dryrun_dawf.sh                         kiểm tra lần đầu trước khi Save Version
notes/                                 spec, sơ đồ, ví dụ (md5 ghi vào config.json)
.claude/agents/                        vai trò các agent phát triển (data, core, tester, reviewer, viz)
```

## 7. Chạy nhanh

```bash
# máy local / CPU
bash tests_dawf/run_cpu_tests.sh          # bảng T1–T13
DRYRUN_FAKE=1 bash dryrun_dawf.sh          # toàn bộ pipeline trên dữ liệu giả

# Kaggle (2×T4): xem HUONG_DAN_KAGGLE.md
bash dryrun_dawf.sh                        # lần đầu, chạy tương tác
STAGE=all bash run_dawf.sh                 # Save Version (chạy nền)
```

## 8. Cách đọc kết quả (ghi trước khi có số)

**Số chính:** trung bình mIoU **student** ở 16k, 18k, 20k. Áp dụng cho cả ba hiệu DAWF − B, TAU080 − B và DAWF − TAU080:

| \|Δ\| | Đọc là |
|---|---|
| > 1,8 | khác biệt rõ |
| 0,5 đến 1,8 | vùng xám: cần thêm seed |
| < 0,5 | không khác |

`results_summary.md` có thêm IoU từng lớp (chú ý Bareland) và KTC 95% bootstrap ghép cặp theo ảnh val.
**Một seed: mọi kết luận là thăm dò.**
