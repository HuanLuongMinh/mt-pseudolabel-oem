# PROVENANCE: nguồn gốc code và các quyết định (DAWF / TAU080 trên B)

23/12/2026. Spec: `notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md` (md5 ghi trong `config.json` của mỗi run).

## 1. Nguồn code

| Phần | Nguồn | Ghi chú |
|---|---|---|
| `mt_oem/`, `tools/`, `configs/`, `third_party/` | baseline B, repo `mt_oem_arbiter`, commit `7772bdbd712884b155bf7ce1353622be2420ef43`, lấy bằng `git archive` | **Không sửa dòng nào.** md5 từng file trong `B_VENDOR_MANIFEST.json`; test `tests_dawf/test_vendor_intact.py`. Nguồn gốc bên trong (UniMatch MIT, CCVC_Demo của Huan): xem PROVENANCE của B |
| `mt_dawf/threshold.py` | viết mới theo spec §4 | công thức A, B, C như `Offline/daw_offline/formulas.py` (code của Huan); nghiệm theo **dạng ổn định** của spec, không có eps |
| `mt_dawf/diag.py` (t\*_oracle, AUROC theo histogram 350 bin) | chép từ `Offline/daw_offline/hist.py` (code của Huan), có ghi nguồn trong file | lưới (4i+2, 4j+2) như `Offline/daw_offline/forward.py: grid()` |
| `dawf_tools/make_design.py` | chép logic `Offline/daw_offline/splits.py: make_design_confirm` | test so từng byte với hàm Offline |
| `dawf_tools/restore_output_dawf.py` | dựa trên `tools/restore_output.py` của B (chép, không import để sửa) | thêm `check/`, `session_status.json`; không bao giờ restore `mt_none` |
| `mt_dawf/train.py` | bản sao có kiểm soát của `mt_oem/engine/train.py: run()` | mọi chỗ khác B đánh dấu `# DAWF:` |
| `mt_dawf/context.py` | lớp con `DawfRunContext(RunContext)` | `save_last` viết lại để thêm khóa `dawf_state` |
| Phần còn lại của `mt_dawf/`, `dawf_tools/`, `tests_dawf/`, script `.sh` | viết mới | |
| `yuisuen/DAW` (`daw.py` @`3d1e093f8a8b04c1ad2fd28d17b827cdae1aae59`) | **chỉ đọc để đối chiếu, không chép** (repo không có license) | xem mục 2 |

## 2. Đối chiếu với `daw.py` @3d1e093 (spec §4.1, bắt buộc)

Đọc từ `https://raw.githubusercontent.com/yuisuen/DAW/3d1e093.../daw.py`. Số dòng là xấp xỉ.

| Điểm | `daw.py` | Spec / code này | Kết luận |
|---|---|---|---|
| **(a)** cập nhật t\* từ iteration đầu? | có: `update_prob_t` gọi mỗi iteration (~l.264), không có điều kiện epoch hay iteration; khởi tạo mean = 1/K, var = 0,5, thres = 0,95 (~l.380–391) | có, không warm-up; μ = 1/8, σ² = 0,5, t\* = 0,95 | **khớp** |
| **(b)** t\* dùng trong cùng iteration hay iteration sau? | cùng iteration: `update_prob_t` (~l.264) chạy **trước** các mask `conf >= thresh` (~l.267, 271, 275) | cùng iteration: ① trước ② | **khớp** |
| (c) mô hình cho κ trên ảnh có nhãn | **student**, train mode, `pred_x.detach()` (~l.261) | **teacher**, `eval()`, `no_grad`, cùng crop (spec §3 ①.2) | khác có chủ ý theo spec |
| (d1) gộp 2 GPU | all_reduce **mean và var rồi chia world_size**, tức trung bình các GPU (~l.450–472) | cộng (n, Σκ, Σκ²) fp64 rồi mới tính (spec §3 ①.4; ví dụ T2 coi cách trung bình theo GPU là sai) | khác có chủ ý theo spec |
| (d2) nhóm ít pixel | n < 10 → dùng lại mean/var đã lưu, tương đương không cập nhật (~l.440–467) | n < 10 → không cập nhật | khớp |
| (d3) EMA | 0,99 trên **phương sai**; var chia (n − 1 + 1e-8) | 0,99 trên phương sai; chia n − 1, không eps | khớp (trừ eps) |
| (e) Δ ≤ 0 | giữ t\* cũ, không kẹp (~l.491) | giữ t\* cũ, `n_delta_le0 += 1` | khớp |
| (e) eps | `/(2A + 1e-10)`, `+1e-8` trong ln (~l.484–488) | **không eps**; dùng dạng ổn định `t = -2C/(B+r) if B >= 0 else (-B+r)/(2A)` ở fp64 | khác có chủ ý theo spec §4 |
| (f) chuẩn hóa L_u | chia số pixel không phải 255 (~l.268) | chia \|Ω\| (pixel không phải padding), như B | khớp về bản chất |
| DA, trọng số mềm, `safe_thresh` | có | **không dùng** (spec §1) | ngoài phạm vi |

Vì (a) và (b) khớp spec, không cần dừng hỏi Huan.

## 3. Quyết định triển khai (ngoài phần spec đã ghi rõ)

1. **Dạng nghiệm ổn định.** Bằng đúng nghiệm (−B + √Δ)/(2A) về đại số; không phải biến thể mới (spec §4). Kết quả: T4 khớp đáp số tới khoảng 3e-16; trường hợp A = 0 cho trung điểm 0,75.
2. **A = 0 đúng tuyệt đối và B < 0.** Nghiệm được chọn nằm ở vô cực, nên coi như "không có nghiệm": giữ t\* cũ, tăng `n_delta_le0`.
3. **Phương sai batch hơi âm do sai số fp64** (Σκ² − n·μ² âm ở mức 1e-17) được đặt về 0. Phương sai dương không bị đụng tới.
4. **Thứ tự cập nhật.** EMA từng nhóm có n ≥ `MIN_GROUP`, sau đó **luôn** tính lại t\*. Khi cả hai nhóm bị bỏ qua, t\* tính lại từ thống kê không đổi, nên bằng t\* cũ (ví dụ T2).
5. **So sánh `conf >= float(t)`.** So ở float32 của tensor `conf`. Với `fixed` τ = 0,95, w trùng `m_host` của B từng bit (T7, T12).
6. **Teacher forward ảnh có nhãn.** Gọi `teacher_targets` của B (autocast như B, softmax fp32). Teacher ở `eval()` nên BN và trọng số không đổi (T10).
7. **Gọi nguyên `mt_losses` của B** với `tau = 0,95` (host). `frac_conf`, các vùng của eval và `per_image` vẫn tính theo 0,95 như B, nhờ đó so trực tiếp được với B.
8. **Thống kê bóng.** Run `fixed` vẫn chạy ① (cùng thứ tự collective như run `dawf`) và ghi t\*, nhưng không dùng. Test T10 kiểm loss không đổi khi bật hay tắt thống kê bóng.
9. **`all_reduce` thêm (sum_w, n_omega)** mỗi iteration, trên mọi rank, dùng cho cảnh báo `w_mean` liên tục ≥ 500 iteration.
10. **Log dày.** Mỗi 10 iteration khi it ≤ 1000, sau đó mỗi 50 như B. Cột `n_win`, `n_omega`, `sum_m`, `sum_w` cho phép gộp chính xác các dòng 10 iteration thành cửa sổ 50 iteration để so với B ở bước B.
11. **Bước B và C** chạy ở chế độ TRIAL của B (`TRIAL_ITERS=300`, `ITERS=20000` cho lịch lr), trong `check/`, không bao giờ trong thư mục run chính. Ngưỡng đạt của bước C (spec chỉ nói "có dạng giống bảng 4.1"):
    - **rơi:** min t\* trong 300 iteration < 0,6;
    - **tăng:** t\* cuối > min + 0,05, với điểm min đứng trước dòng cuối.

    Không đòi dòng log đầu tiên phải thấp, vì lúc đầu có thể μ₋ ≥ μ₊ khiến t\* bị kẹp ở 1,0 trong vài chục iteration (reviewer).
15. **`t_outside_mu`** = 1 nếu t\* ∉ [μ₋, μ₊] đúng theo spec. Khi μ₋ > μ₊ khoảng này rỗng, nên cờ = 1.
16. **Lỗi trong chẩn đoán** (trừ khi đã xử lý OOM) chỉ được ghi cảnh báo, không làm dừng run chính. Chẩn đoán không ảnh hưởng train, nên một ảnh probe hỏng không đáng để mất phiên 12 giờ.
12. **Chẩn đoán** chỉ chạy ở rank 0, với loader và generator riêng, lưu và khôi phục RNG toàn cục. Nếu thiếu VRAM khi forward ảnh nguyên thì chuyển sang sliding window và ghi lại chế độ đã dùng.
13. **Chống leak** (`mt_dawf/leakcheck.py`, `mt_dawf/probe_data.py`):
    - labeled, unlabeled và val rời nhau; md5 khớp B và offline;
    - `ds_u` dựng với `need_gt=False`, có assert;
    - probe là 50 ảnh đầu `design.txt`, ⊂ unlabeled; `confirm.txt` bị từ chối ở mọi lối vào;
    - báo cáo kiểm tra được nhúng vào `config.json` (`leak_checks`).
14. **Code snapshot.** Ngoài `code_snapshot.zip` của B, mỗi run ghi thêm `code_snapshot_dawf.zip`, vì snapshot của B không chứa `mt_dawf/`.

## 4. Điều chưa giải quyết / ghi chú

- Khi resume, `warnings.log` được cắt bỏ các dòng có iteration lớn hơn checkpoint, giống `train_log.csv`.
- `torchrun` không chạy trên bản torch Windows dùng để test local (thiếu libuv). Test T2 dùng 2 tiến trình gloo khởi động thủ công (`USE_LIBUV=0`). Trên Kaggle (Linux) dùng `torchrun` như B.
