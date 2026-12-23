# DESIGN: hợp đồng giữa các module (dành cho các agent phát triển)

Repo này = **B nguyên vẹn** (`mt_oem/`, `tools/`, `configs/`, `third_party/` lấy bằng `git archive 7772bdbd`, md5 trong
`B_VENDOR_MANIFEST.json`) + **code mới** trong `mt_dawf/`, `dawf_tools/`, `tests_dawf/`, `run_dawf.sh`, `dryrun_dawf.sh`.

**Luật cứng**
1. KHÔNG sửa bất kỳ file nào có trong `B_VENDOR_MANIFEST.json`. Test `tests_dawf/test_vendor_intact.py` kiểm md5.
2. KHÔNG sửa gì trong `../mt_oem_arbiter/` hay `../Offline/` (chỉ đọc).
3. Spec gốc: `notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md` (gọi tắt "spec"), sơ đồ
   `notes/MT_R101_DAWF_train_pipeline_VI.svg`, ví dụ có đáp số `notes/MT_R101_DAWF_train-vi-du-nho.md` (khối JSON cuối).
4. Không chép code từ `yuisuen/DAW` (không license). Được chép code tự viết từ `../Offline/daw_offline/` (ghi nguồn).
5. GT ảnh không nhãn chỉ đọc trong `mt_dawf/diag.py`. Không bao giờ vào loss, w, t*, chọn checkpoint.
6. Mọi file `.sh` LF, chạy được bằng bash trên Kaggle (Linux) và Git-Bash (Windows, CPU test).

## 1. Một iteration (mt_dawf/losses.py: `dawf_step`)
```
① lab = labeled_teacher_stats(teacher, x_l, y_l, amp)         # dùng mt_oem.engine.losses.teacher_targets (eval, no_grad, softmax fp32)
   moments = group_moments(conf, y_hat, y_l)                   # fp64 tensor [n+, Σκ+, Σκ²+, n-, Σκ-, Σκ²-]; bỏ y_l==255
   moments = all_reduce_sum(moments, di)                       # MỌI rank, MỌI iteration, cả run fixed (SHADOW_STATS=1)
   state.update(moments)                                       # n<MIN_GROUP -> bỏ nhóm; EMA μ, σ²; tính t* (dạng ổn định)
② loss_sup, loss_u, aux = mt_oem.engine.losses.mt_losses(student, teacher, batch_l, batch_u, rule_fn, tau=0.95, amp, device)
   # GỌI NGUYÊN HÀM CỦA B. rule_fn là object callable có thuộc tính weight_name, needs_gt=False, version,
   # đọc state.t (dawf) hoặc TAU (fixed). tau=0.95 truyền vào B giữ nguyên ý nghĩa m_host/frac_conf như B.
```
Khi `SHADOW_STATS=0` và `WEIGHT_RULE=fixed` thì bỏ qua ① hoàn toàn (dùng cho test T10: loss phải giống hệt).

## 2. mt_dawf/threshold.py (thuần, không phụ thuộc torch.distributed)
```python
NCLASS = 8
def group_moments(conf, y_hat, y, ignore=255) -> torch.Tensor  # float64 shape (6,): n+,s1+,s2+,n-,s1-,s2-
def moments_to_stats(n, s1, s2) -> (mu, var_unbiased) | None   # None nếu n < 2
def tstar_stable(mu_p, var_p, mu_n, var_n, nclass=8, alpha=1.0) -> dict
    # A,B,C,delta theo spec §4; delta<=0 -> {'ok':False}; r=sqrt(delta);
    # t = -2C/(B+r) if B>=0 else (-B+r)/(2A); kẹp [1/nclass, 1] -> 'clamped'; fp64; không eps
class ThresholdState:
    __init__(nclass=8, m=0.99, min_group=10, init_mu=1/nclass, init_var=0.5, init_t=0.95)
    fields: mu_pos, var_pos, mu_neg, var_neg, t, n_updates, n_delta_le0, n_clamped, n_skip_pos, n_skip_neg,
            last_n_pos, last_n_neg, t_outside_mu (0/1 cho iteration cuối)
    update(moments6) -> dict   # cập nhật nhóm có n>=min_group; tính t*; Δ<=0 giữ t cũ, n_delta_le0 += 1
    state_dict() / load_state_dict(d)   # cho last.pth (T11)
```
Thứ tự trong update: (1) mỗi nhóm n>=min_group: μ ← m·μ + (1−m)·μ̂ ; σ² ← m·σ² + (1−m)·σ̂² (riêng từng nhóm);
(2) LUÔN tính lại t* từ (μ±, σ²±) hiện tại (kể cả khi cả hai nhóm bị bỏ: t* giữ nguyên nếu thống kê không đổi —
ví dụ T2 `t_if_min_group_10` = old t). *(Ghi: nếu đối chiếu daw.py cho thấy khác, ghi PROVENANCE và hỏi Huan.)*

## 3. mt_dawf/rules.py
```python
class FixedRule:  weight_name='fixed', needs_gt=False, version='dawf1'; __call__(y_hat, conf, m_host, meta) -> (conf >= tau).float()
class DawfRule:   weight_name='dawf',  needs_gt=False, version='dawf1'; giữ tham chiếu ThresholdState; -> (conf >= state.t).float()
def make_rule(weight_rule, tau, state)
```
Chữ ký socket của B giữ nguyên `weight_fn(y_hat, conf, m_host, meta, gt=None)`; padding do `apply_weight_fn` của B ép 0.
`fixed` với TAU=0.95 phải cho w == m_host bit-by-bit (T12).
So sánh `conf >= t`: conf là float32; t là float python (fp64) → ép `torch.tensor(t, dtype=conf.dtype)`? KHÔNG: dùng
`conf >= float(t)` (PyTorch so sánh scalar ở độ chính xác của tensor). Ghi rõ trong code và test biên.

## 4. Giao diện chạy (env → CLI), run dir
Env (run_dawf.sh) → flags `python -m mt_dawf.train`:
`WEIGHT_RULE(fixed|dawf) TAU STATS_M MIN_GROUP SHADOW_STATS DIAG_EVERY DIAG_N ORACLE(=none bắt buộc) SPLIT SEED SPLIT_SEED
ITERS EVAL_EVERY_ITERS` + tất cả flag của B (mt_dawf/train.py tái dùng parse_args của B rồi thêm flag mới).
Run dir: `$OUT_ROOT/1_8_s0/mt_<RUN_NAME>/it<ITERS>/seed<SEED>/` với RUN_NAME = `dawf` (WEIGHT_RULE=dawf) hoặc
`tau080` (fixed, TAU=0.80); fixed TAU=0.95 (hồi quy) → `fixed095` (chỉ dùng trong check). Không bao giờ `mt_none`.
`ORACLE != none` → lỗi (exit 2).
`config.json` thêm: weight_rule, tau_rule, stats_m, min_group, shadow_stats, diag_every, diag_n, init_*,
md5 của 3 file notes, design_md5, b_vendor_manifest_md5. Các khóa ảnh hưởng tối ưu → thêm vào RESUME_KEYS (bản sao
trong context mới, KHÔNG sửa B).

## 5. Log (mt_dawf/context.py: DawfRunContext(RunContext))
- `train_log.csv` = cột B + `thr_used, t_star, mu_pos, var_pos, mu_neg, var_neg, n_pos, n_neg, n_delta_le0, n_clamped,
  n_skip_pos, n_skip_neg, t_outside_mu` + **`n_omega, sum_m, sum_w`** (tổng thô của cửa sổ, để gộp cửa sổ 10 → 50
  chính xác khi so với B ở bước B). Ghi mỗi 10 iteration khi it ≤ 1000, mỗi 50 sau đó (log_every của B).
  Giá trị trạng thái = ảnh chụp tại iteration ghi; n_pos/n_neg = tổng toàn cục cộng dồn trong cửa sổ.
- `warnings.log` (rank 0, từ iteration 1000): kẹp biên hoặc Δ≤0 liên tục ≥200; t* ngoài [μ−,μ+] liên tục ≥200;
  w_mean>0.98 hoặc <0.02 liên tục ≥500 (w_mean từng iteration = sum_w/n_omega toàn cục — cần all_reduce
  rẻ: gộp 2 số này VÀO CÙNG vector moments của ① iteration sau? KHÔNG — đơn giản: all_reduce riêng 2 số mỗi iteration
  sau mt_losses, trên mọi rank). Bộ đếm chuỗi lưu vào last.pth.
- `last.pth` thêm khóa `dawf_state` (ThresholdState.state_dict() + bộ đếm warnings). Resume khôi phục (T11).
- `teacher_<iter>.pth`: như B (2k, 6k, 10k, 20k luôn giữ).

## 6. Chẩn đoán (mt_dawf/diag.py) – rank 0, mỗi DIAG_EVERY + iteration cuối
Probe = 50 ảnh đầu `design.txt` (md5 `313a5d98e2e83a57ec1d9551ef8b03f6`), `OEMDataset(..., 'val', probe_list)`
(chế độ val đọc ảnh nguyên + GT), DataLoader riêng (num_workers=0, không shuffle), lưu/khôi phục RNG toàn cục
quanh lần chạy. Teacher `predict_prob(..., 'original')` → lưới `[..., 2::4, 2::4]`. Ghi `diag_log.csv`:
`iter, thr_used, t_star, zone_conf_right, zone_unconf_right(=vùng1), zone_unconf_wrong(=vùng2), zone_conf_wrong(=vùng3)`
(ranh giới 0.95), `E1/E2 @thr_used, @0.80, @0.95`, `t_oracle`, `auroc_U` (κ<0.95), `prec_used` + `prec_used_<lớp>`.
Rank khác chờ ở barrier. Bật/tắt diag không đổi loss (T10).

## 7. Script
- `run_dawf.sh`: `STAGE=check|dawf|tau080|all` (mặc định all). Tự: setup (tái dùng hàm trong tools/common.sh của B
  qua `source`, hoặc bản sao trong dawf_tools/common_dawf.sh), restore output phiên trước, find inputs, md5, rồi stage.
  check = A (CPU tests T1–T13) + B (fixed 0.95, 300 it, ITERS=20000 cho lịch lr) + C (dawf 300 it) → `check_passed.json`.
  Stage đã có `final_eval.json` → bỏ qua. Exit 3 = hết giờ phiên, in hướng dẫn Save Version lại.
- `dryrun_dawf.sh`: không cần GPU thật vẫn chạy được (CPU fake data khi `DRYRUN_FAKE=1`); trên Kaggle: kiểm inputs,
  test CPU, 30 it hồi quy + 30 it dawf ra `/kaggle/working/dryrun/`, in ĐẠT/TRƯỢT. Không ghi vào exp/.
