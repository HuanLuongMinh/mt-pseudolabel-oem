# Hướng dẫn chạy DAWF và TAU080 trên Kaggle

Tài liệu đi từng bước: chuẩn bị repo GitHub, tạo notebook, chạy thử (dry-run), chạy thật (Save Version), resume khi hết giờ, và lấy kết quả.
Spec: `notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md` §7, §8. Tổng quan dự án: [README.md](README.md).

---

## 0. Tóm tắt nhanh

| Lần | Chế độ notebook | Lệnh | Mục đích |
|---|---|---|---|
| 1 | Interactive (Edit) | `bash dryrun_dawf.sh` | kiểm mọi thứ, khoảng 30–45 phút (riêng test CPU mất 15–25 phút trên 4 nhân CPU của Kaggle); phải in `DRY RUN: ĐẠT` |
| 2 | **Save Version** (Save & Run All) | `STAGE=all bash run_dawf.sh` | check A/B/C → DAWF → TAU080 → tổng hợp |
| 3, 4, … (nếu hết giờ) | Save Version | **đúng lệnh cũ** | gắn output version trước làm input; code tự tìm và chạy tiếp |

---

## 1. Đưa code lên GitHub (làm một lần, trên máy bạn)

```bash
cd d:/Claude/arbiter-EMA-Teacher/dawf_train
git init && git add -A && git commit -m "DAWF / TAU080 on baseline B"
git branch -M main
git remote add origin https://github.com/HuanLuongMinh/mt-pseudolabel-oem.git
git push -u origin main
```

- File `.gitattributes` ép mọi file text về **LF**. Đây là điều kiện để script bash chạy được trên Kaggle (Linux) và để md5 của code B khớp `B_VENDOR_MANIFEST.json`.
  - Nếu bạn đã lỡ commit khi chưa có `.gitattributes`, chạy `git add --renormalize . && git commit`.
- `.gitignore` đã loại `test_work/`, `dryrun/`, `*.pth`, `*.zip`. **Không đưa dữ liệu hay checkpoint lên GitHub.**
- Nên ghi lại commit hash, ví dụ `git rev-parse HEAD`, để ghim code khi chạy (mục 3, ô 2).

## 2. Tạo notebook Kaggle

### 2.1 Cài đặt (thanh bên phải, mục *Session options*)

- **Accelerator:** `GPU T4 x2`. Bắt buộc: một run dùng cả 2 GPU như B.
- **Internet:** `On`. Cần để `git clone`; nếu thiếu thư viện thì cũng cần để `pip install`.
- **Persistence:** không cần.

### 2.2 Gắn input (*Add Input*)

| Input | Tìm ở đâu | Dùng cho |
|---|---|---|
| Dữ liệu OEM | Datasets → `aletbm/global-land-cover-mapping-openearthmap` | ảnh và nhãn |
| `model_lab` | Datasets → dataset chứa `resnet101.pth` (đã dùng cho B) | backbone pretrained |
| Output của B | Notebooks → `huanluong/arbiter-baseline2` (output của version đã train B) | `partitions/oem/1_8_s0`, `val.txt`, `train_log.csv` và `config.json` của B (cho bước B), `per_image/` (cho KTC bootstrap) |
| *(không bắt buộc)* Output đo offline | notebook đo offline có `offline_daw/splits/design.txt` | lấy sẵn `design.txt`; nếu không gắn, code tự dựng lại và kiểm md5 `313a5d98…` |

Code tự tìm các input này dưới `/kaggle/input`, theo cả hai kiểu đường dẫn `datasets/<owner>/<slug>` và `notebooks/<owner>/<slug>`. Bạn không cần sửa đường dẫn.
- Nếu thiếu input hoặc md5 sai, script dừng và in `DỪNG, hỏi Huan (spec 10)`.

## 3. Các ô (cell) của notebook

**Ô 1: lấy code.** Code được clone vào `/tmp`, không nằm trong output.

```python
REPO_URL = "https://github.com/HuanLuongMinh/mt-pseudolabel-oem.git"
COMMIT   = ""            # để trống = bản mới nhất của main; nên điền hash để ghim code
!rm -rf /tmp/dawf_train && git clone -q {REPO_URL} /tmp/dawf_train
if COMMIT:
    !cd /tmp/dawf_train && git checkout -q {COMMIT}
!cd /tmp/dawf_train && git log -1 --format='code commit %H  %s' && nvidia-smi -L && ls /kaggle/input
```

**Ô 2: chọn chế độ rồi chạy.** Chỉ cần đổi `MODE`.

```python
MODE = "dryrun"          # "dryrun" lần đầu (interactive) | "all" khi Save Version
import subprocess
cmd = {"dryrun": "bash dryrun_dawf.sh",
       "all":    "STAGE=all bash run_dawf.sh"}[MODE]
log = "/kaggle/working/dryrun.log" if MODE == "dryrun" else "/kaggle/working/run_dawf.log"
rc = subprocess.call(f"cd /tmp/dawf_train && {cmd} 2>&1 | tee -a {log}; exit ${{PIPESTATUS[0]}}",
                     shell=True, executable="/bin/bash")
print("EXIT CODE", rc)
```

**Ô 3: xem nhanh trạng thái** (chạy được bất cứ lúc nào).

```python
!cat /kaggle/working/session_status.json 2>/dev/null; echo
!cat /kaggle/working/check/check_passed.json 2>/dev/null | head -n 40
!ls /kaggle/working/exp/oem_mt/1_8_s0/*/it20000/seed0/ 2>/dev/null
!cat /kaggle/working/results_dawf/results_summary.md 2>/dev/null
```

## 4. Lần 1: dry-run (interactive, trước khi Save Version)

1. Bấm **Edit** notebook. Chạy ô 1, rồi chạy ô 2 với `MODE = "dryrun"`.
2. `dryrun_dawf.sh` làm lần lượt (chỉ ghi vào `/kaggle/working/dryrun/`, không đụng `exp/` hay `check/`):
   - tìm input và kiểm md5: labeled `558e4e14…`, unlabeled `ccf98102…`, val (theo B), `design.txt` `313a5d98…`;
   - kiểm `resnet101.pth`;
   - dựng danh sách probe (50 ảnh đầu `design.txt`) và kiểm an toàn: thuộc unlabeled, không trùng labeled hay val, không phải `confirm.txt`;
   - chạy test CPU T1–T13 cùng các test chống leak và test hình;
   - chạy `fixed` τ = 0,95 trong 30 iteration trên **2 GPU thật** (torchrun);
   - chạy `dawf` 15 iteration, **dừng, resume** đến 30: kiểm `last.pth` và việc khôi phục μ, σ², t\*;
   - chạy chẩn đoán (`diag_log.csv`) và vẽ hình; in quỹ đạo t\* của 30 iteration (chỉ cảnh báo, không chặn);
   - chạy **bản thu nhỏ của chính `run_dawf.sh STAGE=check`** (50 iteration): đi qua cài đặt, md5 code, chế độ trial, eval, lưu teacher, so `train_log.csv` **thật** của B (bước B), kiểm dạng t\* (bước C). Tất cả ghi trong `dryrun/`;
   - thử `restore_output_dawf.py --dry_run` (chỉ liệt kê, không chép);
   - thử `collect_results_dawf.py` với `per_image/` thật của B. Nếu bước này lỗi thì chỉ in cảnh báo.
3. Cuối cùng phải thấy dòng **`DRY RUN: ĐẠT`** và mỗi mục in `ĐẠT`. Nếu có `TRƯỢT`, xem file log được chỉ ra (ví dụ `/kaggle/working/dryrun/dawf_b.log`) và gửi cho Huan. **Không Save Version khi dry-run chưa ĐẠT.**
4. Sau khi ĐẠT, đổi `MODE = "all"`. Không cần xóa `/kaggle/working/dryrun`, vì Save Version chạy trong một máy mới.

## 5. Lần 2: Save Version (chạy thật)

Bấm **Save Version** → **Save & Run All (Commit)**. `run_dawf.sh` chạy theo một trình tự duy nhất:

1. **setup:** cài thư viện nếu thiếu (`tifffile`, `matplotlib`, `pyyaml`), kiểm GPU.
2. **restore:** tìm output của version trước trong `/kaggle/input`. Lần đầu sẽ không có gì.
3. **inputs:** tìm input và kiểm md5 như dry-run, kiểm an toàn probe, tính md5 của code.
4. **check** (spec §7; bước trước đạt mới sang bước sau):
   - **A:** test CPU T1–T13.
   - **B:** hồi quy với B: `fixed` τ = 0,95, 300 iteration, lịch lr theo `ITERS=20000`. So với `train_log.csv` của B tại 50, 100, …, 300. Trượt nếu ở ≥ 2 mốc L_sup lệch > 10% hoặc `frac_conf` lệch > 0,02. In thêm phiên bản torch/CUDA so với B (B dùng `2.11.0+cu130`).
   - **C:** chạy thử DAWF 300 iteration: không NaN, t\* rơi rồi tăng; đo s/iter, VRAM, ước tính thời gian.
   - Đạt cả ba → ghi `check/check_passed.json`, gắn với md5 của code. Phiên sau dùng cùng code thì **bỏ qua** bước check.
5. **DAWF:** 20.000 iteration → `exp/oem_mt/1_8_s0/mt_dawf/it20000/seed0/`.
6. **TAU080:** 20.000 iteration → `exp/oem_mt/1_8_s0/mt_tau080/it20000/seed0/`.
7. **collect:** `results_dawf/results_summary.{csv,md}` và các hình so sánh B, DAWF, TAU080.

**Thời gian.** Ước tính mỗi run 3,5–4,5 giờ; số thật xem ở `check/step_C.json`.
- Một phiên Kaggle tối đa 12 giờ. Code tự dừng an toàn ở `MAX_SESSION_HOURS=11` giờ trừ `SAFETY_MIN=20` phút.
- Một đồng hồ chung (`SESSION_START`) dùng cho cả hai run trong cùng phiên.

## 6. Khi hết giờ phiên: tự nhận kết quả cũ và làm tiếp

Trước giới hạn giờ, run đang chạy:
- ghi `last.pth`: model, optimizer, scaler, RNG, **μ±, σ²±, t\*, các bộ đếm, chuỗi đếm cảnh báo**;
- thoát với **mã 3**;
- in khung:

```
################################################################
CHƯA XONG – gắn output version này làm input rồi Save Version lại
(run mt_dawf dừng ở iteration 12500 / 20000; phiên sau chạy lại ĐÚNG lệnh này)
################################################################
```

`last.pth` còn được ghi định kỳ mỗi 500 iteration và ở mỗi lần eval. Nếu phiên bị cắt đột ngột, bạn chỉ mất tối đa 500 iteration.

**Việc bạn làm:**
1. Mở notebook → **Edit** → *Add Input* → **Notebooks** → chọn **chính notebook này**, version vừa chạy xong (output của nó).
   Nên gỡ input của các version cũ hơn để tránh nhầm. Nếu còn, code vẫn chọn bản **đi xa nhất**.
2. Giữ `MODE = "all"` → **Save Version** → Save & Run All.
3. Code tự động:
   - `restore_output_dawf.py` chép bản đi xa nhất của `mt_dawf`, `mt_tau080`, `check/` và `session_status.json` về `/kaggle/working`.
     - Nó kiểm md5 split trong `config.json` trước khi chép. **Không bao giờ** chép `mt_none` (B).
   - `check_passed.json` khớp md5 code → bỏ qua bước check.
   - Run đã có `final_eval.json` → bỏ qua. Run đang dở → **resume từ `last.pth`**.
     - Cấu hình khác lần trước (quy tắc, TAU, md5 split, …) → từ chối resume và báo lỗi, mã 2.
   - Chạy tiếp cho đến khi xong cả DAWF và TAU080.

**Lưu ý:**
- Đừng đổi `COMMIT` giữa các phiên của cùng một lần train. Nếu code đổi, md5 code đổi, nên bước check sẽ chạy lại.
- `last.pth` khoảng 1 GB. Output tối đa 20 GB. Code giữ `teacher_<iter>.pth` ở mọi mốc eval, và khi gần chạm giới hạn thì chỉ giữ 2k, 6k, 10k, 20k (`MAX_OUTPUT_GB=18`).

## 7. Mã thoát và việc cần làm

| Mã | Ý nghĩa | Làm gì |
|---|---|---|
| 0 | xong phần được yêu cầu | xem `results_dawf/results_summary.md` |
| 3 | hết giờ phiên, đã lưu | mục 6: gắn output, Save Version lại |
| 4 | quy tắc dừng: NaN/Inf, sụp đổ, OOM, check A/B/C trượt | **dừng, gửi log cho Huan**. Không tự giảm batch hay crop |
| 2 | input hoặc cấu hình: thiếu file, md5 sai, resume bị chặn | kiểm input (mục 2.2); gửi `dawf_inputs.json` cho Huan |
| 1 | lỗi khác | gửi `run_dawf.log` và `log.txt` của run |

## 8. Gửi lại cho Huan (spec §11)

Tải output của version cuối (tab **Output** → Download), hoặc gắn nó vào notebook phân tích. Với **mỗi run** (`mt_dawf`, `mt_tau080`):

```
config.json  train_log.csv  diag_log.csv  warnings.log  eval_log.csv  final_eval.json
per_image/   log.txt        plots/  plots_dawf/
teacher_<iter>.pth   (để lại trong output Kaggle, không cần tải)
```

Kèm theo:
- `check/check_passed.json`, chứa bảng T1–T13 (bước A), báo cáo bước B (`step_B.json`) và bước C (`step_C.json`);
- `check/tests_A.log`;
- `results_dawf/results_summary.csv`, `results_summary.md` và các hình `compare_*.png`;
- `PROVENANCE.md` (trong repo).

## 9. Lệnh dùng riêng từng phần (khi cần)

```bash
cd /tmp/dawf_train
STAGE=check   bash run_dawf.sh     # chỉ bước A, B, C
STAGE=dawf    bash run_dawf.sh     # chỉ run DAWF (cần check đã đạt)
STAGE=tau080  bash run_dawf.sh     # chỉ run TAU080
STAGE=collect bash run_dawf.sh     # chỉ tổng hợp kết quả
python -m mt_dawf.viz /kaggle/working/exp/oem_mt/1_8_s0/mt_dawf/it20000/seed0   # vẽ lại hình một run
```

Biến có thể đổi, chỉ khi Huan yêu cầu: `MAX_SESSION_HOURS` (mặc định 11), `SAFETY_MIN` (20), `DIAG_EVERY` (500), `RESTORE_DIR` (`auto` | `none` | `<thư mục>`).
**Không đổi** các biến ảnh hưởng tới train (`ITERS`, `SEED`, `TAU`, `STATS_M`, `MIN_GROUP`, batch, crop): spec cấm chỉnh siêu tham số.

## 10. Sự cố thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `bash\r: No such file or directory` | file bị đổi sang CRLF khi commit trên Windows: `git add --renormalize .`, commit, push lại |
| `find_inputs: thiếu input` | chưa gắn một trong 3 input ở mục 2.2; mở `/kaggle/working/dawf_inputs.json` để xem thiếu gì |
| md5 `design.txt` khác `313a5d98…` | dừng, hỏi Huan (spec §10) |
| `resume blocked: configuration differs` | đã đổi biến cấu hình hoặc code giữa các phiên; dùng lại đúng giá trị cũ |
| Chỉ thấy 1 GPU | Accelerator chưa chọn `GPU T4 x2` |
| `git clone` lỗi | Internet đang `Off` |
