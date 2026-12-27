# Bài kiểm tra lần 3 — nhom06 — ung_dung_hoc_sau_trong_phan_vung_va_phan_loai_xo_gan_bang_anh_mri

- Fork: https://github.com/nguyenthuylinh0903m-lang/hmyt-project · Nhánh: gd6-evaluation-xai
- Thành viên và vai trò:
  - 20233772: xử lý dữ liệu, huấn luyện và đánh giá U-Net, xây dựng mô hình phân loại, hoàn thiện báo cáo.
  - 20233735: tổng quan y văn, xử lý dữ liệu, đánh giá mô hình, hoàn thiện báo cáo.
- SHA nộp KT2: `c560c0eb2498e5ab75b7ee7659724a5e02d78ce4` · Link KT1 trên Drive: chưa dán (xem `README.md` cùng thư mục)

**Quy ước đọc bằng chứng.** Đường dẫn tính từ thư mục nộp bài, tại commit `fc543161f2baf33205e3923a638bf493f4c78da0`. `nb c15:65` là `src/N06_pipeline.ipynb`, cell thứ 15 (đếm từ 1, tính cả cell markdown, giống `review_project.py`), dòng 65 của cell. "BN" là bệnh nhân, "OOF" là dự đoán out-of-fold của kiểm định chéo. Mọi số kết quả lấy từ lần chạy Kaggle ngày 25/12/2026.

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục... / KT2 mục...) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I / KT2 C2 | Quần thể: 318 ca xơ gan và 55 người khỏe trong CirrMRI600+. X: ảnh MRI T2W. Y: mặt nạ gan và mức F0–F3 (khỏe, nhẹ, vừa, nặng) theo đánh giá hình ảnh | Đã làm đúng trên 373 BN, 7.752 lát. Nhãn không phải METAVIR từ sinh thiết | `nb c13` (in 318/318 và 55/55 ID khớp; số BN và số lát từng lớp) |
| Metric chính + lý do FP/FN | KT1 Phần I / KT2 B1 | QWK, vì nhãn có thứ tự và nhầm xa phải bị phạt nặng hơn nhầm liền kề. FN (bỏ sót hoặc xếp nhẹ hơn thật) làm chậm theo dõi; FP gây thêm xét nghiệm | Đã báo cáo. Test theo BN: QWK 0,7936 [0,675; 0,875]. FN: 6/64 BN xơ gan bị đoán F0; 7/15 BN F3 bị đoán F2. FP: 0/11 người khỏe bị đoán có bệnh | `nb c69`; `results/notebook_outputs.json` (ma trận `test/patient`) |
| Gap G1: tổng quát hóa | KT2 A3 | Giữ riêng 75 BN làm test; 5-fold theo BN trên 298 BN | **Một phần.** Có test nội bộ, chưa có kiểm định ngoài | `nb c15:56-67`, `nb c38` |
| Gap G2: phân mức chi tiết trên T2W | KT2 A3 | Phân loại 4 mức, báo cáo theo lát và theo BN | **Đã làm.** Mức vừa vẫn khó: F1 lớp F2 ở test là 0,587 (lát) và 0,642 (BN) | `nb c51`, `c61`, `c69`; `results/metrics.csv` |
| Gap G3: vai trò của phân vùng | KT2 A3 | So sánh có và không phân vùng (`ALPHA = 0`) | **Chưa trả lời được.** Có công tắc, chưa chạy | `nb c7:2-3` (`RUN_ABLATION = False`, `ALPHA = 0.7`) |
| Gap G4: độ tin cậy khi đánh giá | KT2 A3 | Chia theo BN, nhiều chỉ số, 95% CI | **Phần lớn đã làm.** Thiếu calibration, PR-AUC, nhiều seed | `nb c69:36-49` (bootstrap 2.000 lần theo BN) |
| Gap G5: MRI không thuốc tương phản | KT2 A3 | Chỉ dùng T2W thường quy | **Đã làm** | `nb c13:24-27` (loại T1, chỉ lấy T2 3D) |
| Baseline | KT1 II.2 / KT2 C4 | DenseNet-121 đơn lẻ, ViT-B/16 đơn lẻ, cấu hình không phân vùng | **Chưa chạy.** Bản KT2 ngày 29/11 có số của U-Net cũ và CirrGuide 3 lớp, nhưng khác dữ liệu và số lớp nên không làm mốc cho mô hình 4 lớp được | `nb c36:1-58` (đã định nghĩa lớp), `c42:41` (nhánh ablation không chạy) |
| Cách chia tập / leakage | KT1 Phần IV / KT2 B1 | Chia theo BN; test tách trước mọi bước huấn luyện, kể cả U-Net | **Đã làm.** Trùng BN bằng 0 ở cả 5 fold. Còn chồng lấn giữa BN huấn luyện U-Net và BN validation của phân loại trong OOF | `nb c15:60-65`, `c23:43-54`, `c38:8-9`; `src/common.py:171,175,215` |
| Giảm nguy cơ: người tham gia | KT2 C3 | Nêu hạn chế; thử chỉ F1–F3 nếu còn thời gian | Đã nêu hạn chế; **chưa làm** thí nghiệm F1–F3 | `README.md` mục 8 |
| Giảm nguy cơ: biến dự báo | KT2 C3 | Chọn lát bằng mặt nạ dự đoán rồi đánh giá lại | **Chưa làm.** Vẫn chọn lát bằng mặt nạ thật | `nb c13:83-84`; `src/common.py:130-140` |
| Giảm nguy cơ: kết cục | KT2 C3 | Nêu rõ nhãn không từ sinh thiết | **Đã làm** | `Thong_tin_du_lieu.txt` mục 3; `report/datasheet.md` |
| Giảm nguy cơ: phân tích | KT2 C3 | Bổ sung ablation và calibration | **Chưa làm.** `evaluate.py` đã có hàm tính Brier, ECE, PR-AUC nhưng thiếu file xác suất để chạy | `src/evaluate.py:116-143`; `results/` không có `test_predictions.csv` |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | **File KT2 trên nhánh đã bị sửa nhiều lần.** Ba bản có nội dung khác hẳn nhau: `38bfec7` (29/11), `e5e74d7` (19/12), `c560c0e` (26/12). Bản đưa vào `bai_kiem_tra/` là bản tại `c560c0e` | KT2, toàn bộ | Nhóm cập nhật kết quả thẳng vào file KT2 thay vì ghi riêng | `git log -- report/kiem_tra_lan_2.md` |
| 2 | Đổi hướng: từ tái hiện CirrGuide 3 lớp (315 ca xơ gan, test 31 BN) sang 4 lớp F0–F3 với DenseNet-121 + ViT-B/16 trên 373 BN | KT2 bản 29/11, B1, B2, C2 | Dữ kiện đã ghi khi đó: mặt nạ chưa cho lợi ích rõ (macro-F1 theo BN +0,005), test chỉ có 6 BN mức vừa | `38bfec7` so với `e5e74d7` |
| 3 | Tách tập test độc lập 75 BN trước khi huấn luyện, chạy lại toàn bộ | KT2 bản 19/12, B1 | Bản 19/12 chọn checkpoint trên chính fold dùng để báo cáo, không có test riêng | `nb c15:56-67`; `c560c0e`; notebook ở `9c077d1` |
| 4 | Đổi công thức trộn từ `α·(ảnh×mask)+(1−α)·ảnh` sang `α·(mask×255)+(1−α)·ảnh`, α = 0,7 | KT2 bản 19/12, A3-G3 | Hai thay đổi 3 và 4 làm cùng lúc nên không tách được ảnh hưởng của từng cái | `nb c2` (mục "Phiên bản này khác bản trước"), `nb c27:55-57` |
| 5 | **Đính chính số biến thể TTA: 5, không phải 8** | KT2 bản 26/12, B1 và B2 ghi "8 biến thể" | Đọc nhầm hằng số `TTA_STEPS = 8`, vốn không được dùng ở đâu; code chạy danh sách 5 phép biến đổi | `nb c11:32`; `nb c53:5-27` |
| 6 | **Đính chính đường dẫn không tồn tại** trong KT2: `src/notebooks/liver_fibrosis_pipeline.ipynb`, `report/TRIPOD_AI.md`, `results/figures/fig10_xai.png` | KT2 bản 26/12, B1, C2, C4 | File đã đổi tên hoặc chưa từng được đưa lên. Đường dẫn đúng: `src/N06_pipeline.ipynb`, `results/fig10_xai.jpg`. Checklist TRIPOD+AI nay nằm trong phụ lục mục 4.3 | Cây thư mục tại `fc54316` |
| 7 | **Đính chính "validate_submission.py báo PASSED".** Chạy lại ngày 27/12 ra `[FAILED]`: tên thư mục có chữ hoa và chữ có dấu, `topic_id` rỗng | KT2 bản 26/12, B4 | Xem B1, B2 | Lệnh ở B1 |
| 8 | **Đính chính giấy phép dữ liệu.** Ba file ghi ba kiểu: CC BY 4.0 (`Thong_tin_du_lieu.txt`), CC BY-SA 4.0 (KT2 C1), "chưa thống nhất" (`datasheet.md`). Nhóm theo `datasheet.md`: OSF hiển thị "Other", chưa chốt | KT2 C1 | "CC BY 4.0" là giấy phép của **bài arXiv v2**, không phải của bộ dữ liệu. Cần đọc `LICENSE.txt` trong gói tải về | `report/datasheet.md` (`a21b263`); arXiv:2410.16296v2 |
| 9 | **Đính chính "repo không chứa ảnh".** Repo không có file NIfTI, nhưng có lát MRI minh họa trong hình và trong output notebook | KT2 C1 | Hình minh họa là dữ liệu dẫn xuất, phải ghi nguồn theo giấy phép | `results/fig2_samples.jpg`, `fig3_preprocessing.jpg`, `figS1_segmentation_fusion.jpg`, `fig10_xai.jpg` |
| 10 | Số ca có nhãn mức độ: bản 29/11 loại 3 ca thiếu nhãn (`cirr_343`, `cirr_429`, `cirr_440`; còn 129/113/73); bản hiện tại khớp 318/318 (131/114/73) | KT2 bản 29/11, C1 | Bản cũ đọc nhãn từ `CirrMRI600_full_dataset.csv`, bản mới đọc `T2_age_gender_evaluation.csv`. | `nb c13:44-60` |
| 11 | Đính chính ma trận y văn bản đầu (file Excel): link của CirrGuide trỏ nhầm sang bài Gupta; CirrMRI600+ bị tính hai lần (dòng 4 và 10); dòng 4 ghi Dice 0,96–0,98 trong khi kết quả T2W 3D tốt nhất của bài là 0,8651 | KT1 II.1 | Chép nhầm khi tổng hợp; ma trận KT2 A2 đã sửa | `review paper/01_Review paper_v1 (1).xlsx`; KT2 A2 dòng 1 và 4 |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
    A["CirrMRI600+ T2W 3D<br/>318 xơ gan + 55 khỏe"] --> B["Ghép ảnh, mask, nhãn CSV<br/>373 BN"]
    B --> C["Cắt lát axial, giữ gan ≥ 0,5%<br/>7.752 lát"]
    C --> D{"Tách 20% BN<br/>trước khi huấn luyện"}
    D -->|"298 BN, 6.178 lát"| E["Dev: 5-fold theo BN"]
    D -->|"75 BN, 1.574 lát"| T["Test độc lập"]
    B --> S["Lát cho phân vùng<br/>9.180 lát"]
    S --> U["U-Net ResNet-34<br/>268 train / 30 val / 75 test"]
    U --> F["Trộn: 0,7·mask·255 + 0,3·ảnh"]
    E --> F
    T --> F
    F --> H["DenseNet-121 + ViT-B/16<br/>5 mô hình fold"]
    H --> O["OOF: lát, BN, TTA, ROC"]
    H --> G["Ensemble 5 fold → Test<br/>bootstrap theo BN"]
    H --> X["LayerCAM + Attention Rollout"]
    O --> R["metrics.csv, hình, bảng trong báo cáo"]
    G --> R
    X --> R
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Tải và ghép dữ liệu | `nb c7-c8`, `c13:44-65`; `src/common.py:97-116` | `cirr.zip`, `healthy.zip`, 2 file CSV | 373 cặp ảnh/mask. chưa tính SHA-256 | gd5 | 20233772 + 20233735 |
| 2. Cắt lát, chọn lát | `nb c13:67-95`; `common.py:129-160` | Volume NIfTI, mask thật | 7.752 PNG trong `/tmp/data/cls` (không commit) | gd5 | 20233772 + 20233735 |
| 3. Chia tập | `nb c15:56-65`, `c38`; `common.py:163-177` | Bảng lát, seed 42 | Dev 298 BN, test 75 BN, 5 fold | gd5 | 20233772 + 20233735 |
| 4. Phân vùng gan | `nb c23-c25`; `train.py:80-114` | 9.180 lát | `liver_unet_best.pth` (Kaggle, không commit) | gd5 | 20233772 |
| 5. Trộn ảnh | `nb c27`; `common.py:236-263` | Lát và mask dự đoán | 7.752 ảnh trộn (không commit) | gd5 | 20233772 |
| 6. Phân loại 5-fold | `nb c36-c42`; `train.py:117-163` | Ảnh trộn của dev | `hybrid_fold1..5_best.pth` (Kaggle, không commit) | gd5 | 20233772 |
| 7. Đánh giá | `nb c51-c61`, `c69`, `c73`; `evaluate.py` | 5 checkpoint | `results/notebook_outputs.json` (SHA-256 `fd4bc1d0…3204`), `results/metrics.csv` (`349a5a04…d872`) | gd5 | 20233772 + 20233735 |
| 8. Giải thích mô hình | `nb c63` | Mô hình fold 1, 4 lát dev | `results/fig10_xai.jpg` (`0d1fb785…6ad3`) | gd5 | 20233772 + 20233735 |
| 9. Báo cáo | – | `metrics.csv`, hình | `report/N06_20233772_20233735_v4.docx` | gd5 | 20233772 + 20233735 |

SHA-256 của notebook đã chạy: `60a876f66f285704d13944984bff2ffb12f8d1b64dcdb42e4d3a78bde8dc19d5`.

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Cắt cường độ ở phân vị 0,5 và 99,5 | Không fit chung; tính riêng từng volume | `nb c13:81`; `common.py:125` |
| Median 3×3, CLAHE (clipLimit 2,0; lưới 8×8) | Không fit; tham số cố định | `nb c19:4,18`; `common.py:181-186` |
| Chuẩn hóa mean/std | Không fit; dùng thống kê ImageNet | `nb c24:9-10`, `c31:28,35`; `common.py:26` |
| Imputer, encoder, chọn đặc trưng, SMOTE | Không áp dụng — đầu vào chỉ là ảnh, nhãn không thiếu | – |
| Chọn lát (gan ≥ 0,5%) | Không fit, nhưng **dùng mặt nạ thật trên mọi tập, kể cả test** | `nb c13:83-84`; `common.py:140` |
| Augmentation U-Net | Chỉ train (268 BN) | `nb c24:3-9,44`; `train.py:27-31,84` |
| Augmentation phân loại | Chỉ phần train của từng fold | `nb c31:2-31`; `train.py:33-42,121` |
| Trọng số lớp (nghịch tần suất, F2 nhân đôi) | **Toàn bộ dev, gồm cả fold validation**; không dùng test. Rò rỉ nhẹ: chỉ lộ tần suất lớp | `nb c15:91-96`; `common.py:341-346`, `train.py:199` |
| Chọn checkpoint U-Net | Validation 30 BN (Dice) | `nb c25:21-25`; `train.py:102-106` |
| Chọn checkpoint phân loại, dừng sớm | **Chính fold validation dùng để báo cáo OOF** nên OOF có thể lạc quan; test không bị ảnh hưởng | `nb c40:239-251`; `train.py:156-162` |
| Siêu tham số (α, learning rate, lớp mở băng) | Đặt tay, không dò tìm có hệ thống | `nb c7`, `c11` |

- assert không trùng ID (file:dòng):
  - dev và test: `nb c15:65`, `src/common.py:171`: `assert set(df["patient_id"]).isdisjoint(df_test["patient_id"])`
  - từng fold: `nb c38:9` (`assert not overlap`), `src/common.py:175`. Output in `overlap=0` cho cả 5 fold.
  - train/val/test của U-Net: `src/common.py:215`.
  - Các câu `assert` trong notebook được **thêm sau lần chạy 25/12** (ghi ở `nb c1`). Bằng chứng của chính lần chạy là dòng in `overlap=0` và 298 + 75 = 373 BN.
- T0 và các biến có tại T0: T0 là lúc chụp xong MRI T2W, trước khi có người đọc phim. Tại T0 chỉ có ảnh. **Mặt nạ gan thật không có tại T0** nhưng đang được dùng để chọn lát; đây là điểm chưa xử lý (E3). Mặt nạ dùng để trộn ảnh do U-Net dự đoán nên có tại T0. Tuổi, giới và mức độ xơ gan không đưa vào mô hình.
- Ngưỡng quyết định chọn trên tập nào (file:dòng): Không áp dụng — không chọn ngưỡng. Lát lấy lớp có xác suất lớn nhất (`nb c69:23`), bệnh nhân lấy bỏ phiếu đa số (`nb c61:27`, `c69:32`). Ngưỡng 0,5 của mặt nạ và 20% vùng liên thông đặt cố định (`nb c27:5,9`).

### A3. Tái lập từ clone sạch

- Lệnh tái lập:

```bash
pip install -r requirements.txt
python src/evaluate.py                      # tính lại metrics.csv từ ma trận nhầm lẫn, không cần GPU
# Huấn luyện lại từ đầu (cần GPU và dữ liệu trong data/):
python src/train.py --data-dir data --work-dir work && python src/evaluate.py --infer work/alpha0.7_shape
```

- Môi trường (Python, requirements, seed, phần cứng, thời gian chạy): Kaggle, Python 3.13.16, PyTorch 2.11.0+cu130, GPU Tesla T4, seed 42 (`nb c10:39-45`). Chạy từ 10:54 đến 14:22 ngày 25/12/2026 (giờ Việt Nam), tổng 12.482 giây, khoảng 3 giờ 28 phút. `requirements.txt` cố định 17/17 gói; riêng notebook cài thư viện không ghim phiên bản (`nb c4`).
- Mức tái lập đã đạt: **mới tái lập bước tính chỉ số.** Ngày 27/12/2026, chạy `evaluate.py` trên bản sao của `fc54316` (Python 3.13.18, không GPU) cho `metrics.csv` giống hệt từng byte, 147 dòng. **Chưa huấn luyện lại từ clone sạch**, và `train.py` tách từ notebook chưa có log chạy đầy đủ.

| Chỉ số | KT2 B1 (bản 26/12) | Báo cáo hiện tại (v4) | Chạy lại (27/12/2026, `fc54316`) | Chênh lệch và lý do |
|---|---|---|---|---|
| Dice test, gộp pixel | 0,9528 | 0,9528 | Không tính lại được — cần GPU, dữ liệu và checkpoint | – |
| IoU test | 0,9099 | 0,9099 | 0,9099 (từ Dice) | 0 |
| QWK lát, OOF | 0,7152 | 0,715 | 0,7152 | 0 (làm tròn) |
| Accuracy lát, OOF | 0,5609 | 56,09% | 0,5609 | 0 |
| QWK BN, OOF | 0,7726 | 0,773 | 0,7726 | 0 (làm tròn) |
| QWK lát, test | 0,7265 (0,626–0,797) | 0,727 (0,626–0,797) | 0,7265 | 0; CI theo lát cần dự đoán từng lát nên chưa tính lại |
| Accuracy lát, test | 0,6226 | 62,26% | 0,6226 | 0 |
| Macro-F1 lát, test | 0,6378 | 0,638 | 0,6378 | 0 |
| QWK BN, test | 0,7936 (0,675–0,875) | 0,794 (0,675–0,875) | 0,7936 (0,675–0,878) | Điểm trùng; cận trên lệch 0,003 do thứ tự lấy mẫu bootstrap khác |
| Accuracy BN, test | 0,6933 (0,587–0,800) | 69,33% (58,67–80,00%) | 0,6933 (0,587–0,800) | 0 |
| QWK lát, OOF có TTA | 0,7220 | 0,722 | Không tính lại được — không lưu ma trận của TTA | KT2 ghi sai số biến thể (0.2 dòng 5), giá trị đúng |
| AUC macro, OOF | 0,8140 | 0,814 | Không tính lại được — không lưu xác suất OOF | – |

## B. Review

### B1. Review tự động

- SHA được review: `fc543161f2baf33205e3923a638bf493f4c78da0` · Ngày chạy: 27/12/2026 · Lệnh (script lấy từ `main` của repo lớp, `1e80ef7`):

```bash
python scripts/validate_submission.py submissions/<thư mục nhóm>
python scripts/review_project.py submissions/<thư mục nhóm> --milestone final --online
```

- `validate_submission.py`: **[FAILED]**, 2 lỗi (tên thư mục sai quy ước; thiếu `topic_id`).
- `review_project.py`: 25 đạt, 9 ⚠️, 4 ❌, 6 cần GV đánh giá, 5 không áp dụng. Không có vấn đề nghiêm trọng về rò rỉ, định danh hay sao chép.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 Cấu trúc và thông tin bài nộp | 🟡 | ⚠️ `S.MANIFEST` |
| M1 Phát biểu bài toán | 🟢 | |
| M1 Khảo sát y văn | 🔴 | ❌ `M1.LIT_MATRIX` |
| M1 EDA | 🟢 | |
| M1 Kỷ luật Git và báo cáo tuần | 👤 | 0/72 commit chạm thư mục đúng quy ước |
| M2 Zero-Leakage | 🟢 | Công cụ không phát hiện việc chọn lát bằng mặt nạ thật và trọng số lớp tính trên cả dev (A2) |
| M2 Tiền xử lý y sinh | 🟡 | ⚠️ `M2.PREPROCESS` |
| M2 Baseline | 🟢 | **Nhóm không đồng ý với mức xanh:** công cụ thấy lớp `DenseNetOnly`, `ViTOnly` trong code, nhưng chưa chạy |
| M2 Quy trình PR | 👤 | |
| M3 Mô hình đề xuất | 👤 | |
| M3 Ablation | 🟢 | **Nhóm không đồng ý:** `RUN_ABLATION = False`, chưa có số |
| M3 Huấn luyện, chống quá khớp | 🟢 | |
| M3 Theo dõi huấn luyện | 🟡 | ⚠️ `M3.TRACKING` |
| M4 Đa độ đo và CI | 🟢 | **Đúng một phần:** calibration và PR-AUC mới có hàm trong `evaluate.py`, chưa có kết quả |
| M4 XAI | 🟡 | ⚠️ `M4.XAI` |
| M4 Phân tích lỗi | 🟢 | |
| FINAL Bài báo IEEE | 🔴 | ❌ `F.AI_DISCLOSURE`, ⚠️ `F.PAPER_STRUCTURE`, ⚠️ `F.CREDIT` |
| FINAL Tính tái lập | 🔴 | ❌ `F.README_RUN`, ⚠️ `F.ABS_PATH`, ⚠️ `F.NOTEBOOK_EXEC` |
| FINAL Slide | 🔴 | ❌ `F.SLIDES` |
| FINAL Vấn đáp | 👤 | |
| Liêm chính: trích dẫn | ⚠️ | `I.CITATION_INTEGRITY` |

### B2. Xử lý phát hiện

Các sửa chữa dưới đây **chưa được thực hiện** trên repo, nên chưa có SHA sửa và chưa có kết quả review lại.

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `validate`: tên thư mục | ❌ | tên thư mục nộp bài | Lỗi thật: có chữ hoa và chữ "ơ" | Chưa sửa | 20233772 | Chưa chạy lại |
| `validate`: `topic_id` | ❌ | `submission.json`, trường `topic_id` | Lỗi thật: để chuỗi rỗng | Chờ GV cấp mã đề tài rồi điền | 20233772 | Còn ❌ |
| `S.MANIFEST` | ⚠️ | `submission.json` | Lỗi thật ở phần tên; phần "slug không có trong ngân hàng đề tài" cần GV duyệt vì là đề tài tự đề xuất | Chưa sửa; kế hoạch: Đổi tên như trên; xin GV xác nhận đề tài | 20233772 | Còn cảnh báo |
| `M1.LIT_MATRIX` | ❌ | `report/kiem_tra_lan_2.md`, mục A2 | **Dương tính giả:** ma trận 11 bài có đủ cột dữ liệu, kết quả, hạn chế. Công cụ chỉ nhận bảng có dòng kẻ `\|---\|` (ít nhất 3 gạch), bảng của nhóm kẻ bằng `\|-\|` | Chưa sửa; kế hoạch: Không sửa KT2; chép ma trận sang `report/ma_tran_y_van.md` với dòng kẻ chuẩn | 20233772 | Còn ❌ |
| `F.AI_DISCLOSURE` | ❌ | `report/N06_..._v4.docx`; `README.md` mục 9 | Lỗi thật: báo cáo không có mục AI Disclosure; README nói có thư mục `docs/` nhưng thư mục không tồn tại | Chưa sửa | 20233772 | Chưa chạy lại |
| `F.README_RUN` | ❌ | `README.md` mục 7 | Lỗi thật: chỉ có hướng dẫn bấm trên Kaggle, không có lệnh | Chưa sửa | 20233772 | Chưa chạy lại |
| `F.SLIDES` | ❌ | `slide/N06_Final.pptx`, `slide/N06_Final_V1.pdf` | **Dương tính giả về nội dung, lỗi thật về cấu trúc:** có slide nhưng thư mục tên `slide/`, công cụ tìm `slides/` | Chưa sửa | 20233772 | Chưa chạy lại |
| `M2.PREPROCESS` | ⚠️ | `nb c13:81-82`, `c19:4,18` | **Dương tính giả:** slug không có trong ngân hàng nên công cụ coi dữ liệu là dạng bảng và tìm imputer, encoder. Dữ liệu là ảnh MRI; đã có cắt phân vị, median, CLAHE | Giải trình | – | Còn cảnh báo |
| `M4.XAI` | ⚠️ | `nb c63:88` | **Dương tính giả về phương pháp:** cũng do coi là dữ liệu bảng nên đòi SHAP/LIME; LayerCAM phù hợp với ảnh. Lỗi thật: mới có 4 ca, chưa phân tích đủ ca đúng và ca sai | Giải trình; bổ sung ≥ 3 ca đúng, ≥ 2 ca sai từ tập test | 20233772 | Còn cảnh báo |
| `M3.TRACKING` | ⚠️ | `nb c42` (log từng epoch), `train.py:210-211` | Lỗi thật: không dùng W&B/TensorBoard | Log 5 fold có trong output notebook và `results/fig5_training_curves.png`; không dựng dashboard cho lần chạy đã xong | – | Còn cảnh báo |
| `F.PAPER_STRUCTURE` | ⚠️ | `report/N06_..._v4.docx`, mục VI | **Dương tính giả:** v4 có mục "VI. SO SÁNH VỚI CÁC NGHIÊN CỨU KHÁC VÀ THẢO LUẬN (DISCUSSION)" nhưng công cụ không nhận ra tiêu đề gộp | Chưa sửa; kế hoạch: Tách thành mục "THẢO LUẬN" riêng; xóa bản v2, V3 cũ khỏi `report/` | 20233772 | Còn cảnh báo |
| `F.CREDIT` | ⚠️ | `report/N06_..._v4.docx` | Lỗi thật | Chưa sửa; kế hoạch: Đưa bảng C3 vào báo cáo | 20233772 | Còn cảnh báo |
| `F.ABS_PATH` | ⚠️ | `nb c7:35,43`, `c8:22` | Lỗi thật với notebook, chủ đích vì chạy trên Kaggle | `src/train.py` nhận `--data-dir`, `--work-dir` (`train.py:168-169`) | – | Còn cảnh báo |
| `F.NOTEBOOK_EXEC` | ⚠️ | `nb c64`, `c65` | **Dương tính giả:** notebook chạy một mạch trên Kaggle. Số thứ tự nhảy từ 40 sang 43 vì nhóm xóa hai ô minh họa ensemble trên BN dev sau khi chạy | Đã ghi rõ ở `nb c1`; nếu còn GPU thì chạy lại bản sạch | 20233772 | Còn cảnh báo |
| `I.CITATION_INTEGRITY` | ⚠️ | `references.bib` | Chưa kết luận được: 6/27 mục không có DOI (arXiv, ICLR, sách); 21 DOI chưa xác minh vì môi trường chạy bị chặn `api.crossref.org` | Chưa sửa; kế hoạch: Chạy lại `--online` trên máy có mạng | 20233772 | Còn cảnh báo |


### B3. Review nội bộ qua PR

**Chưa đạt.** Tại thời điểm soạn, fork chưa có PR nào được review và chưa có comment review nội bộ. PR duy nhất là [#25](https://github.com/fossbk-spec/hmyt-project/pull/25) lên repo lớp. Kế hoạch trước Final: 2 PR giữa gd6 và gd7, hai thành viên đổi vai tác giả và reviewer.

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Chưa** (một phần) | Có nguồn, link OSF, ngày tải 20/09/2026 (`Thong_tin_du_lieu.txt` mục 1); chỉ dùng mã `C…`, `H…`. Giấy phép ghi lệch giữa các file, chưa có checksum | Đọc `LICENSE.txt`, thống nhất 3 file, chạy `sha256sum` |
| Chia theo bệnh nhân + assert | **Đạt** | `nb c15:60-65`, `c38:3-9`; `common.py:171,175,215`; output `overlap=0` | – |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | **Đạt** (không dùng các bước này) | A2. Lưu ý trọng số lớp tính trên toàn dev | Tính trọng số theo train của từng fold nếu chạy lại |
| Cố định random seed | **Đạt** | `nb c10:39-45`; `common.py:49-55`. Mới chạy 1 seed | – |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Chưa | `requirements.txt`; README chưa có khối lệnh một bước | Thêm lệnh, chạy thử từ clone sạch |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Chưa** | Có Sens, Spec, F1 từng lớp (`metrics.csv`), ROC-AUC của OOF; CI cho QWK, Accuracy, Macro-F1. **Thiếu PR-AUC, ROC-AUC trên test** | Lấy `test_predictions.csv` từ Output của Kaggle rồi chạy `evaluate.py --predictions` |
| XAI + phân tích lỗi | **Chưa** (một phần) | `fig10_xai.jpg` (4 lát dev, mô hình fold 1); 112 BN dự đoán sai liệt kê ở `nb c61` | Thêm ca đúng/sai từ test, đối chiếu giải phẫu |
| Số liệu truy vết được tới output | **Đạt** | `evaluate.py:82-84` có `assert` số tính lại khớp số notebook in (lệch lớn nhất 4,1e-05) | – |
| Trích dẫn có trong .bib, DOI đã xác minh | **Chưa** | 27 mục trong `references.bib`; nhiều mục ghi "chưa đủ tác giả" | Chạy `--online`, bổ sung tác giả và số trang |
| AI Disclosure + docs/ai_disclosure_log.md | Chưa | Mới khai ở KT2 D và Phần F của bài này | Thêm mục vào báo cáo và tạo file log |

### B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2, lý do (so với `review paper/01_Review paper_v1 (1).xlsx`;):
  - Thêm: #10 Yasaka 2018 và #11 Hectors 2021, đều phân giai đoạn xơ hóa trên MRI có đối chiếu mô bệnh học, cho thấy chuẩn nhãn mà CirrMRI600+ không có.
  - Bỏ: DualBranchNetwork3D (chưa có số liệu và nơi công bố trong bảng); dòng 10 trùng với dòng 4 (cùng bài CirrMRI600+).
  - Kết quả: 9 bài khác nhau có số liệu ở bản đầu, 11 bài ở KT2.

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| 11 (Hectors 2021) | AUC test F1–F4 = 0,77 | Abstract, phần Results (European Radiology 31:3805–3814) | Khớp |
| 2 (Gupta 2026) | Dice = 0,960 ± 0,009 | Chưa mở được toàn văn | Chưa kiểm |
| 1 (CirrGuide 2026) | Dice = 0,8983 | Table 1, arXiv:2609.14010 | Khớp (tóm tắt ghi 89,83%) |

- Cách chọn ngẫu nhiên 3 số liệu: `python -c "import random; print(random.Random(42).sample(range(1,12),3))"` → `[11, 2, 1]`; mỗi bài lấy số đầu tiên ở cột "Kết quả chính" của KT2 A2.
- Kết quả kiểm DOI (`--online`): lần chạy 27/12 không kết nối được Crossref, 21/21 DOI chưa xác minh.
- So sánh với y văn bằng kết quả cuối, các điểm không công bằng:

| | Nhóm (test 75 BN) | CirrGuide #1 (test 31 BN) | Zeng #5 (T2W) | Điểm không công bằng |
|---|---|---|---|---|
| Số lớp | 4 (có người khỏe) | 3 | 3 | F0 dễ tách hơn, làm QWK của nhóm tăng |
| Dice | 0,9528, gộp pixel | 0,8983 | – | Khác tập test, khác cách gộp |
| Accuracy lát | 0,6226 | 0,6958 | 0,638 | Khác số lớp và cách chia |
| QWK lát | 0,7265 | 0,7758 | – | QWK phụ thuộc số lớp và phân bố nhãn |
| Accuracy BN | 0,6933 [0,587; 0,800] | 0,7097 | – | Số của bài gốc nằm trong CI của nhóm: chưa chứng minh được khác biệt |

  Ngoài ra nhóm chọn lát test bằng mặt nạ thật và dùng ensemble 5 mô hình; từng mô hình đơn chỉ đạt QWK lát 0,7119 ± 0,0068. Kết luận: **không khẳng định hơn hay kém các bài trước.**

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 B4 chỉ ghi mốc tuần, **không ghi ngày dự kiến** (cột để "–" hoặc "Hạn Final"), nên không tính được số ngày lệch cho từng việc. Đây là lỗi lập kế hoạch của nhóm. Cột "Ngày xong" là ngày của bằng chứng sớm nhất ứng với kết quả hiện tại.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Tạo bộ dữ liệu F0–F3, khớp ID | 20233772 + 20233735 | M3, tuần 10 | Không ghi | 16/12/2026 | Notebook chạy 16/12, commit `fdec1bc` | Không tính được. Làm lại sau khi đổi từ 3 lớp sang 4 lớp |
| Tách 75 BN test, chia 5-fold | 20233772 + 20233735 | M3, tuần 10 | Không ghi | 25/12/2026 | `nb c15`, `c38`; `9c077d1` | Không tính được. Bản 16/12 chưa có test nên phải chạy lại |
| Tiền xử lý | 20233772 + 20233735 | M3, tuần 10 | Không ghi | 16/12/2026 | `nb c19`; `results/fig3_preprocessing.jpg` | Không tính được |
| Huấn luyện U-Net | 20233772 + 20233735 | M3, tuần 10 | Không ghi | 25/12/2026 | `nb c25` (Dice 0,9528) | Chạy lại do đổi cách chia |
| Trộn ảnh, huấn luyện 5-fold | 20233772 + 20233735 | M3, tuần 10 | Không ghi | 25/12/2026 | `nb c27`, `c42` | Chạy lại do đổi công thức trộn |
| Chấm tập test độc lập | 20233772 + 20233735 | M4, tuần 12 | Không ghi | 25/12/2026 | `nb c69` | Việc phát sinh so với bản KT2 19/12 |
| Đánh giá lát, TTA, ROC, BN | 20233772 + 20233735 | M4, tuần 12 | Không ghi | 25/12/2026; `metrics.csv` 26/12 | `nb c51-c61`; `193b7cc` | Không tính được |
| LayerCAM, Attention Rollout | 20233772 + 20233735 | M4, tuần 12 | Không ghi | 25/12/2026 | `nb c63`; `a9bd88b` | Không tính được |
| Cấu trúc thư mục, `submission.json`, README, `validate` | 20233772 + 20233735 | M4, tuần 12 | Không ghi | **Chưa xong** | `[FAILED]` ngày 27/12 (B1) | KT2 báo xong nhưng chưa đúng |
| Ablation, calibration, checksum | 20233772 + 20233735 | Final, tuần 15 | Hạn Final | **Chưa** | `nb c7:2` | Còn đến Final |
| Hoàn thiện slide, báo cáo | 20233772 + 20233735 | Final, tuần 15 | Hạn Final | Báo cáo v4 26/12; slide PDF 27/12 | `83f5316`, `fc54316` | Slide `.pptx` vẫn là bản 19/12 (`2cf4c64`), trước khi có số mới: cần cập nhật |
| *Phát sinh:* tách `common.py`, `train.py`, `evaluate.py` | 20233772 | – | – | 26/12/2026 | `9c077d1` | – |
| *Phát sinh:* thống kê tuổi, giới vào datasheet | 20233772 | – | – | 24/12/2026 | `a21b263` | – |
| *Hủy:* tái hiện CirrGuide 3 lớp (KT2 bản 29/11) | 20233772 + 20233735 | M3 | – | Xong 29/11, sau đó bỏ | `38bfec7` | Đổi hướng (C4) |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1 | Không | – |
| gd2 | Không | – |
| gd3 | Không | – |
| gd4 | Không | – |
| gd5-proposed-model | Có | `fc543161f2baf33205e3923a638bf493f4c78da0` (27/12/2026) |
| gd6-evaluation-xai | Có | Cập nhật từ gd5 ngày nộp; SHA nộp ghi trong comment xác nhận |
| gd7-ieee-paper | Có | `00380e0` |

- Issue báo cáo tuần: 0 / 15 tuần (tra ngày 28/12 trên repo lớp chỉ thấy issue xác nhận KT2 #19, không thấy Issue báo cáo tuần của nhóm).
- Commit đúng quy ước: **0%** (0/79 commit của nhánh gd5 so với `main` của repo lớp). Phần lớn là "Add files via upload", "Update ..." do sửa trực tiếp trên web GitHub. Lệnh đếm:

```bash
git log --format=%s upstream/main..origin/gd5-proposed-model | wc -l
git log --format=%s upstream/main..origin/gd5-proposed-model | grep -cE '^(feat|fix|docs|chore|refactor|test|style|data|exp|build|ci|perf)(\([^)]+\))?: '
```

- Commit theo thành viên (alias), từ `git shortlog -sn upstream/main..origin/gd5-proposed-model`: 20233772: 78 (75 + 3, do dùng hai tên tác giả); 20233735: 1. Số commit lệch nhiều nên đóng góp của 20233735 cần thêm bằng chứng ngoài lịch sử commit.

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Dữ liệu (Data curation) | 20233772 + 20233735 | Ghép ảnh, mask, nhãn; datasheet | `nb c13`; `report/datasheet.md` | Không |
| Phương pháp và phần mềm (Methodology, Software) | 20233772 | U-Net, mô hình lai, `src/*.py` | `9c077d1` | Không |
| Đánh giá, kiểm chứng (Validation, Formal analysis) | 20233772 + 20233735 | `metrics.csv`, ma trận nhầm lẫn, XAI | `193b7cc`, `a9bd88b` | Không |
| Y văn và viết (Writing) | 20233735 (y văn), cả hai (viết) | Ma trận y văn, báo cáo v4 | `92e8dae`, `83f5316` | Không |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Cỡ mẫu nhỏ, CI rộng | Đúng như lo ngại: CI của Accuracy BN rộng 0,21 (0,587–0,800); recall F3 là 8/15, CI Wilson 0,301–0,752 | Báo cáo CI theo BN, không kết luận hơn/kém bài khác | `nb c69` |
| U-Net và phân loại dùng chung BN | Còn trong OOF (268/298 BN dev dùng để huấn luyện U-Net); đã loại khỏi test | Lấy test làm kết quả chính, OOF là phụ | `nb c23:43-56` |
| Chọn lát bằng mặt nạ thật | Vẫn còn. U-Net không thấy gan ở 106/7.752 lát (1,4%) đã chọn | Chưa xử lý, nêu là điểm yếu (E3) | `nb c27:77` |
| Nhóm F0 từ nguồn riêng | Recall F0 cao nhất (11/11 BN test), chưa loại trừ được việc học khác biệt ảnh | Chưa xử lý; đề xuất chạy lại chỉ với F1–F3 | `nb c69` |
| Một seed, chưa ablation | Chưa thay đổi | Xếp việc trước Final | `nb c7:2`, `c11` |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 29/11 → 16/12/2026 | Chuyển sang 4 lớp F0–F3 với mô hình lai | (a) Tiếp tục tái hiện CirrGuide 3 lớp; (b) nhị phân khỏe / xơ gan theo gợi ý của GV; (c) 4 lớp | Test 3 lớp quá nhỏ và mô hình chưa tập trung vào gan: test 3 lớp chỉ 31 BN, mức vừa 6 BN; Grad-CAM không tập trung vào gan (0,120 so với diện tích gan 0,084) | `38bfec7` B1, B5; `e5e74d7` |
| ≤ 16/12/2026 | Bỏ bước làm sắc nét ảnh, chỉ giữ median và CLAHE | Giữ sharpening | Làm sắc nét khuếch đại nhiễu, làm mất tín hiệu kết cấu giữa F1 và F2 (lập luận, chưa đo bằng thí nghiệm) | `nb c19:8-13,20` |
| ≤ 16/12/2026 | Tắt pha 3 (mở thêm khối ViT) | Mở dần 3 pha | Ghi chú trong code: pha 3 gây quá khớp | `nb c11:21-23` |
| 25/12/2026 | Tách 20% BN làm test trước mọi bước huấn luyện | 5-fold trên toàn bộ 373 BN (bản 19/12) | Cần một kết quả không dính chọn checkpoint và không dính U-Net | `nb c2`, `c15:56-65` |
| 25/12/2026 | Trộn hình dạng gan (`shape`) thay cho ảnh gan (`liver`) | `liver`; cắt theo gan (`CROP_TO_LIVER`); α nhỏ hơn | Lý do chọn không được ghi lại. Đánh đổi đã biết: kết cấu trong gan chỉ còn 30% biên độ | `nb c26`, `c27:55-57` |

- Rủi ro còn lại đến Final: (1) hết quota GPU cho ablation (mỗi cấu hình 5-fold tốn cỡ vài giờ T4; cả pipeline là 3 giờ 28 phút); (2) output Kaggle hết hạn làm mất checkpoint và `test_predictions.csv`; (3) giấy phép dữ liệu chưa chốt; (4) đổi tên thư mục nộp làm hỏng link cũ trong báo cáo; (5) slide `.pptx` còn số cũ.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Chưa có DMP trước khi làm; viết lần đầu ở D2 | Bài này | Không có quy tắc chia tập và lưu kết quả từ đầu, dẫn tới lỗi ở D5 |
| 2. Thu thập | Dùng lại CirrMRI600+, tải từ OSF 20/09/2026. Dữ liệu gốc thu hồi cứu 2015–2022 tại Istanbul (arXiv:2410.16296v2) | `Thong_tin_du_lieu.txt` mục 1 | Chưa ghi phiên bản OSF và checksum |
| 3. Xử lý và làm sạch | Ghép 373 cặp ảnh/mask, kiểm kích thước, bỏ T1 và bản 2D trùng, cắt 7.752 lát | `nb c13` | Mất dấu 3 ca từng bị báo thiếu nhãn (0.2 dòng 10) |
| 4. Chuẩn hóa | Đưa về hướng chuẩn (`as_closest_canonical`), thang 0–255 theo volume, 224×224; mã BN `C…`/`H…` | `nb c13:77-82`; `common.py:119-126` | Resize không giữ tỉ lệ; không lưu kích thước voxel |
| 5. Phân tích và tái lập | Seed 42, log từng epoch, script tính lại chỉ số | `nb`, `evaluate.py` | Chưa huấn luyện lại từ clone; không lưu xác suất dự đoán |
| 6. FAIR và chia sẻ | Chia sẻ code, chỉ số, hình; không chia sẻ NIfTI và checkpoint | `README.md` mục 9 | README liệt kê `summary.json`, `test_predictions.csv`, `docs/` nhưng repo không có |
| 7. Lưu trữ và hủy an toàn | Dữ liệu ở Google Drive của nhóm; bản giải nén ở `/tmp` của Kaggle tự mất khi hết phiên | `nb c7:16-33` | Chưa có thời hạn và người chịu trách nhiệm xóa |
| Lớp ngang: quản trị | Phân quyền sửa qua tài khoản fork | Lịch sử commit | Dùng chung tài khoản nên khó truy trách nhiệm |
| Lớp ngang: bảo mật, riêng tư | Đã xóa ID Google Drive khỏi notebook trước khi công khai | `nb c1`, `c7:13` | Notebook cần file Drive ở chế độ "Anyone with the link" để tải: phải khóa lại sau khi chạy |
| Lớp ngang: pháp lý, đạo đức | Dữ liệu gốc đã được hội đồng đạo đức Khoa Y Istanbul duyệt, miễn đồng thuận do hồi cứu | arXiv:2410.16296v2, phần đạo đức | Giấy phép ghi lệch (0.2 dòng 8) |
| Lớp ngang: Data Steward | Chưa phân công trước đây | – | Phân công ở D2.6 |

### D2. DMP rút gọn (≤ 2 trang)

**1. Loại dữ liệu**

| Loại | Nội dung | Định dạng | Số lượng, dung lượng |
|---|---|---|---|
| Thô | Volume T2W và mask gan | NIfTI (`.nii.gz`) | 373 cặp (318 + 55). Chưa đo dung lượng 2 file zip |
| Thô | Nhãn mức độ, tuổi, giới | CSV | 2 file, 318 và 55 dòng dùng được |
| Dẫn xuất | Lát phân loại; ảnh trộn | PNG | 7.752 lát mỗi loại |
| Dẫn xuất | Lát phân vùng | Mảng trong RAM | 9.180 lát |
| Dẫn xuất | Trọng số: 1 U-Net, 5 mô hình lai (93,7 triệu tham số mỗi mô hình), kèm log từng fold | `.pth`, `.pkl` | 6 file trọng số trong thư mục output Kaggle (thư mục có 28 file, tính cả hình và CSV); chưa đo dung lượng |
| Dẫn xuất | Kết quả | JSON, CSV, PNG/JPG | `results/`, khoảng 2,4 MB |

**2. Công cụ, phần mềm, mã nguồn.** Python 3.13.16; `nibabel` 5.5.0 để mở NIfTI; `opencv-python-headless` 5.1.0.95, `albumentations` 2.0.8 để xử lý ảnh; `torch` 2.11.0, `timm` 1.0.32, `segmentation-models-pytorch` 0.6.0 để huấn luyện; `scikit-learn` 1.10.0 để chia tập và tính chỉ số. Mã ở `src/`, phiên bản ở `requirements.txt`.

**3. Chuẩn dữ liệu.** Ảnh theo NIfTI-1, đưa về hướng RAS+ khi đọc. DICOM: Không áp dụng — bộ dữ liệu đã chuyển sang NIfTI, nên mất thẻ thông số chụp và không so được theo máy. LOINC, ICD-10, SNOMED CT, FHIR: Không áp dụng — không dùng hồ sơ bệnh án. Hệ quả: mức "nhẹ/vừa/nặng" không có mã chuẩn, không ghép thẳng được với dữ liệu bệnh viện hay với thang METAVIR.

**4. Bảo tồn, kho lưu trữ, thời hạn**

| Thành phần | Nơi lưu | Công khai? | Sau học phần |
|---|---|---|---|
| Dữ liệu thô | OSF, DOI 10.17605/OSF.IO/CUK24; bản sao trên Drive nhóm `04 Datasets/` | Nhóm không chia sẻ lại | Tắt link chia sẻ, xóa bản sao trong 30 ngày sau khi có điểm; khi cần thì tải lại từ OSF |
| Lát PNG, ảnh trộn | `/tmp` trên Kaggle | Không | Tự mất; tạo lại bằng `src/common.py` |
| Checkpoint | Output Kaggle | Không; mô hình học từ dữ liệu chưa chốt giấy phép | Chép về Drive, ghi SHA-256, giữ 1 năm |
| Code, chỉ số, hình | GitHub fork, commit SHA | Có | Giữ vĩnh viễn theo repo lớp |
| `test_predictions.csv` | Output Kaggle | Chia sẻ được: chỉ có mã BN công khai và xác suất | Commit vào `results/` |

**5. Truy cập, tái sử dụng, quyền riêng tư.** Dữ liệu công khai trên OSF, không yêu cầu DUA riêng theo hiểu biết của nhóm; nhóm chưa đối chiếu `LICENSE.txt` trong gói tải. Trong lúc chưa chốt, nhóm áp dụng điều kiện chặt hơn: ghi nguồn, không thương mại, không phân phối lại. Theo bài dữ liệu, tên, ngày sinh, ngày chụp và định danh trực tiếp đã bị xóa. Rủi ro tái định danh đặc thù của MRI bụng dạng NIfTI:

- Trường mô tả tự do trong header NIfTI có thể còn sót thông tin. Nhóm chỉ xuất ma trận điểm ảnh sang PNG, không mang theo header.
- Kết hợp tuổi, giới, mức bệnh, đặc biệt người ở hai đầu độ tuổi (20 và 92). Datasheet chỉ công bố số gộp.
- Notebook in danh sách 112 BN dự đoán sai theo mã (`nb c61`). Mã này có trong bộ dữ liệu công khai, không phải mã bệnh viện, nhưng không nên ghép thêm tuổi, giới vào bảng đó.
- Ảnh bụng không có khuôn mặt nên không cần xóa mặt như MRI sọ não. EXIF/GPS: Không áp dụng — không dùng ảnh chụp bằng máy ảnh.

**6. Giám sát thực hiện.** Data Steward: 20233735. Kiểm tra trước mỗi lần nộp: (a) checksum 4 file nguồn; (b) `python src/evaluate.py` không báo lỗi; (c) `validate_submission.py` ra `[PASSED]`; (d) không có `.nii`, `.pth`, ID Drive trong commit. Bằng chứng: chưa có issue hoặc checklist định kỳ.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | KT1 Phần I và KT2 C2 (câu hỏi, X, Y, T0); README mục 2 và 4. Không đăng ký trước, không có protocol riêng |
| DMP | D2 của file này; `Thong_tin_du_lieu.txt` và `report/datasheet.md` là phần mô tả dữ liệu |
| CRF / bảng biến | Hai file CSV gốc cùng bảng lát tạo ở `nb c15:50` (`image_path`, `diagnosis`, `patient_id`); từ điển dưới đây |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `Patient ID` | Mã ca xơ gan | int | – | Số nguyên; khớp với tên file `<ID>.nii.gz` | Có | `T2_age_gender_evaluation.csv` | 0% (318/318 khớp) |
| `ID` | Mã người khỏe | int | – | Số nguyên; trùng số với ca xơ gan nên phải thêm tiền tố | Có | `Healthy_demographics.csv` | 0% (55/55) |
| `patient_id` | Khóa chia tập | chuỗi | – | `C<ID>` hoặc `H<ID>`; 373 giá trị | Có | Tạo ở `nb c13:57` | 0% |
| `Radiological Evaluation` | Mức độ xơ gan do bác sĩ chẩn đoán hình ảnh đánh giá | int | – | 1 nhẹ, 2 vừa, 3 nặng | **Không** (là kết cục) | `T2_age_gender_evaluation.csv` | 0% |
| `diagnosis` | Nhãn mô hình học | int | – | 0 = F0 khỏe, 1 = F1, 2 = F2, 3 = F3 | **Không** (là kết cục) | `nb c13:45-46` | 0% |
| Ảnh T2W | Cường độ tín hiệu | float32 → uint8 | đơn vị tùy ý → 0–255 | Cắt phân vị 0,5–99,5 theo volume | Có | `Cirrhosis_T2_3D`, `T2_W_Healthy/T2_images` | 0% |
| Mask gan thật | Vùng gan do chuyên gia hiệu chỉnh | nhị phân | – | 0 nền, > 0 gan | **Không**; vẫn dùng để chọn lát | Thư mục mask đi kèm ảnh | 0% (373 cặp, 0 lệch kích thước) |
| Chỉ số lát `z` | Vị trí lát axial | int | lát | Bắt đầu từ 0 | Có | Trục thứ ba của volume; tên file `_Slice<z>` | 0% |
| Tỷ lệ gan trên lát | Diện tích mask / diện tích lát | float | tỷ lệ | Giữ khi ≥ 0,005 | **Không** (tính từ mask thật) | `nb c13:84` | 0% |
| `M` | Mặt nạ mềm do U-Net dự đoán | float | xác suất | 0–1 | Có | `nb c27:41` | 0%; 106/7.752 lát không thấy gan |
| `fold` | Fold validation | int | – | 1–5; 0 = test (chỉ trong `train.py`) | Không áp dụng — biến quản lý | `nb c38`; `train.py:192-195` | 0% |
| Tuổi | Tuổi khi chụp | số | năm | 20–92 | Có, **không đưa vào mô hình** | Hai file CSV | 0% |
| Giới | Giới tính | phân loại | – | 162 nữ, 211 nam | Có, **không đưa vào mô hình** | Hai file CSV | 0% |

### D4. Truy vết nguồn gốc

- Sơ đồ luồng số lượng (n bệnh nhân / n mẫu):

```mermaid
flowchart TD
    A["CirrMRI600+: 628 ảnh<br/>310 T1W + 318 T2W"] -->|"loại 310 ảnh T1W"| B["318 ca xơ gan T2W 3D"]
    H["55 người khỏe T2W 3D"] --> C
    B --> C["373 BN / 373 volume<br/>loại do lệch kích thước: 0<br/>không khớp ID: 0"]
    C -->|"giữ lát gan ≥ 0,5%"| D["Phân loại: 373 BN / 7.752 lát<br/>F0 1.307 · F1 2.745 · F2 2.311 · F3 1.389"]
    C -->|"giữ mọi lát có gan + khoảng 25% lát không gan"| S["Phân vùng: 373 BN / 9.180 lát"]
    D --> DV["Dev: 298 BN / 6.178 lát<br/>BN: 44 · 105 · 91 · 58<br/>lát: 1.048 · 2.216 · 1.807 · 1.107"]
    D --> TE["Test: 75 BN / 1.574 lát<br/>BN: 11 · 26 · 23 · 15<br/>lát: 259 · 529 · 504 · 282"]
    S --> S1["Train: 268 BN / 6.610 lát"]
    S --> S2["Val: 30 BN / 722 lát"]
    S --> S3["Test: 75 BN / 1.848 lát<br/>cùng 75 BN với test phân loại"]
    DV --> F["5 fold: train 238–240 BN, val 58–60 BN<br/>lát val: 1.214 · 1.297 · 1.222 · 1.234 · 1.211"]
```

  Tổng kiểm: 298 + 75 = 373; 6.178 + 1.574 = 7.752; 6.610 + 722 + 1.848 = 9.180; năm fold val cộng lại 6.178. Khớp KT2 bản 26/12. Khác bản 29/11 (8.909 lát = 6.766 PNG 2D + 2.143 lát khỏe) vì bản đó dùng gói 2D chia sẵn, bản này tự cắt từ 3D. So với EDA ở KT1: chưa đối chiếu. Số lát trước khi lọc không được in ra nên không ghi được số lát bị loại.

- Phiên bản + checksum (so với KT2 C1): vẫn là CirrMRI600+ trên OSF, tải 20/09/2026. KT2 C1 hứa bổ sung SHA-256 nhưng **chưa có**. Lệnh sẽ dùng: `sha256sum cirr.zip healthy.zip T2_age_gender_evaluation.csv Healthy_demographics.csv`.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Bỏ ảnh T1W | 310 ảnh theo mô tả bộ dữ liệu | `nb c13:24`; `common.py:82` | Đề tài chỉ dùng T2W |
| Bỏ bản 2D khi đã có 3D | Phụ thuộc gói tải; code không in số | `nb c13:26-27`; `common.py:83-84` | Tránh một BN xuất hiện hai lần |
| Thêm tiền tố `C`/`H` vào ID | 373 BN | `nb c13:49-57`; `common.py:108-114` | ID hai nhóm trùng số, không tách sẽ gộp nhầm hai người |
| Loại volume lệch kích thước với mask | 0 | `nb c13:79-80`; `common.py:122-124` | Mask không dùng được |
| Bỏ lát có gan < 0,5% diện tích | Không in ra | `nb c13:83-84`; `common.py:140` | Lát gần như không có gan |
| Lấy ngẫu nhiên khoảng 25% lát không gan cho U-Net | Lát giữ lại nằm trong 9.180 lát | `nb c23:17-21`; `common.py:200-204` | Dạy U-Net nhận ra lát không có gan mà không lệch lớp |
| Cắt cường độ ở phân vị 0,5 / 99,5 | 373 volume | `nb c13:81-82` | Giảm ảnh hưởng của điểm quá sáng |
| Gán F0 cho người khỏe, 1/2/3 → F1/F2/F3 | 55 / 131 / 114 / 73 BN | `nb c13:45-46` | Tạo thang 4 mức |
| Loại ảnh kém chất lượng | 0, không có bước này | – | Chưa đánh giá chất lượng ảnh |

### D5. Lỗi thượng nguồn

- Lỗi: thiết kế chia tập ban đầu không có tập test độc lập. Bản chạy 16/12 dùng 5-fold trên cả 373 BN, chọn checkpoint trên chính fold báo cáo; đồng thời U-Net được chia riêng 298/37/38 BN, nên phần lớn BN đánh giá phân loại đã có trong tập huấn luyện U-Net.
- Phát hiện ở đâu, khi nào: ghi thành hạn chế (i) trong báo cáo V3 và trong KT2 bản 19/12 (C3, B5); sửa ở lần chạy 25/12/2026. Người phát hiện: 20233735.
- Gốc ở giai đoạn: 1 (lập kế hoạch). Không có quy tắc "tách test theo BN trước mọi mô hình, dùng chung cho cả hai giai đoạn".
- Chi phí sửa: chạy lại toàn bộ 3 giờ 28 phút GPU; giờ công không được ghi lại; 13 commit ngày 26–27/12 để thay notebook, kết quả, README, KT2, báo cáo và slide. Mọi số đều đổi: Dice 0,9487 → 0,9528; QWK lát OOF 0,7080 → 0,7152; QWK BN OOF 0,7575 → 0,7726; thêm kết quả test 0,7265 (lát) và 0,7936 (BN). Mức đổi không thể quy riêng cho việc sửa lỗi vì công thức trộn cũng đổi cùng lúc.
- Phần chưa sửa hết: 75 BN test đã nằm trong kiểm định chéo của bản 16/12 mà nhóm đã xem kết quả. Test vì vậy độc lập về huấn luyện, nhưng không hoàn toàn độc lập về việc chọn thiết kế.
- Mục DMP lẽ ra đã chặn: D2.6 (kiểm tra định kỳ) và D2.1 (khai báo tập test như một sản phẩm dữ liệu có danh sách BN cố định, có checksum).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Từ MRI T2W có xếp được mức xơ gan F0–F3 không? | G2, G5 | DenseNet-121 + ViT-B/16, 5-fold theo BN, ensemble trên test | Test theo BN: **QWK 0,7936 [0,675; 0,875]**; Accuracy 0,6933 [0,587; 0,800]; 97,3% đúng hoặc lệch một mức. Theo lát: QWK 0,7265 [0,626; 0,797] | 75 BN, một nguồn, một seed |
| Khoanh vùng gan tự động được không? | G3 | U-Net ResNet-34 | Dice test 0,9528 (gộp pixel, 75 BN), chưa có CI | Chưa có Dice từng BN |
| Khoanh vùng gan có giúp phân loại không? | G3 | Trộn hình dạng gan, α = 0,7 | **Không có kết quả** | Chưa chạy `ALPHA = 0` |
| Kết quả có đáng tin không? | G1, G4 | Chia theo BN, test riêng, bootstrap | OOF theo BN: QWK 0,7726 [0,722; 0,819], cùng mức với test | Chưa calibration, chưa kiểm định ngoài |

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: **một phần, ở mức nghiên cứu khảo sát.**
  - Trả lời được: mô hình xếp đúng thứ tự khá tốt. Trên test không có BN nào bị đoán lệch ba mức; chỉ 2/75 lệch hai mức (F2 đoán F0).
  - Chưa đủ dùng: nếu gộp thành "có xơ gan / khỏe", test có 58/64 BN xơ gan được nhận ra (độ nhạy 0,906; CI Wilson 0,810–0,956), tức vẫn bỏ sót 6 người. 7/15 ca nặng bị xếp xuống mức vừa (recall F3 0,533; CI 0,301–0,752). Đây là loại sai lầm đắt nhất theo phân tích FP/FN.
  - Không trả lời được: nhãn là đánh giá trên ảnh, nên kết quả nói về mức độ giống bác sĩ đọc phim, không nói về mức xơ hóa mô học.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | **Cao** | Không đổi: một trung tâm; F0 là nhóm riêng; chưa chạy F1–F3 | `nb c13`; `README.md` mục 8 |
| Biến dự báo | Không rõ | **Cao** | Tăng: đã xác định lát test được chọn bằng mặt nạ thật, thông tin không có tại T0 | `nb c13:83-84`; `common.py:140` |
| Kết cục | Cao | **Cao** | Không đổi: nhãn đọc từ chính loại ảnh đầu vào, không đối chiếu sinh thiết; không biết độ đồng thuận giữa người đọc | `Thong_tin_du_lieu.txt` mục 3 |
| Phân tích | Cao | **Cao**, nhưng thấp hơn bản 19/12 | Đã có test riêng cho cả hai giai đoạn và CI theo BN. Còn: cỡ mẫu nhỏ, một seed, chưa calibration, chưa ablation, BN test từng nằm trong CV của bản 16/12 | `nb c15:56-65`, `c69`; `common.py:341-346` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Không có baseline và ablation | `nb c7:2`; `nb c47-c49` không có output | Không nói được mô hình lai hay bước phân vùng có đóng góp gì. Chỉ được viết "quy trình đạt X", không được viết "nhờ Y nên tốt hơn" | **Được**, nếu còn GPU: `python src/train.py --model densenet`, `--model vit`, và `--alpha 0` |
| 2 | Chọn lát bằng mặt nạ thật, kể cả ở test | `nb c13:83-84` | Kết quả test là của quy trình bán tự động; khi chạy thật, lát chọn sai có thể kéo kết quả xuống | **Được**: chọn lại lát bằng mặt nạ U-Net rồi chấm lại, không cần huấn luyện lại |
| 3 | F0 là nhóm riêng và đầu vào thiên về hình dạng gan | Recall F0 11/11 ở test, precision F0 chỉ 0,647; `nb c27:57` để kết cấu gan còn 30%; `fig10_xai.jpg` có vùng sáng ngoài gan | Không loại trừ được việc học khác biệt ảnh thay vì bệnh. QWK 4 lớp có thể cao hơn khả năng phân mức thật giữa F1, F2, F3 | **Một phần**: chạy riêng F1–F3 được; kiểm định ngoài thì không kịp |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude | Soạn và sửa file KT3 này từ repo và KT2 (đọc notebook, lịch sử git, chạy script kiểm tra, tra 2/3 số liệu y văn ở B5); soạn phụ lục FAIR/TRIPOD+AI/PROBAST+AI | Chưa kiểm chứng đầy đủ; các mục chưa đối chiếu được ghi rõ trong bài |
| Claude | Hỗ trợ viết, sửa code, tóm tắt bài báo, rà soát số liệu (đã khai ở KT2 D) | Chạy code và đối chiếu output notebook; kiểm tra số bệnh nhân trùng giữa train và validation |
