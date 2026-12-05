# F-OAL: Tái lập Thực nghiệm Đa Miền, Phân tích Phản biện Lý thuyết & Kiểm chứng Poster A2

[![CI (CPU Unit & Reproducibility Tests)](https://github.com/caoban123/F-OAL/actions/workflows/ci.yml/badge.svg)](https://github.com/caoban123/F-OAL/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0F2942)
![Conference](https://img.shields.io/badge/NeurIPS_2024-Rank_A*%20(ICORE)-0F766E)
![Paradigm](https://img.shields.io/badge/OCIL-Forward--Only%20%7C%20Zero--Replay-0284C7)

> **Đồ án Môn học:** Nhập môn Học máy (*Introduction to Machine Learning*) — Khoa Công nghệ Thông tin, Trường ĐHKHTN, ĐHQG-HCM (HCMUS)
> **Nhóm thực hiện (Nhóm 12):** **Nguyễn Cao Bản · Võ Thái Thành · Phan Thế Phong** (`MSSV: 24122014 · 24122029 · 24122050`)
> **Bài báo gốc:** Huiping Zhuang\*, Yuchen Liu\*, Run He, Kai Tong, Ziqian Zeng, Cen Chen, Yi Wang, Lap-Pui Chau — *"F-OAL: Forward-only Online Analytic Learning with Fast Training and Low Memory Footprint in Class Incremental Learning"*, **NeurIPS 2024** ([Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/48ffa38c13078d6ce26b328e7f373243-Abstract-Conference.html) · [PDF](https://papers.neurips.cc/paper_files/paper/2024/file/48ffa38c13078d6ce26b328e7f373243-Paper-Conference.pdf) · [Mã nguồn tác giả](https://github.com/liuyuchen-cz/F-OAL)).

---

## Cổng Điều hướng Nhanh cho Giảng viên & Người chấm (Executive Hub)

### A. Trung tâm Báo cáo Trực tuyến Weights & Biases (`hcmus-foal-reproduction`)

Toàn bộ thực nghiệm từ Lab 1 (Tái lập) đến Lab 2 & Poster A2 (`E1`, `E3`, `P0–P10`) được quản lý tập trung trên một W&B Project công khai duy nhất: **[`hcmus-foal-reproduction`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction)**. Để thuận tiện nhất khi chấm bài, hệ thống cung cấp **2 chế độ xem đồng bộ**:
* **Xem Báo cáo Tổng hợp & Đồ thị Đối sánh Đa Mô hình (Khuyên dùng đầu tiên):** Mở **4 trang W&B Report công khai** dưới đây (mỗi biểu đồ đã khóa bộ lọc cố định, xem đầy đủ không cần đăng nhập).
* **Xem Chi tiết Từng Lượt chạy Đơn lẻ (`Overview`, `Charts`, `Logs`, `Artifacts`):** Nhấp vào từng mã Run ở **[Mục 6](#6-hệ-thống-đăng-ký-thực-nghiệm-wb--kiểm-toán-nguồn-gốc-provenance)** (Workspace đã chuẩn hóa mục `Charts` tự động ở Trang 1 và đồng bộ đầy đủ khóa `summary/*_pct`).

| STT | Chuyên đề Báo cáo Trực tuyến (Public W&B Reports) | Tập dữ liệu / Chặng | Đường dẫn Trực tiếp |
| :---: | :--- | :---: | :--- |
| **1** | **Tái lập Kết quả, So sánh Baselines & Chuỗi Chẩn đoán C1–C3** | **CIFAR-100** *(Core Scope)* | [Mở W&B Report CIFAR-100](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-T-i-l-p-k-t-qu-v-ph-n-t-ch-th-c-nghi-m-tr-n-b-d-li-u-CIFAR-100--VmlldzoxODI2NDExMA) |
| **2** | **Tái lập Thực nghiệm, Baselines & Phân tích Ablation Đa Seed** | **DTD** *(Cross-Domain)* | [Mở W&B Report DTD](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-T%C3%A1i-l%E1%BA%ADp-th%E1%BB%B1c-nghi%E1%BB%87m-v%C3%A0-ph%C3%A2n-t%C3%ADch-ablation-tr%C3%AAn-DTD--VmlldzoxODI3ODAxMQ) |
| **3** | **Thí nghiệm Loại bỏ Thành phần (Table 4) & Kiểm soát C1–C3** | **FGVC-Aircraft** *(Fine-Grained)* | [Mở W&B Report FGVC-Aircraft](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-Th%C3%AD-nghi%E1%BB%87m-lo%E1%BA%A1i-b%E1%BB%8F-th%C3%A0nh-ph%E1%BA%A7n-tr%C3%AAn-FGVC-Aircraft--VmlldzoxODI3NTM0Mg) |
| **4** | **Giải thích Poster A2: Học một lượt, ít quên, nhưng dựa trên hai giả định ngầm** | **Lab 2 & Poster (`E1/E3` + `P0–P10`)** | [Mở W&B Report Poster A2 & Lab 2](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-Gi%E1%BA%A3i-th%C3%ADch-poster-A2-h%E1%BB%8Dc-m%E1%BB%99t-l%C6%B0%E1%BB%A3t-%C3%ADt-qu%C3%AAn-nh%C6%B0ng-d%E1%BB%B1a-tr%C3%AAn-hai-gi%E1%BA%A3-%C4%91%E1%BB%8Bnh-ng%E1%BA%A7m--VmlldzoxODM1OTE5Mg) |

### B. Bảng Ánh xạ Toàn bộ Học liệu Theo Cấu trúc Đánh giá HCMUS

| Chặng Đồ án | Trọng tâm Khoa học & Kỹ thuật | Mã nguồn Chính | Tài liệu Báo cáo & Sản phẩm Nộp |
| :--- | :--- | :--- | :--- |
| **Checklist Tuân thủ** | Đối chiếu 13 tiêu chí bắt buộc của HCMUS Lab Book trên `main` | Toàn bộ repo `main` | [`docs/TEACHER_COMPLIANCE_CHECKLIST.md`](docs/TEACHER_COMPLIANCE_CHECKLIST.md) · [`docs/hcmus_core_scope_matrix.md`](docs/hcmus_core_scope_matrix.md) |
| **Clean-Room Core** | Tự hiện thực F-OAL từ công thức bài báo (`FrozenViT`, `FF`, `SP`, `Woodbury RLS`) | [`src/foal/`](src/foal/) · [`tests/`](tests/) | [`README_IMPLEMENTATION.md`](README_IMPLEMENTATION.md) · [`docs/repository_structure.md`](docs/repository_structure.md) |
| **Lab 1 — Tái lập & Mở rộng** | Headline Table 2 + Multi-Seed Table 4 (36 runs) + Chẩn đoán C0–C3 trên **CIFAR-100, DTD, Aircraft** | [`scripts/reproduce_cifar100.py`](scripts/reproduce_cifar100.py) · [`configs/`](configs/) | [`docs/CIFAR100_FINAL_REPRODUCTION_REPORT.md`](docs/CIFAR100_FINAL_REPRODUCTION_REPORT.md) · [`docs/dtd_ablation_report.md`](docs/dtd_ablation_report.md) · [`docs/aircraft_ablation_report_vi.md`](docs/aircraft_ablation_report_vi.md) |
| **Milestone 3 — Critical Analysis** | Kiểm toán giả định ẩn, lỗi nội tại PDF, điểm mạnh (`S1–S3`), hạn chế lý thuyết & luật bác bỏ đặt trước khi chạy | — | [`docs/CRITICAL_ANALYSIS_REPORT.md`](docs/CRITICAL_ANALYSIS_REPORT.md) · [`poster/README.md`](poster/README.md) · [`docs/Limitations_2.md`](docs/Limitations_2.md) |
| **Lab 2 — Empirical Demo (`E1/E3` + `P0–P10`)** | Thực nghiệm **Long-Tail (`E1`, `P4`)**, **Frozen Backbone Ceiling (`P9`, ImageNet-R vs CIFAR-100)**, **Head/Backbone/Replay Swaps (`P2`, `P3`, `P10` ER & DER++)**, **Scaling/GCV/Float32/Drift (`E3`, `P5–P8`)** | [`src/foal/critical_analysis.py`](src/foal/critical_analysis.py) · [`src/foal/poster/`](src/foal/poster/) · [`scripts/poster/`](scripts/poster/) | [`poster/README.md`](poster/README.md) · [`results/poster/p9_frozen_ceiling/RESULTS.md`](results/poster/p9_frozen_ceiling/RESULTS.md) · [`docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md`](docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md) |
| **Poster Workshop (Bản nộp chính thức: tiếng Anh)** | Poster khoa học **1 slide `Portrait A2 (420 × 594 mm)`**, bản tiếng Anh dịch từ `v5` và sửa trên Canva + Kịch bản bảo vệ 3.5 phút & 15 câu vấn đáp | [`scripts/build_poster_a2_v2.py`](scripts/build_poster_a2_v2.py) · [`scripts/build_poster_assets_v2.py`](scripts/build_poster_assets_v2.py) (dựng `v5`) | **[`poster/F-OAL_Poster_A2_EN.pptx`](poster/F-OAL_Poster_A2_EN.pptx)** · [`poster/F-OAL_Poster_A2_EN.pdf`](poster/F-OAL_Poster_A2_EN.pdf) · [`poster/F-OAL_Poster_A2_EN_preview.png`](poster/F-OAL_Poster_A2_EN_preview.png) · [`docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md`](docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md) |

### Mục lục Nội dung
1. [Kiến trúc Hệ thống, Cấu trúc Mã nguồn & Thư viện Phụ trợ](#1-kiến-trúc-hệ-thống-cấu-trúc-mã-nguồn--thư-viện-phụ-trợ)
2. [Hướng dẫn Cài đặt & Chạy Lại Nhanh (Quick Start)](#2-hướng-dẫn-cài-đặt--chạy-lại-nhanh-quick-start)
3. [Giới thiệu Toàn diện & Nền tảng Toán học Bài báo F-OAL (NeurIPS 2024)](#3-giới-thiệu-toàn-diện--nền-tảng-toán-học-bài-báo-f-oal-neurips-2024)
4. [Giai đoạn I — Kết quả Tái lập Thực nghiệm & Giải mã Chênh lệch Đa Tập Dữ Liệu](#4-giai-đoạn-i--kết-quả-tái-lập-thực-nghiệm--giải-mã-chênh-lệch-đa-tập-dữ-liệu)
5. [Giai đoạn II — Phân tích Phản biện, Thực nghiệm `E1/E3` & `P0–P10` và Poster A2 (`v5`)](#5-giai-đoạn-ii--phân-tích-phản-biện-thực-nghiệm-e1e3--p0p10-và-poster-a2-v5)
6. [Hệ thống Đăng ký Thực nghiệm W&B & Kiểm toán Nguồn gốc (Provenance)](#6-hệ-thống-đăng-ký-thực-nghiệm-wb--kiểm-toán-nguồn-gốc-provenance)
7. [Bản đồ Toàn bộ Tài liệu Chuyên sâu (`docs/*.md`, `poster/`) & Tài liệu Tham khảo](#7-bản-đồ-toàn-bộ-tài-liệu-chuyên-sâu-docsmd-poster--tài-liệu-tham-khảo)

---

## 1. Kiến trúc Hệ thống, Cấu trúc Mã nguồn & Thư viện Phụ trợ

### 1.1. Sơ đồ Kiến trúc Toàn Hệ thống

```mermaid
flowchart LR
    subgraph Data["1. Luồng Dữ liệu OCIL (1-Pass, 0-Replay)"]
        D1["CIFAR-100 (uoft-cs/cifar100)"]
        D2["DTD (tanganke/dtd)"]
        D3["FGVC-Aircraft (HF Split)"]
        D4["ImageNet-R (axiong/imagenet-r, P9)"]
    end

    subgraph Core["2. Lõi F-OAL Tự Hiện thực (src/foal/)"]
        B["FrozenViT (ViT-B/16, ∇θ = 0)"]
        FF["Feature Fusion (12-Block CLS Avg + LN, d=768)"]
        SP["Smooth Projection φ(x) = σ(hP) ∈ (0,1)^D"]
        RLS["OnlineRidgeRLS (Woodbury float64, R_t & W_t)"]
        B --> FF --> SP --> RLS
    end

    subgraph Lab2["3. Hệ thống Phản biện & Giải pháp (Lab 2 + P0–P10)"]
        FD1["Hướng 1: BalancedOnlineRidgeRLS & AIR (E1, P4)"]
        FD2["Hướng 2: First-Task ViT Fine-Tune + Freeze (P9)"]
        COMP["Đối chứng Độc lập: NCM, SLDA, RanPAC, ER, DER++, GCV, λ-RLS (P1–P10)"]
        SP --> FD1
        B --> FD2
        FF --> COMP
    end

    subgraph Eval["4. Đánh giá, Kiểm toán & Poster A2"]
        M["Metrics (A_bar, A_last, F_past, F_code)"]
        WB["W&B Project (4 Reports + Lab 1 + Lab 2 + 22 Poster Summary Runs)"]
        PT["Portrait A2 Poster v5 (.pptx)"]
    end

    Data --> B
    RLS --> M
    FD1 --> M
    FD2 --> M
    COMP --> M
    M --> WB
    M --> PT
```

### 1.2. Tổ chức Thư mục Cốt lõi (Chi tiết xem [`docs/repository_structure.md`](docs/repository_structure.md))

* **[`src/foal/`](src/foal/) — Lõi thuật toán tự hiện thực hoàn toàn từ mô tả toán học của bài báo:**
  * [`backbone.py`](src/foal/backbone.py) & [`feature_fusion.py`](src/foal/feature_fusion.py): Nạp ViT-B/16 đóng băng và hợp nhất trung bình cộng CLS token qua 12 khối Transformer kèm `LayerNorm` cuối ($d_{\text{in}} = 768$).
  * [`projection.py`](src/foal/projection.py): Phép chiếu ngẫu nhiên cố định $\boldsymbol{\phi}(x) = \sigma(\mathbf{h}\mathbf{P})$ hỗ trợ 3 chế độ kiểm soát phương sai (`P0` Gaussian chuẩn, `P1` Official Uniform, `P2` Gaussian khớp phương sai).
  * [`rls.py`](src/foal/rls.py) & [`model.py`](src/foal/model.py): Bộ phân loại giải tích `OnlineRidgeRLS` cập nhật đệ quy bằng đồng nhất thức Woodbury và `torch.linalg.solve` ở `float64`, mở rộng cột phân loại động khi có lớp mới.
  * [`critical_analysis.py`](src/foal/critical_analysis.py): Module **Lab 2** chứa `BalancedOnlineRidgeRLS` (`Hướng 1` / `FD1`), `compute_trace_scaled_gamma` (`FD2`), luồng Long-Tail (`E1`) và nhiễu ảnh tất định.
  * **[`src/foal/poster/`](src/foal/poster/):** Hệ thống kiểm chứng mở rộng **`P0–P10`**: tự hiện thực các đầu phân loại đối chứng **NCM, Deep SLDA, RanPAC, AIR-weighted RLS, Forgetting-Factor $\lambda$-RLS** ([`heads.py`](src/foal/poster/heads.py)), bộ nạp **ImageNet-R** ([`imagenet_r.py`](src/foal/poster/imagenet_r.py)), bộ quét lưới đóng & GCV ([`ridge_grid.py`](src/foal/poster/ridge_grid.py)), và khung chạy luồng thống nhất ([`stream.py`](src/foal/poster/stream.py)).
  * [`baselines/`](src/foal/baselines/) & [`dataset_adapters/`](src/foal/dataset_adapters/): Baseline **Experience Replay (`er.py`)**, **LwF (`lwf.py`, `official_lwf.py`)** và bộ nạp Hugging Face cho DTD & FGVC-Aircraft.
* **[`configs/`](configs/) · [`scripts/`](scripts/) · [`scripts/poster/`](scripts/poster/) · [`notebooks/`](notebooks/) · [`results/`](results/) · [`poster/`](poster/) · [`tests/`](tests/) · [`docs/`](docs/):** Tách biệt rõ cấu hình YAML, CLI scripts, notebooks GPU, kết quả JSON/CSV/PNG đã kiểm toán, Poster `v5` và hệ thống kiểm thử đơn vị (bao gồm [`tests/test_critical_analysis.py`](tests/test_critical_analysis.py) và [`tests/test_poster_heads.py`](tests/test_poster_heads.py)).

### 1.3. Phân định Minh bạch Thư viện Phụ trợ Tái sử dụng (External Dependencies)
Tuân thủ quy tắc hiện thực của môn học, các thư viện ngoài chỉ phục vụ hạ tầng tensor, nạp dữ liệu/trọng số tiền huấn luyện và ghi nhận thực nghiệm:
* **`torch`, `torchvision`:** Phép toán ma trận/tensor, biến đổi kích thước ảnh và `DataLoader`.
* **`timm`:** Tải trọng số ViT-B/16 tiền huấn luyện (`augreg2_in21k_ft_in1k`, `augreg_in1k`, `vit_base_patch14_dinov2.lvd142m`).
* **`datasets` (Hugging Face):** Tải tự động `uoft-cs/cifar100`, `tanganke/dtd`, `Multimodal-Fatima/FGVC_Aircraft_train` / `_test` và `axiong/imagenet-r` trực tiếp bằng code.
* **`wandb`, `PyYAML`, `numpy`, `pytest`, `matplotlib`, `pandas`, `python-pptx`, `Pillow`:** Quản lý cấu hình, theo dõi thực nghiệm, kiểm thử tự động, vẽ biểu đồ và đóng gói Poster A2 (không tham gia vào lõi thuật toán F-OAL hay các đầu phân loại tự cài).

---

## 2. Hướng dẫn Cài đặt & Chạy Lại Nhanh (Quick Start)

Yêu cầu **Python 3.10+** (hướng dẫn chi tiết từng tham số xem tại [`README_IMPLEMENTATION.md`](README_IMPLEMENTATION.md) và [`poster/README.md`](poster/README.md)):

```bash
# 1. Khởi tạo môi trường ảo & cài đặt thư viện
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# 2. Chạy toàn bộ bộ kiểm thử đơn vị CPU-safe (tương đương GitHub Actions CI)
python -m pytest -q \
  --ignore=tests/test_checkpoint_roundtrip.py \
  --ignore=tests/test_rls_real_features.py \
  --ignore=tests/test_vit_transforms.py

# 3. Chạy Smoke Test đầu-cuối trên CPU (~45 giây, 2 tasks, không cần W&B key, không ghi đè results/)
python -m scripts.reproduce_cifar100 --mode smoke

# 4. Chạy Full Reproduction CIFAR-100 (10 tasks x 10 lớp, khuyến nghị GPU T4/A100)
python -m scripts.reproduce_cifar100 --mode full --config configs/c3_d_bilinear_raw.yaml --seed 42

# 5. Chạy kiểm thử chuyên biệt cho Lab 2 & bộ thí nghiệm Poster P0–P10
python -m pytest -v tests/test_critical_analysis.py tests/test_poster_heads.py

# 6. Tái xuất đồ họa & đóng gói lại Poster A2 v5 tiếng Việt (theme_classic, Cambria); bản nộp tiếng Anh sửa trên Canva, không dựng bằng script
# PowerShell: $env:POSTER_THEME="classic"; python scripts/build_poster_assets_v2.py; python scripts/build_poster_a2_v2.py poster/F-OAL_Poster_A2_v5.pptx
POSTER_THEME=classic python scripts/build_poster_assets_v2.py
POSTER_THEME=classic python scripts/build_poster_a2_v2.py poster/F-OAL_Poster_A2_v5.pptx
```

* **Phân biệt rõ 3 mức độ xác minh:**
  1. **`smoke verified`:** Đã kiểm chứng chạy thông suốt đầu-cuối trên CPU qua `--mode smoke` và các unit tests (`test_rls.py`, `test_critical_analysis.py`, `test_poster_heads.py`).
  2. **`full execution supported`:** Toàn bộ scripts/notebooks 10 tasks (`Lab 1`, `Lab 2`, `P0–P10`) sẵn sàng thực thi lại từ đầu khi có GPU.
  3. **`numerical reproduction verified`:** Mọi số liệu báo cáo đều được xuất từ các lượt chạy thực tế đã kiểm toán trong `results/` và đồng bộ công khai trên W&B.

---

## 3. Giới thiệu Toàn diện & Nền tảng Toán học Bài báo F-OAL (NeurIPS 2024)

### 3.1. Hồ sơ Xuất bản & Tóm tắt Nghiên cứu

* **Tên công trình:** *F-OAL: Forward-only Online Analytic Learning with Fast Training and Low Memory Footprint in Class Incremental Learning*.
* **Nhóm tác giả:** Huiping Zhuang\*, Yuchen Liu\*, Run He, Kai Tong, Ziqian Zeng, Cen Chen, Yi Wang và Lap-Pui Chau (*South China University of Technology, East China Normal University, Singapore Management University, The Hong Kong Polytechnic University*).
* **Nơi công bố:** Hội nghị *Advances in Neural Information Processing Systems* lần thứ 38 (**NeurIPS 2024**, Main Conference Track, tr. 41517–41538) — Xếp hạng **A\*** theo [ICORE2026](https://portal.core.edu.au/conf-ranks/98/).
* **Lĩnh vực:** Học máy (*Machine Learning*), Học liên tục (*Continual Learning*), Học tăng dần theo lớp trực tuyến (*Online Class-Incremental Learning — OCIL*), Thị giác máy tính (*Computer Vision*).
* **Liên kết gốc:** [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/48ffa38c13078d6ce26b328e7f373243-Abstract-Conference.html) · [Full Paper PDF](https://papers.neurips.cc/paper_files/paper/2024/file/48ffa38c13078d6ce26b328e7f373243-Paper-Conference.pdf) · [Official Author GitHub (`liuyuchen-cz/F-OAL`)](https://github.com/liuyuchen-cz/F-OAL).

**Tóm tắt ý tưởng trung tâm:**
F-OAL là một phương pháp **Online Class-Incremental Learning (OCIL)** được đề xuất nhằm giải quyết đồng thời ba thách thức lớn: hạn chế hiện tượng **Quên thảm khốc (*Catastrophic Forgetting*)**, rút ngắn tối đa thời gian huấn luyện và cắt giảm mức tiêu thụ bộ nhớ GPU. Khác với phần lớn các mô hình Deep Learning truyền thống phụ thuộc vào lan truyền ngược (*Backpropagation*) và bộ đệm phát lại (*Experience Replay*), F-OAL sử dụng một **Vision Transformer (ViT-B/16) tiền huấn luyện đóng băng hoàn toàn**, kết hợp tuần tự với **Feature Fusion**, **Smooth Projection** và một **Analytic Classifier**. Bằng cách chuyển bài toán học bộ phân loại từ tối ưu lặp bằng Gradient Descent sang bài toán **Hồi quy Ridge (*Ridge Regression*) có nghiệm đóng**, rồi cập nhật nghiệm đó theo từng mini-batch bằng **Bình phương Tối thiểu Đệ quy (*Recursive Least Squares — RLS*)**, F-OAL tiếp nhận luồng dữ liệu mới liên tục trong một lượt duyệt duy nhất mà không cần lưu giữ bất kỳ ảnh huấn luyện cũ nào.

---

### 3.2. Bối cảnh Bài toán: Từ Học Máy Tĩnh đến Online Class-Incremental Learning (OCIL)

1. **Class-Incremental Learning (CIL):**
   Trong học máy cổ điển, mô hình giả định toàn bộ tập lớp cần nhận dạng đã có mặt đầy đủ ngay từ lúc huấn luyện. Tuy nhiên, trong thế giới thực (robot tự hành, giám sát công nghiệp, thương mại điện tử), các danh mục đối tượng mới xuất hiện liên tục theo thời gian. Ở bài toán **CIL**, chẳng hạn trên CIFAR-100, mô hình ban đầu chỉ học 10 lớp đầu tiên; sang giai đoạn thứ hai, mô hình nhận thêm dữ liệu của 10 lớp mới và lúc kiểm thử phải phân biệt chính xác tất cả **20 lớp đã từng thấy** (mà không được cung cấp nhãn định danh giai đoạn — *task-agnostic inference*), tiếp diễn cho đến đủ 100 lớp. Trở ngại lớn nhất của CIL là **Catastrophic Forgetting**: việc cập nhật tham số mạng cho các lớp mới làm biến dạng vùng quyết định của các lớp cũ, khiến độ chính xác trên kiến thức quá khứ sụp đổ nhanh chóng.
2. **Online Class-Incremental Learning (OCIL):**
   **OCIL** đặt thêm ràng buộc khắc nghiệt về luồng dữ liệu thời gian thực: thay vì được phép lưu toàn bộ tập dữ liệu của một task để lặp lại qua hàng chục epoch (*offline CIL*), mô hình chỉ tiếp nhận một chuỗi các mini-batch tuần tự:
   $$\mathcal{D}_1 \longrightarrow \mathcal{D}_2 \longrightarrow \cdots \longrightarrow \mathcal{D}_t, \qquad \mathcal{D}_t = (\mathbf{X}_t, \mathbf{Y}_t)$$
   Mỗi mẫu $(\mathbf{x}_i, y_i)$ đi qua hệ thống **đúng một lần duy nhất (*one-pass*)** rồi bị loại bỏ ngay sau khi xử lý.
   > **Lưu ý khái niệm quan trọng:** *Online Learning* trong F-OAL **không** đồng nghĩa với *Unsupervised Learning*. Dữ liệu huấn luyện trong luồng $\mathcal{D}_t$ vẫn đi kèm nhãn thực $\mathbf{Y}_t$ (*Online Supervised Learning*); tính từ *online* nhấn mạnh việc dữ liệu đến theo luồng tuần tự từng lô nhỏ và giới hạn chỉ duyệt một lần.

---

### 3.3. Hạn chế của các Phương pháp Tiền nhiệm & Bốn Đóng góp của F-OAL

Trước F-OAL, các công trình giải bài toán CIL / OCIL chia thành ba nhánh chính nhưng đều vướng phải những đánh đổi khó dung hòa:

| Nhóm Phương pháp | Đại diện Điển hình | Lưu Ảnh Cũ (Replay) | Cần Backprop | Học 1-Pass Theo Mini-batch | Nút thắt Cốt lõi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Experience Replay** | ER, DER++, iCaRL, SCR, DVC, PCR, OCM | Có | Có | Có | Tốn bộ nhớ lưu trữ, thời gian huấn luyện chậm do lặp lại gradient trên mẫu cũ, và **rủi ro vi phạm quyền riêng tư dữ liệu**. |
| **2. Exemplar-Free (Gradient)** | LwF, EWC, SLCA, EASE, LAE | Không | Có | Khó ổn định | Dưới luồng 1-pass rất dễ rơi vào hai thái cực: hoặc chỉ nhớ lớp vừa học (*recency collapse*), hoặc quá cứng nhắc không học nổi lớp mới (*catastrophic rigidity*). |
| **3. Analytic CL Thế hệ trước** | ACIL, DS-AL | Không | Cần ở Base Phase | Chưa hỗ trợ hoàn chỉnh | Đòi hỏi giai đoạn huấn luyện nền (*base-training*) nhiều epoch bằng Backpropagation trên một tập lớp lớn ban đầu, khó chạy trực tiếp từ con số 0 trên luồng mini-batch online. |
| **4. F-OAL (Bài báo nghiên cứu)** | **Zhuang et al., NeurIPS 2024** | **Không (`0`)** | **Không (`Forward-Only`)** | **Có (Từ lô đầu tiên)** | Khắc phục cả ba nút thắt nhờ kết hợp Frozen Pre-trained ViT + FF + SP với cập nhật đệ quy Woodbury RLS trực tiếp theo từng mini-batch. |

Từ đó, bài báo xác lập **4 đóng góp chính**:
1. Mở rộng thành công khung **Analytic Continual Learning (ACL)** sang bối cảnh **Online Class-Incremental Learning** một lượt duyệt, vận hành hoàn toàn tuyến xuôi (*Forward-only*) ngay từ mini-batch đầu tiên mà không cần giai đoạn huấn luyện nền.
2. Đề xuất tổ hợp trích xuất biểu diễn không cần tinh chỉnh mạng (**Frozen Encoder + Feature Fusion + Smooth Projection**), vừa loại bỏ chi phí tính gradient trên backbone vừa khai thác hiệu quả đặc trưng đa tầng cho các bài toán phân loại tinh (*fine-grained*).
3. Xây dựng cơ chế cập nhật **Analytic Classifier bằng Recursive Least Squares (RLS)** theo từng mini-batch nhỏ với cột phân loại mở rộng động, đảm bảo nghiệm thu được trùng khít với nghiệm Hồi quy Ridge toàn cục trên toàn bộ dữ liệu tích lũy mà không cần lưu lại mẫu gốc.
4. Thực nghiệm toàn diện trên **6 bộ dữ liệu chuẩn** chứng minh sự cân bằng vượt trội giữa độ chính xác, tốc độ huấn luyện và mức tiêu thụ VRAM GPU.

---

### 3.4. Giải phẫu Chi tiết Bốn Thành phần Kiến trúc của F-OAL

#### 3.4.1. Frozen Pre-trained Encoder (`ViT-B/16`)
F-OAL sử dụng mạng **Vision Transformer cơ sở (`ViT-B/16`)** đã tiền huấn luyện làm bộ trích xuất đặc trưng và **đóng băng toàn bộ $85.8$ triệu tham số** ($\nabla_\theta = 0$) xuyên suốt quá trình học tăng dần. Thiết kế này mang lại hai lợi ích nền tảng: loại bỏ hoàn toàn gánh nặng tính gradient & lưu đồ thị kích hoạt trung gian (*intermediate activations*) của Backpropagation, đồng thời giữ không gian biểu diễn bất biến (*zero representation drift*) để các thống kê bậc hai ở tầng phân loại luôn có hiệu lực. *(Đánh đổi chí mạng của việc đóng băng này — trần hiệu năng trên dữ liệu xa miền pretrain — được kiểm chứng trực tiếp ở Mục 5.3).*

#### 3.4.2. Feature Fusion (`FF` — Hợp nhất Đặc trưng Đa Tầng, `Eq. 2`)
Thay vì chỉ lấy đầu ra của khối Transformer cuối cùng (khối thứ $L = 12$), F-OAL trích xuất token phân loại `[CLS]` sau mỗi khối $\ell \in \{1, \dots, L\}$ và lấy trung bình cộng trước khi đi qua tầng chuẩn hóa `LayerNorm` cuối:

$$\mathbf{h}_{\text{fusion}}(x) = \mathrm{LayerNorm}\!\left(\frac{1}{L}\sum_{\ell=1}^{L} \mathbf{h}^{(\ell)}_{\text{CLS}}(x)\right) \in \mathbb{R}^{d_{\text{in}}}, \qquad d_{\text{in}} = 768$$

Các khối Transformer nông và trung gian bảo lưu nhiều chi tiết hình thái cục bộ, biên cạnh và họa tiết tần số cao; nhờ đó **Feature Fusion** giúp tăng đáng kể khả năng phân biệt trên các miền phân loại tinh (**FGVC-Aircraft**) và kết cấu bề mặt (**DTD**).

#### 3.4.3. Smooth Projection (`SP` — Phép chiếu Ngẫu nhiên Phi tuyến Cố định, `Eq. 3`)
Vector $\mathbf{h}_{\text{fusion}}(x) \in \mathbb{R}^{768}$ tiếp tục được chiếu qua một ma trận trọng số ngẫu nhiên **khởi tạo một lần duy nhất rồi giữ cố định** $\mathbf{P} \in \mathbb{R}^{d_{\text{in}} \times D}$ (cấu hình chính $D = 1{,}000$) kết hợp hàm kích hoạt trơn Sigmoid $\sigma(u) = (1 + e^{-u})^{-1}$:

$$\boldsymbol{\phi}(x) = \sigma\!\left(\mathbf{h}_{\text{fusion}}(x)\mathbf{P}\right) \in (0, 1)^D$$

Theo **Định lý Cover (1965)**, phép ánh xạ phi tuyến sang không gian đặc trưng ngẫu nhiên rộng hơn giúp các lớp khó trở nên dễ tách tuyến tính hơn mà vẫn giữ cố định hệ quy chiếu đặc trưng cho cập nhật RLS.
> **Đính chính mô tả từ kiểm toán `C1`:** Mục 3.1 (trang 4) bài báo viết các phần tử của $\mathbf{P}$ lấy từ *"normal distribution"* mà bỏ sót hệ số phương sai theo chiều đầu vào $1/d_{\text{in}}$. Trong code gốc, tác giả dùng mặc định `nn.Linear(768, 1000, bias=False)` (Kaiming uniform $\mathcal{U}(-1/\sqrt{768}, +1/\sqrt{768})$); nếu cài theo chữ $\mathcal{N}(0, 1)$, hơn $81\%$ đầu ra Sigmoid bão hòa cứng về $0$ hoặc $1$.

#### 3.4.4. Analytic Classifier (`AC` — Bộ phân loại Giải tích Hồi quy Ridge, `Eq. 4–5`)
Gọi $\boldsymbol{\Phi} \in \mathbb{R}^{V \times D}$ là ma trận đặc trưng tích lũy của $V$ mẫu đã thấy và $\mathbf{Y} \in \{0, 1\}^{V \times C}$ là ma trận nhãn One-Hot. Analytic Classifier cực tiểu hóa hàm mục tiêu **Ridge Regression** với hệ số chính quy hóa $\gamma > 0$ ($\gamma = 1$ theo paper):

$$\mathbf{W}^* = \arg\min_{\mathbf{W} \in \mathbb{R}^{D \times C}} \left(\|\boldsymbol{\Phi}\mathbf{W} - \mathbf{Y}\|_F^2 + \gamma\|\mathbf{W}\|_F^2\right) = \left(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \gamma\mathbf{I}_D\right)^{-1}\boldsymbol{\Phi}^\top\mathbf{Y}$$

---

### 3.5. Cơ chế Cập nhật Đệ quy Bình phương Tối thiểu (Recursive Least Squares — RLS)

#### 3.5.1. Ma trận Trạng thái $\mathbf{R}_t$ & Hai Phương trình Cập nhật Woodbury (`Eq. 10–13`)
Thay vì lưu $\boldsymbol{\Phi}$ và $\mathbf{Y}$, F-OAL duy trì ma trận hiệp phương sai nghịch đảo cố định cỡ $D \times D$:
$$\mathbf{R}_t = \left(\gamma\mathbf{I}_D + \sum_{i=1}^{t}\mathbf{H}_i^\top\mathbf{H}_i\right)^{-1} \in \mathbb{R}^{D \times D}$$
Khởi tạo $\mathbf{R}_0 = \gamma^{-1}\mathbf{I}_D, \mathbf{W}_0 = \mathbf{0}$. Khi mini-batch mới $(\mathbf{H}_t \in \mathbb{R}^{S \times D}, \mathbf{Y}_t \in \mathbb{R}^{S \times C_t})$ cỡ $S$ xuất hiện (nếu có lớp mới, ghép thêm các cột $\mathbf{0}$ vào bên phải $\mathbf{W}_{t-1}$, còn $\mathbf{R}_{t-1}$ giữ nguyên cỡ $D \times D$):

$$\mathbf{R}_t = \mathbf{R}_{t-1} - \mathbf{R}_{t-1}\mathbf{H}_t^\top\left(\mathbf{I}_S + \mathbf{H}_t\mathbf{R}_{t-1}\mathbf{H}_t^\top\right)^{-1}\mathbf{H}_t\mathbf{R}_{t-1}$$

$$\mathbf{W}_t = \mathbf{W}_{t-1} + \mathbf{R}_t\mathbf{H}_t^\top\left(\mathbf{Y}_t - \mathbf{H}_t\mathbf{W}_{t-1}\right)$$

#### 3.5.2. Ví dụ Tính toán Từng Bước Minh họa Tính Khớp Tuyệt đối (*Exact Joint Equivalence*)
Xét bài toán tối giản $D = 1, C = 1, \gamma = 1 \implies R_0 = 1, W_0 = 0$:
* **Bước 1 — nhận $(H_1 = 1, Y_1 = 1)$ rồi loại bỏ:** $R_1 = 1 - \frac{1}{1+1} = \frac{1}{2}$, $W_1 = 0 + \frac{1}{2}(1 - 0) = \frac{1}{2}$.
* **Bước 2 — nhận $(H_2 = 1, Y_2 = 0)$:** $R_2 = \frac{1}{2} - \frac{1/4}{3/2} = \frac{1}{3}$, $W_2 = \frac{1}{2} + \frac{1}{3}(0 - \frac{1}{2}) = \frac{1}{3}$.
* **Đối chứng học gộp toàn cục (*Joint Offline Ridge*):** $W^* = \frac{1\cdot 1 + 1\cdot 0}{1^2 + 1^2 + 1} = \frac{1}{3} \equiv W_2$.

Nghiệm cập nhật đệ quy trùng khít tuyệt đối với nghiệm giải đồng thời trên toàn bộ lịch sử dữ liệu mà không cần lưu lại mẫu cũ, từ đó triệt tiêu thiên lệch thời gian (*recency bias*) của SGD 1-pass.

---

### 3.6. Phân tích Độ phức tạp Không gian & Thời gian

* **Không gian trạng thái:** Hai ma trận $\mathbf{R} \in \mathbb{R}^{D \times D}$ và $\mathbf{W} \in \mathbb{R}^{D \times C}$ chiếm $\mathcal{O}(D^2 + DC)$ — hằng số theo độ dài luồng dữ liệu (`7.63 MB` cho $\mathbf{R}$ ở `float64`, $D = 1{,}000$).
* **Thời gian cập nhật mỗi mini-batch (Đính chính `Eq. 14` của paper):** Bước cập nhật $\mathbf{R}_t$ tốn $\Theta(D^2 S + DS^2 + S^3)$ (**hoàn toàn độc lập với số lớp $C$**, đính chính lỗi in thừa biến $C$ trong `Eq. 14` trang 6 bài báo), còn bước cập nhật $\mathbf{W}_t$ tốn $\Theta(DSC_t)$.

---

### 3.7. Tổng quan Kết quả Thực nghiệm Công bố trong Bài báo Gốc (NeurIPS 2024)

Tác giả đánh giá F-OAL trên GPU **NVIDIA RTX 4070 Ti 12 GB** (trung bình 3 lần chạy, $S=10, D=1{,}000, \gamma=1$) qua **6 bộ dữ liệu** theo 3 thước đo $A_{\text{avg}} \uparrow$, $A_{\text{last}} \uparrow$ và $F \downarrow$:

| Tập dữ liệu | Số lớp / Tasks | F-OAL ($A_{\text{avg}}$) | Baseline Mạnh nhất Ngoài F-OAL | Chênh lệch | Thời gian F-OAL vs ER / EASE (`Table 3`) |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **CIFAR-100** | 100 / 10 | `91.1%` | `92.4%` — *DVC (Replay)* | `-1.3 pp` | `261s` vs `652s` (ER) / `383s` (EASE) |
| **CORe50** | 50 / 9 | `96.3%` | `97.1%` — *DVC (Replay)* | `-0.8 pp` | — |
| **FGVC-Aircraft** | 100 / 10 | **`62.2%`**\* | `55.6%` — *SCR (Replay)* | **`+6.6 pp`** | `16s` vs `40s` (ER) / `147s` (EASE) |
| **DTD** | 40 / 10 | **`82.8%`** | `76.0%` — *EASE (Exemplar-free)* | **`+6.8 pp`** | `8s` vs `21s` (ER) / `139s` (EASE) |
| **Tiny-ImageNet** | 200 / 10 | `91.2%` | `92.0%` — *EASE (Exemplar-free)* | `-0.8 pp` | `507s` vs `1,315s` (ER) / `638s` (EASE) |
| **Country211** | 200 / 10 | **`24.4%`** | `17.8%` — *SLCA (Exemplar-free)* | **`+6.6 pp`** | — |

*\*Lưu ý trích dẫn: Đoạn văn Mục 4.4 bài báo ghi nhầm Aircraft là `66.2%`, trong khi `Table 2` và `Table 4` ghi `62.2%` (và `Table 6` ghi `61.1%`).* Ngoài ra, theo `Figure 2` bài báo, Peak VRAM trên CIFAR-100 của F-OAL là `~1.9 GB` (so với ER `~6.3 GB`, iCaRL `~7.5 GB`); khi thay Analytic Classifier bằng FC + Backprop 1-pass (`Section 4.5`), $A_{\text{avg}}$ trên CIFAR-100 sụt từ `91.1%` xuống `32.4%`.

---

## 4. Giai đoạn I — Kết quả Tái lập Thực nghiệm & Giải mã Chênh lệch Đa Tập Dữ Liệu

### 4.1. Chuỗi Chẩn đoán C0 $\to$ C3: Giải mã Khoảng cách $-11.65\text{ pp}$ với Mã nguồn Tác giả
Lượt chạy tái lập độc lập đầu tiên từ mô tả chữ trên CIFAR-100 (`seed=42`, Run [`2cdeiptv`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2cdeiptv)) đạt $\bar{A} = 79.33\%$, thấp hơn $-11.65\text{ pp}$ so với lượt chạy mã gốc tác giả (`90.98%`, Run [`3eca8232`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3eca8232)). Chuỗi thí nghiệm kiểm soát từng biến **`C0–C3`** (chi tiết tại [`docs/original_vs_ours_protocol.md`](docs/original_vs_ours_protocol.md) và [`docs/CIFAR100_PREPROCESSING_AUDIT.md`](docs/CIFAR100_PREPROCESSING_AUDIT.md)) giải mã hoàn toàn khoảng cách này trên cả 3 bộ dữ liệu:

| Bậc Chẩn đoán | Nhân tố Cô lập (Thay đổi đúng 1 biến) | CIFAR-100 $\bar{A}$ | DTD $\bar{A}$ | FGVC-Aircraft $\bar{A}$ | Phát hiện Khoa học Cốt lõi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`C1-P0` (Ban đầu)** | $\mathbf{P} \sim \mathcal{N}(0, 1)$, ViT `augreg_in1k` | `79.33%` | `62.20%` | `31.04%` | **$>81\%$ đầu ra Sigmoid bão hòa cứng** ($\text{Std}(\mathbf{h}\mathbf{P}) \approx 19.3\text{–}20.7$). |
| **`C1-P1` (Chuẩn phương sai)** | Đổi $\mathbf{P} \sim \mathcal{U}(\pm 1/\sqrt{768})$ (`0.00%` bão hòa) | `83.28%` *(+3.95)* | `78.68%` *(+16.48)* | `49.82%` *(+18.78)* | `C1-P2` Gaussian khớp phương sai $\mathcal{N}(0, \frac{1}{3\cdot 768})$ cho kết quả trùng khít (`83.26%`, `78.68%`, `49.95%`). |
| **`C2-B1` (Chuẩn Backbone)** | Đổi sang `augreg2_in21k_ft_in1k` (mặc định `timm` của tác giả) | `91.77%` *(+8.49)* | `85.83%` *(+7.15)* | `64.46%` *(+14.64)* | Tiền huấn luyện ImageNet-21K quyết định mạnh chất lượng biểu diễn đóng băng. |
| **`C3` (Chuẩn Tiền xử lý)** | Nội suy ảnh + Raw `[0,1]` khớp code tác giả (`Max abs diff = 0.0`) | **`90.40%`** *(C3-D)* | **`85.08%`** *(A0 s42)* | **`64.63%`** *(C3-E)* | Khớp hoàn toàn giao thức gốc; phần chênh nhỏ còn lại (`< 0.7 pp`) thuần túy do khác `seed` (`42` vs `0`). |

### 4.2. Kết quả Headline Comparison (Table 2 — CIFAR-100 & DTD, `seed=42`)

| Tập dữ liệu | Phương pháp | Replay Buffer | $\bar{A}$ (Nhóm) | $\bar{A}$ (Paper) | $A_{10}$ (Nhóm) | $F_{\text{past}}$ (Nhóm) | W&B Run | Nhận định Kiểm định |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CIFAR-100** | *Official Author Code (`seed=0`)* | 0 | `90.98%` | `91.1%` | `85.84%` | `5.17%` | [`3eca8232`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3eca8232) | Mốc đối chứng mã gốc `liuyuchen-cz/F-OAL @ 73e4ac1`. |
| **CIFAR-100** | **F-OAL Clean-Room (`C3-D`)** | **0** | **`90.40%`** | **`91.1%`** | **`85.73%`** | **`5.16%`** | [`3v53tmq5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3v53tmq5) | Tái lập đầy đủ lợi thế độ chính xác, chống quên và không cần replay. |
| **CIFAR-100** | Experience Replay (`ER`) | 5,000 | `86.67%` | `90.1%` | `79.79%` | `16.74%` | [`xlcme1c3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/xlcme1c3) | Kém F-OAL `-3.73 pp` $\bar{A}$ và quên gấp `3.2×`. |
| **CIFAR-100** | Official-Protocol `LwF` (`SGD`) | 0 | `46.29%` | `69.3%` | `23.34%` | `0.41%`\* | [`c5pjewk4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/c5pjewk4) | *Catastrophic rigidity*: học kém task mới nên $F_{\text{past}}$ thấp giả tạo. |
| **CIFAR-100** | Adapted `LwF` (`AdamW`) | 0 | `29.63%` | `69.3%` | `11.21%` | `94.99%` | [`ifl3rz2u`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ifl3rz2u) | *Recency collapse*: chỉ nhớ task vừa học, xóa sạch lớp cũ. |
| **DTD** | **F-OAL Clean-Room (`A0`)** | **0** | **`85.08%`** | **`82.8%`** | **`76.06%`** | **`8.61%`** | [`nyukb6j0`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nyukb6j0) | Vượt paper `+2.28 pp` (trung bình 3 seeds **`85.85 ± 0.92%`**). |
| **DTD** | `ER` / `Official LwF` / `Adapted LwF` | 5,000 / 0 | `53.00%` / `15.40%` / `25.00%` | `61.3%` / `40.9%` | `38.94%` / `8.56%` / `8.62%` | `29.74%` / `0.90%` / `90.90%` | [`q6pm84ej`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/q6pm84ej) · [`0068ne1c`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/0068ne1c) · [`uga0pme6`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/uga0pme6) | Trên tập ít mẫu (40 ảnh/lớp), SGD/AdamW 1-pass suy sụp nặng so với RLS. |

### 4.3. Kết quả Table 4 Ablation Đa Seed (3 Seeds `42, 123, 2026` × 4 Cấu hình × 3 Tập Dữ Liệu = 36 Runs)

| Cấu hình Ablation | FF | SP | **CIFAR-100** $\bar{A}$ *(Paper: 91.1)* | **DTD** $\bar{A}$ *(Paper: 82.8)* | **FGVC-Aircraft** $\bar{A}$ *(Paper: 62.2)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A0` — Full F-OAL** | ✓ | ✓ | **`90.59 ± 0.16%`** | **`85.85 ± 0.92%`** | **`64.22 ± 3.70%`** |
| **`A1` — Without Feature Fusion** | ✗ | ✓ | `90.23 ± 0.11%` *(-0.36 pp)* | `82.93 ± 0.95%` *(-2.93 pp)* | `62.98 ± 3.68%` *(-1.24 pp)* |
| **`A2` — Without Smooth Projection** | ✓ | ✗ | `90.58 ± 0.18%` *(-0.01 pp)* | `79.32 ± 1.97%` *(-6.53 pp)* | `60.40 ± 4.16%` *(-3.82 pp)* |
| **`A3` — Without Both (Linear RLS)** | ✗ | ✗ | `90.16 ± 0.21%` *(-0.43 pp)* | `75.24 ± 1.26%` *(-10.61 pp)* | `57.75 ± 3.97%` *(-6.46 pp)* |

> **Quy luật Xuyên Tập Dữ Liệu:** Trên **CIFAR-100** (gần ImageNet-21K), `FF + SP` chỉ tăng `+0.43 pp`; nhưng trên miền kết cấu bề mặt (**DTD**) và phân loại tinh (**FGVC-Aircraft**), tổ hợp này mang lại mức tăng ròng **`+10.61 ± 0.50 pp`** và **`+6.46 ± 0.43 pp`**.

---

## 5. Giai đoạn II — Phân tích Phản biện, Thực nghiệm `E1/E3` & `P0–P10` và Poster A2 (`v5`)

Giai đoạn II kết hợp trọn vẹn hệ thống phản biện toán học ([`docs/CRITICAL_ANALYSIS_REPORT.md`](docs/CRITICAL_ANALYSIS_REPORT.md)), bộ thí nghiệm Lab 2 (`E1`, `E3` — [`docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md`](docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md)) và chuỗi 11 thí nghiệm kiểm chứng đăng ký trước luật bác bỏ **`P0–P10`** ([`poster/README.md`](poster/README.md), [`results/poster/p9_frozen_ceiling/RESULTS.md`](results/poster/p9_frozen_ceiling/RESULTS.md)) để chốt **Poster Khoa học Portrait A2**: bản `v5` tiếng Việt ([`poster/F-OAL_Poster_A2_v5.pptx`](poster/F-OAL_Poster_A2_v5.pptx)) và bản nộp chính thức tiếng Anh ([`poster/F-OAL_Poster_A2_EN.pptx`](poster/F-OAL_Poster_A2_EN.pptx)) cùng [W&B Report Poster A2](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-Gi%E1%BA%A3i-th%C3%ADch-poster-A2-h%E1%BB%8Dc-m%E1%BB%99t-l%C6%B0%E1%BB%A3t-%C3%ADt-qu%C3%AAn-nh%C6%B0ng-d%E1%BB%B1a-tr%C3%AAn-hai-gi%E1%BA%A3-%C4%91%E1%BB%8Bnh-ng%E1%BA%A7m--VmlldzoxODM1OTE5Mg).

**Luận điểm trung tâm của Poster `v5`:** *F-OAL học một lượt không quên và rất gọn nhẹ, nhưng hiệu năng thực tế dựa trên **hai giả định ngầm**: (1) luồng dữ liệu cân bằng giữa các lớp và (2) ảnh mục tiêu nằm gần miền ảnh tiền huấn luyện của ViT đóng băng.*

### 5.1. Ba Điểm Mạnh Được Bảo Chứng Bằng Thực Nghiệm (`S1–S3` trên Poster `v5`)
1. **Điểm mạnh 1 (`S1` — Học từng batch ra đúng nghiệm học một lần):** Kiểm chứng trực tiếp (`P1`) trên cả **3 tập dữ liệu**: ma trận trọng số $\mathbf{W}$ cập nhật từng lô 10 ảnh bằng RLS khớp tuyệt đối với nghiệm Ridge giải một lần trên toàn bộ đặc trưng đã thấy, sai số tương đối chỉ ở mức làm tròn `float64`: **`7.4 × 10⁻¹⁰`** (CIFAR-100), **`9.6 × 10⁻¹²`** (DTD) và **`3.2 × 10⁻¹¹`** (FGVC-Aircraft), **dự đoán kiểm thử trùng khớp `100%`** ([`nsindbbk`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nsindbbk), [`2ws7bvma`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2ws7bvma)).
2. **Điểm mạnh 2 (`S2` — Không lưu dữ liệu cũ mà vẫn ít quên hơn Replay):** Thí nghiệm **`P10`** (đăng ký trước luật bác bỏ tại [`results/poster/p10_replay_forgetting/PLAN.md`](results/poster/p10_replay_forgetting/PLAN.md)) đặt F-OAL, **ER** và **DER++** trên cùng một luồng đặc trưng, thứ tự lớp và 3 seeds (`42, 123, 2026`): trên CIFAR-100, F-OAL chỉ quên **`5.7%`**, thấp hơn hẳn **ER (`16.9%`)** và **DER++ (`20.6%`)** ở cả 3 seeds dù hai phương pháp Replay lưu tới `5,000` đặc trưng cũ ([`rkp8i5x3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/rkp8i5x3)). *(Trên DTD 40 ảnh/lớp, F-OAL quên `8.2%` vs ER `52.4%` và DER++ `67.1%` [`1zjq4hlj`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/1zjq4hlj)).*
3. **Điểm mạnh 3 (`S3` — Bộ nhớ hằng số, không lan truyền ngược, đánh giá tốc độ trung thực):** F-OAL chỉ giữ $\mathbf{R} \in \mathbb{R}^{1000\times 1000}$ (`7.6 MB` `float64`) và $\mathbf{W}$, nhỏ hơn bộ đệm `5,000 × 768` (`14.6 MB` `float32`) của ER/DER++ và không tăng theo số ảnh; đồng thời đạt $A_{\text{last}}$ cao hơn NCM `+8.6 pp` và SLDA `+0.8 pp` ([`s3cbnbat`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/s3cbnbat)). Báo cáo cũng nêu trung thực: **trên đặc trưng đã trích sẵn**, cập nhật ma trận của F-OAL (`34s`) không nhanh hơn bộ phân loại tuyến tính ER (`5s`) trên cùng CPU — lợi thế tốc độ thực sự của F-OAL đến từ việc **loại bỏ hoàn toàn bước lan truyền ngược qua ViT**.

### 5.2. Trục Chính I trên Poster `v5` — Điểm yếu 1: Dữ liệu Lệch lớp (`Long-Tail OCIL`, `E1` + `P4`)
* **Giả định ngầm & Cơ sở toán học:** Phương trình chuẩn luôn đúng của Ridge với nhãn one-hot $\{0, 1\}$ là $(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \gamma\mathbf{I})\hat{\mathbf{w}}_c = N_c \hat{\boldsymbol{\mu}}_c$. Trong mô hình đơn giản hóa (tâm lớp trực giao, nhiễu đều), độ lớn cột trọng số $\|\hat{\mathbf{w}}_c\|_2 \approx \frac{N_c \alpha}{N_c \alpha^2 + V\sigma^2 + \gamma}$ giảm mạnh theo cỡ mẫu $N_c$. Figure 3 của bài báo gốc có các cột $\mathbf{W}$ đều nhau chỉ vì được vẽ trên tập **DTD cân bằng tuyệt đối** (mọi lớp đều 40 ảnh).
* **Kiểm chứng thực nghiệm (`E1` 54 runs + `P4` kiểm chéo, 3 seeds):** Trên CIFAR-100 mất cân bằng mũ (phân bổ ngẫu nhiên đều 10 tasks để loại trừ nhiễu thứ tự), ở $\rho = N_{\max}/N_{\min} = 100$, tương quan $r(\|\hat{\mathbf{w}}_c\|_2, N_c) = \mathbf{+0.89}$, kéo $A_{\text{last}}$ của **1/3 lớp ít ảnh nhất rơi `60.8 pp`** (`87.5%` $\to$ **`26.6%`**, [`g34o8awx`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/g34o8awx)), tổng $\bar{A}$ tụt còn `72.8%`.
* **Hướng phát triển 1 (1 lượt, 0 lưu mẫu — [`BalancedOnlineRidgeRLS`](src/foal/critical_analysis.py)):**
  1. *Lúc học:* nhân trọng số ngược tần suất nhân quả $(N_{\text{ref}}/\hat{N}_c)^{0.65}$ vào đặc trưng và nhãn ngay trong bước cập nhật Woodbury.
  2. *Lúc suy luận:* chia điểm lớp $c$ cho $\|\hat{\mathbf{w}}_c\|_2^{0.55}$ để lớp đông ảnh không lấn át.
  * **Hiệu quả:** Khôi phục nhóm lớp hiếm trên CIFAR-100 từ `26.6%` $\to$ **`69.3%` (`+42.7 pp`)** và $\bar{A}$ lên `86.1%` ([`fqahbyt4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/fqahbyt4)); chỉ riêng bước chia cột (0 chi phí train) đạt `55.1%` ([`kafjjzio`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kafjjzio)). Kiểm chéo `P4` bằng trọng số lớp kiểu AIR trên CIFAR-100 đạt `86.9%` (`76.2%` lớp hiếm, [`fim2gobp`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/fim2gobp)), đồng thời nêu trung thực giới hạn: số mũ đặt tay chưa tối ưu và trên Aircraft ở $\rho = 100$ (33/100 lớp chỉ còn 1 ảnh) AIR chỉ nâng `26.1%` $\to$ `34.6%` ([`gsskpowl`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/gsskpowl)).

### 5.3. Trục Chính II trên Poster `v5` — Điểm yếu 2: Backbone Đóng băng (*Frozen ViT Ceiling*, `P9` + `P2/P3`)
* **Giả định ngầm & Cơ sở lý thuyết:** Từ Điểm mạnh 1, tầng phân loại $\hat{\mathbf{W}}$ của F-OAL đã đạt nghiệm Ridge tối ưu toàn cục trên đặc trưng đóng băng $\sigma(f_\theta(\mathbf{X})\mathbf{P})$. Do $\theta$ không bao giờ được cập nhật, mọi giới hạn biểu diễn của $f_\theta$ trở thành **trần cứng**: ảnh càng rời xa miền tiền huấn luyện ImageNet, đặc trưng đóng băng càng khó tách lớp và bộ giải RLS không thể tự bù đắp.
* **Kiểm chứng đăng ký trước (`P9` — [`results/poster/p9_frozen_ceiling/RESULTS.md`](results/poster/p9_frozen_ceiling/RESULTS.md), 3 seeds):** Đối sánh trực tiếp khoảng cách giữa F-OAL đóng băng (nhánh A) và trần *joint full fine-tune* toàn bộ ViT (nhánh C) trên tập **gần miền pretrain (CIFAR-100)** và tập **xa miền pretrain (ImageNet-R, 200 lớp tranh vẽ/phác thảo/hoạt hình, `axiong/imagenet-r`)**:

| Nhánh Thực nghiệm (`P9`, 3 seeds `42/123/2026`) | CIFAR-100 *(gần pretrain)* $A_{\text{last}}$ / $\bar{A}$ | ImageNet-R *(xa pretrain)* $A_{\text{last}}$ / $\bar{A}$ | W&B Summary Runs |
| :--- | :---: | :---: | :---: |
| **A. F-OAL (ViT đóng băng — Paper)** | `85.71%` / `90.59%` | `70.06%` / `76.83%` | [`7vxtw5kg`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/7vxtw5kg) · [`mgdaw99i`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/mgdaw99i) |
| **B. Hướng 2: Fine-tune ViT trên Task 1 rồi đóng băng** | **`86.69%`** *(+0.98 pp)* / `91.54%` | **`74.44%`** *(**+4.38 pp**)* / `81.53%` | [`7vxtw5kg`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/7vxtw5kg) · [`mgdaw99i`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/mgdaw99i) |
| **C. Trần Offline Full Fine-Tune toàn tập** | `93.00%` | `85.81%` | [`jhfo9q9b`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/jhfo9q9b) · [`jbtg86y2`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/jbtg86y2) |
| **Khoảng cách tới Trần (`C - A`)** | **`7.29 pp`** | **`15.75 pp`** *(gấp >2×!)* | Luật bác bỏ đạt: `15.75 - 7.29 = 8.46 >= 5 pp` |

* **Đối chứng tách biệt Head vs. Backbone trên FGVC-Aircraft (`P2` & `P3`):** Trên cùng đặc trưng ViT của paper, đổi toàn bộ bộ phân loại (`F-OAL 54.5%` $\to$ `RanPAC 56.4%` $\to$ `SLDA 58.5%`) chỉ tăng tối đa **`+4.0 pp`** $A_{\text{last}}$ ([`wb2rsfl3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/wb2rsfl3)); ngược lại, giữ nguyên F-OAL nhưng đổi backbone từ `augreg2` (`54.5%`) sang **`DINOv2` (`70.4%`)** tăng tới **`+15.9 pp`** $A_{\text{last}}$ (`+15.6 pp` $\bar{A}$: `64.2% -> 79.8%`), còn hạ về `ViT-IN1k` tụt xuống `41.0%` ([`tywxbku2`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/tywxbku2)).
* **Hướng phát triển 2 (First-Task Adaptation — tương tự APER / RanPAC Phase 1):** Fine-tune ViT trên riêng tập huấn luyện của Task 1 (5 epochs), sau đó đóng băng hoàn toàn để F-OAL chạy RLS cho cả luồng. Cách này kéo $A_{\text{last}}$ trên ImageNet-R tăng **`+4.38 pp`** (`70.06% -> 74.44%`, vượt ngưỡng kiểm định `>= 2 pp`) và lưu ý trung thực rằng bước thích nghi Task 1 phá vỡ ràng buộc 1-pass tại riêng Task 1.

### 5.4. Bảy Giới hạn & Phát hiện Đã Kiểm định Bổ sung (Bảng 1 Poster `v5` & Ghi nhận Đầy đủ theo Lab Book)
Theo quy định của Lab Book (*ghi nhận chi tiết các điểm yếu đã kiểm chứng ngoài 2 trục chính của Poster tại `README.md`*), toàn bộ **7 phát hiện bổ sung** (6 dòng trong Bảng 1 của Poster `v5` + phân tích chỉ số độ quên) được tổng hợp kèm bằng chứng trực tiếp:

1. **Chọn $\gamma, D$ bằng tập test (`P6`):** Paper không tách tập validation. Khi đo độ lạc quan (*chọn trên test − chọn trên validation online*), kết quả lệch **`4.45 pp`** trên Aircraft và **`2.36 pp`** trên DTD (vượt 1 độ lệch chuẩn giữa các seed); chọn $\gamma$ không nhìn tập test bằng **GCV** vẫn trả về $\gamma \approx 1$ cho điểm ngang mặc định ([`j2oi0qze`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/j2oi0qze), [`kvkijtum`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kvkijtum), [`tlg338cb`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/tlg338cb)).
2. **$D$ lớn tốn bộ nhớ và thời gian bậc hai $\Theta(D^2)$, lợi ích nhỏ (`E3A`):** Khi tăng $D$ từ `1,000 -> 6,000`, bộ nhớ ma trận $\mathbf{R}$ phình gấp `36×` (`7.6 -> 274.7 MB`), thời gian RLS tăng theo lũy thừa đo được **$\alpha = 2.11$** (`35.6×` chậm hơn), trong khi $\bar{A}$ chỉ nhích thêm `0.77 pp` ([`nbr04hu5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nbr04hu5)). Đồng thời đính chính lỗi in thừa biến $C$ ở `Eq. (14)` trang 6 bài báo.
3. **Suy biến Double-Descent khi $D \approx V$ và $\gamma$ quá nhỏ (`E3B`):** Ở chế độ ít mẫu $V = 1{,}600$ với $\gamma = 10^{-3}$, đúng tại ngưỡng nội suy $D = 2{,}000 \approx V$, chuẩn $\|\hat{\mathbf{W}}\|_F$ nổ gấp `16×` (`155.0`), kéo $A_{10}$ tụt `81.5% -> 72.6%` rồi hồi lên `78.5%` ở $D = 4{,}000$ ([`kyj36qk9`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kyj36qk9)). Công thức không tham số `FD2` ($\gamma_{\text{auto}}$) chặn hoàn toàn hiện tượng này (`88.2%` ở $D=4{,}000$); ở $\gamma = 1$ mặc định của paper thì không xảy ra sập.
4. **Bài báo thiếu quy luật phương sai của ma trận chiếu $\mathbf{P}$ (`C1` — Lỗi mô tả):** Code gốc dùng Kaiming uniform $\mathcal{U}(\pm 1/\sqrt{768})$ (`0%` bão hòa), còn bài báo chỉ viết *"normal distribution"* (tr. 4); cài theo $\mathcal{N}(0, 1)$ khiến `>81%` đầu ra Sigmoid bão hòa cứng, mất `3.95 / 16.48 / 18.78 pp` trên CIFAR-100 / DTD / Aircraft ([`qw78us1k`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/qw78us1k), [`u7apoirr`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/u7apoirr), [`do82b0k3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/do82b0k3)).
5. **Nhãn cũ bị đổi giữa luồng (`P8` & đối chứng `P5` — ngoài phạm vi OCIL chuẩn):** Khi ảnh bị nhiễu đổi miền nhưng nhãn giữ nguyên (`P5`, DTD), dữ liệu cũ vẫn có ích nên F-OAL giữ `68.8%` cao hơn RLS có hệ số quên $\lambda = 0.99$ (`65.4%`, mất `3.3 pp` [`zk1h1abj`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/zk1h1abj)). Nhưng khi 20/40 lớp DTD bị **đổi nhãn giữa luồng** (`P8`), F-OAL kẹt ở nhãn cũ (`56.3%`, NCM `48.1%`, SLDA `53.1%`), trong khi giảm trọng số batch cũ bằng $\lambda = 0.99$ nâng lên **`70.0%` (`+13.7 pp`)** ([`huy3g0s0`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/huy3g0s0)).
6. **Ổn định số học `float32` vs `float64` (`P7`):** Ở cấu hình paper ($\gamma = 1, D = 1{,}000$), `float32` không sai lệch (`0.00 pp`). Tuy nhiên khi hạ $\gamma \le 0.01$, bất đối xứng tích lũy làm `float32` sụp còn **`8.1%`** (CIFAR-100) và **`9.4%`** (Aircraft) tại $\gamma = 0.001$ so với `90.5%` và `55.5%` ở `float64`; đối xứng hóa $\mathbf{R} \leftarrow \frac{1}{2}(\mathbf{R} + \mathbf{R}^\top)$ sau mỗi bước đủ cứu ổn định tại $\gamma = 0.01$ ([`gmd10cim`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/gmd10cim), [`quyy8ena`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/quyy8ena)).
7. **Thiên lệch che lấp độ quên $F_{\text{past}}$ & Sai sót nội tại PDF:** Chứng minh định lý $\Delta F_{\text{past}} = \Delta\overline{\text{Peak}} - \Delta\overline{\text{Final}}$ ([`docs/Limitations_2.md`](docs/Limitations_2.md)) giải thích hiện tượng học kém tạo độ quên thấp giả tạo; đồng thời ghi nhận lỗi hợp hàm ngược `Eq. (1)` $B_1(B_2(x))$ và mâu thuẫn số Aircraft giữa Mục 4.4 / Table 2 / Table 6 ([`docs/CRITICAL_ANALYSIS_REPORT.md`](docs/CRITICAL_ANALYSIS_REPORT.md)).

### 5.5. Poster Khoa học Khổ Dọc `Portrait A2` — Bản nộp Chính thức **tiếng Anh** (`420.0 × 594.0 mm`, 1 Slide `.pptx`)

* **File PowerPoint `.pptx` nộp chính thức (1 slide `Portrait A2`, tiếng Anh):** **[`poster/F-OAL_Poster_A2_EN.pptx`](poster/F-OAL_Poster_A2_EN.pptx)** (PDF in: [`poster/F-OAL_Poster_A2_EN.pdf`](poster/F-OAL_Poster_A2_EN.pdf))
* **Khác `v5` ở đâu, và ánh xạ mọi con số trên poster $\to$ W&B Run & Luật bác bỏ:** **[`poster/README.md`](poster/README.md)**
* **Kịch bản thuyết trình 3.5 phút & 15 câu hỏi vấn đáp (viết cho `v5`, cùng nội dung):** **[`docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md`](docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md)**
* *(Bản `v5` tiếng Việt [`poster/F-OAL_Poster_A2_v5.pptx`](poster/F-OAL_Poster_A2_v5.pptx) giữ lại cùng bộ asset `theme_classic` để tái dựng bằng `build_poster_a2_v2.py`; các bản nháp `v1`–`v4` được lưu trong lịch sử Git).*

![Xem trước Poster Khoa học Portrait A2 — Bản nộp chính thức tiếng Anh](poster/F-OAL_Poster_A2_EN_preview.png)

---

## 6. Hệ thống Đăng ký Thực nghiệm W&B & Kiểm toán Nguồn gốc (Provenance)

### 6.1. CIFAR-100 — Headline Comparison, Official Reference & Provenance Artifacts (`v0`)

| Thực nghiệm | Script / Notebook | W&B Run (`state=finished`) | Phân loại Nguồn gốc & Minh chứng |
| :--- | :--- | :---: | :--- |
| **F-OAL Official Reference (`seed=0`)** | [`notebooks/foal_official_cifar100_reproduction.ipynb`](notebooks/foal_official_cifar100_reproduction.ipynb) | [Run `3eca8232`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3eca8232) | Chạy mã gốc `liuyuchen-cz/F-OAL @ 73e4ac1` ($\bar{A}=90.98\%$, $A_{10}=85.84\%$). |
| **F-OAL Initial Rebuild (`seed=42`)** | [`scripts/train.py`](scripts/train.py) / [`notebooks/foal_cifar100_full_reproduction.ipynb`](notebooks/foal_cifar100_full_reproduction.ipynb) | [Run `2cdeiptv`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2cdeiptv) | Bản tái lập đầu tiên ($\bar{A}=79.33\%$), khởi phát chuỗi chẩn đoán `C0–C3`. |
| **F-OAL Aligned `C3-D` (`seed=42`)** | [`scripts/train.py`](scripts/train.py) (`configs/c3_d_bilinear_raw.yaml`) | [Run `3v53tmq5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3v53tmq5) | `ONLINE_TRAINING` · Artifact `c3_d_bilinear_raw_results:v0` (`SHA256: 903456d6...`). |
| **Experience Replay (`B=5000`, `s42`)** | [`scripts/train_baseline.py`](scripts/train_baseline.py) (`configs/headline/er_cifar100.yaml`) | [Run `xlcme1c3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/xlcme1c3) | `POST_HOC_IMPORT` · Artifact `headline_er_provenance_bundle:v0` (`SHA256: 190a5870...`). |
| **Official-Protocol `LwF` (`s42`)** | [`scripts/train_baseline.py`](scripts/train_baseline.py) (`configs/headline/lwf_cifar100_official_protocol.yaml`) | [Run `c5pjewk4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/c5pjewk4) | `POST_HOC_IMPORT` · Artifact `headline_official_lwf_provenance_bundle:v0` (`SHA256: d47e5755...`). |
| **Adapted `LwF` (`AdamW`, `s42`)** | [`scripts/train_baseline.py`](scripts/train_baseline.py) (`configs/headline/lwf_cifar100.yaml`) | [Run `ifl3rz2u`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ifl3rz2u) | `POST_HOC_IMPORT` · Artifact `headline_adapted_lwf_provenance_bundle:v0` (`SHA256: 9b612893...`). |
| **10-Task Progression Curve** | [`scripts/create_wandb_accuracy_progression_run.py`](scripts/create_wandb_accuracy_progression_run.py) | [Run `nceap43w`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nceap43w) | `ANALYSIS_ONLY` (`job_type="analysis"`) — tổng hợp đường cong 10 tasks của 4 phương pháp. |

### 6.2. CIFAR-100 — Multi-Seed Table 4 Ablation (12 Runs) & Chẩn đoán C1–C3

| Nhóm Thực nghiệm | Script / Notebook | Danh sách W&B Runs Chính thức (`state=finished`) | Kết quả Chính |
| :--- | :--- | :--- | :--- |
| **Table 4 `seed=42` (`A0–A3`)** | [`scripts/ablation.py`](scripts/ablation.py) | A0 [`3v53tmq5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3v53tmq5) · A1 [`shl4p10l`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/shl4p10l) · A2 [`rkedlkkk`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/rkedlkkk) · A3 [`k01pp8st`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/k01pp8st) | `90.40%` / `90.10%` / `90.38%` / `89.92%`. |
| **Table 4 `seed=123` (`A0–A3`)** | [`scripts/run_cifar100_multiseed_ablation.py`](scripts/run_cifar100_multiseed_ablation.py) | A0 [`g32wwf9a`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/g32wwf9a) · A1 [`4lqkxf9f`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/4lqkxf9f) · A2 [`q3d9rei2`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/q3d9rei2) · A3 [`cvo857q3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/cvo857q3) | `90.68%` / `90.29%` / `90.63%` / `90.27%`. |
| **Table 4 `seed=2026` (`A0–A3`)** | [`scripts/run_cifar100_multiseed_ablation.py`](scripts/run_cifar100_multiseed_ablation.py) | A0 [`9uinxzzr`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/9uinxzzr) · A1 [`0wotm3e8`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/0wotm3e8) · A2 [`6oxn4ioz`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/6oxn4ioz) · A3 [`w0e0h1od`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/w0e0h1od) | `90.69%` / `90.29%` / `90.72%` / `90.29%`. |
| **`C1` Projection (`P0, P1, P2`)** | [`scripts/run_c1_diagnostics.py`](scripts/run_c1_diagnostics.py) | P0 [`qw78us1k`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/qw78us1k) · P1 [`6whrot4z`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/6whrot4z) · P2 [`hsgsvb6p`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/hsgsvb6p) | Khử `81.03%` bão hòa Sigmoid (`+3.95 pp`). |
| **`C2` Backbone (`B0` vs `B1`)** | [`scripts/run_c2_diagnostics.py`](scripts/run_c2_diagnostics.py) | B0 [`3oiftwg6`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3oiftwg6) · B1 [`ne1p16b5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ne1p16b5) | `augreg_in1k` $\to$ `augreg2_in21k_ft_in1k` (`+8.49 pp`). |
| **`C3` Preprocessing (`B, C, D`)** | [`scripts/run_c3_diagnostics.py`](scripts/run_c3_diagnostics.py) | C3-B [`ts2wh4e3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ts2wh4e3) · C3-C [`4m4uir7h`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/4m4uir7h) · C3-D [`3v53tmq5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/3v53tmq5) | `C3-D` khớp bitwise với tensor đầu vào code gốc. |

### 6.3. Mở rộng Đa Tập Dữ Liệu — DTD & FGVC-Aircraft (42 Runs Chính thức)

| Tập dữ liệu & Hạng mục | Script / Notebook | Danh sách W&B Runs Chính thức (`state=finished`) | Tóm tắt Định lượng |
| :--- | :--- | :--- | :--- |
| **DTD Official (`seed=0`)** | [`notebooks/foal_official_dtd_reproduction.ipynb`](notebooks/foal_official_dtd_reproduction.ipynb) | [Run `c9yyo08r`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/c9yyo08r) | $\bar{A} = 85.04\%$, $A_{10} = 75.94\%$ (40 lớp, 10 tasks). |
| **DTD Table 4 (`3 seeds × A0–A3`)** | [`notebooks/foal_dtd_ablation_colab.ipynb`](notebooks/foal_dtd_ablation_colab.ipynb) | A0: [`nyukb6j0`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nyukb6j0), [`munb2s1x`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/munb2s1x), [`hdrhmlo7`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/hdrhmlo7)<br>A1: [`l0avdaso`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/l0avdaso), [`giu86cr7`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/giu86cr7), [`ff4y0s7i`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ff4y0s7i)<br>A2: [`xwtx7ibk`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/xwtx7ibk), [`b4zu17cf`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/b4zu17cf), [`rr92acgq`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/rr92acgq)<br>A3: [`wmhz0kcs`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/wmhz0kcs), [`ad85oywu`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ad85oywu), [`i1bm2km4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/i1bm2km4) | A0 `85.85 ± 0.92%`; tổng lợi ích `FF + SP` đạt **`+10.61 ± 0.50 pp`**. |
| **DTD `C1–C3` & Baselines** | [`scripts/run_c1_dtd_diagnostics.py`](scripts/run_c1_dtd_diagnostics.py) · [`notebooks/foal_dtd_headline_final.ipynb`](notebooks/foal_dtd_headline_final.ipynb) | C1: [`u7apoirr`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/u7apoirr), [`qel56wwv`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/qel56wwv), [`ccn9l0sh`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ccn9l0sh) · C2: [`4i3yehho`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/4i3yehho), [`drgbs8xm`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/drgbs8xm) · C3: [`mwxf525w`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/mwxf525w), [`smz0h0zu`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/smz0h0zu), [`7gvtu924`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/7gvtu924) · Baselines: [`q6pm84ej`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/q6pm84ej), [`0068ne1c`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/0068ne1c), [`uga0pme6`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/uga0pme6) | C1 `+16.48 pp`, C2 `+7.15 pp`, C3 chênh `0.05 pp`; F-OAL vượt ER `+32.08 pp`. |
| **Aircraft Official (`seed=0`)** | [`docs/aircraft_provenance/`](docs/aircraft_provenance/) | [Run `9ko84fxj`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/9ko84fxj) | $\bar{A} = 61.91\%$, $A_{10} = 53.67\%$ (sát paper `62.2% / 54.0%`). |
| **Aircraft Table 4 (`3 seeds × A0–A3`)** | [`scripts/run_aircraft_ablation.py`](scripts/run_aircraft_ablation.py) | A0: [`2qksp3kv`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2qksp3kv), [`m1kze328`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/m1kze328), [`2qqecl0m`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2qqecl0m)<br>A1: [`4fsupq4x`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/4fsupq4x), [`0n4xc8ap`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/0n4xc8ap), [`no2junlu`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/no2junlu)<br>A2: [`yezjox78`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/yezjox78), [`37254a6g`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/37254a6g), [`tp4fd91q`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/tp4fd91q)<br>A3: [`gclk75xs`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/gclk75xs), [`ergopmva`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/ergopmva), [`n8s1hjzc`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/n8s1hjzc) | A0 `64.22 ± 3.70%`; tổng lợi ích `FF + SP` đạt **`+6.46 ± 0.43 pp`**. |
| **Aircraft `C1–C3` (`seed=42`)** | [`scripts/run_c1_aircraft_diagnostics.py`](scripts/run_c1_aircraft_diagnostics.py) | C1: [`do82b0k3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/do82b0k3), [`bemgqzjf`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/bemgqzjf), [`72oidkep`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/72oidkep) · C2: [`rkgjxdvs`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/rkgjxdvs) · C3: [`k0m9djvw`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/k0m9djvw), [`z64dog21`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/z64dog21), [`mb7h3mz9`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/mb7h3mz9) | C1 `+18.78 pp`, C2 `+14.64 pp`, 5 biến thể C3 chỉ lệch `0.51 pp`. |

### 6.4. Lab 2 — Long-Tail (`E1`) & Scaling/Double-Descent (`E3`) (`tag: lab2-empirical-demo`)

| Thực nghiệm Lab 2 | Script / Module | W&B Run (`state=finished`) | Phát hiện Định lượng & Ý nghĩa |
| :--- | :--- | :---: | :--- |
| **E1 — Vanilla F-OAL Long-Tail (`3 seeds`)** | [`scripts/run_lab2_longtail.py`](scripts/run_lab2_longtail.py) | [Run `g34o8awx`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/g34o8awx) | Tương quan $r(\|\hat{\mathbf{w}}_c\|_2, N_c) = +0.89$; nhóm lớp hiếm sụp đổ **$-60.84\text{ pp}$** ở $\rho = 100$. |
| **E1 — Norm Calibration `FD1b` (`3 seeds`)** | [`src/foal/critical_analysis.py`](src/foal/critical_analysis.py) | [Run `kafjjzio`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kafjjzio) | Chuẩn hóa cột lúc suy luận (**0 chi phí train**) khôi phục **`+28.50 pp`** Tail Recall (`55.14%`). |
| **E1 — Balanced Woodbury `FD1a+b` (`3 seeds`)** | [`src/foal/critical_analysis.py`](src/foal/critical_analysis.py) | [Run `fqahbyt4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/fqahbyt4) | Khôi phục **`+42.67 pp`** Tail Recall (`69.31%`) và **`+13.32 pp`** $\bar{A}$ (`86.11%`) với **0 mẫu lưu trữ**. |
| **E3A — Quadratic $\Theta(D^2)$ Scaling (`3 seeds`)** | [`scripts/run_lab2_scaling_sensitivity.py`](scripts/run_lab2_scaling_sensitivity.py) | [Run `nbr04hu5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nbr04hu5) | Đính chính lỗi `Eq. (14)`: mũ thời gian RLS $\alpha = 2.11$ (`D=6000` chậm `35.6×`, ma trận $\mathbf{R}$ tăng `36.0×`). |
| **E3B — Sample-Rich Grid ($V=50{,}000$)** | [`scripts/run_lab2_scaling_sensitivity.py`](scripts/run_lab2_scaling_sensitivity.py) | [Run `1bns4np4`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/1bns4np4) | Đối chứng dư xác định ($V \gg D$): phổ trị riêng cách xa $0$, bền vững theo $\gamma$. |
| **E3B — Double-Descent & `FD2` ($V=1{,}600$)** | [`scripts/run_lab2_scaling_sensitivity.py`](scripts/run_lab2_scaling_sensitivity.py) | [Run `kyj36qk9`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kyj36qk9) | Bắt trọn đỉnh nổ chuẩn $\|\hat{\mathbf{W}}\|_F = 155.0$ tại $D = 2{,}000 \approx V$; `FD2` đạt `88.19%`. |

### 6.5. Poster `v5` — Chuỗi 11 Thí nghiệm Kiểm chứng `P0–P10` (`tag: poster, summary` — 22 Summary Runs)

| Mã | Câu hỏi Kiểm định | Script | W&B Summary Runs (`state=finished`) | Kết quả Định lượng Chính trên Poster `v5` |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | Feature cache có khớp A0 đã báo cáo? | [`scripts/poster/p0_feature_cache_check.py`](scripts/poster/p0_feature_cache_check.py) | [`08stysqe`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/08stysqe) | Khớp `9/9` runs trên 3 tập dữ liệu, sai số `<= 0.01 pp`. |
| **P1** | RLS từng batch có khớp Ridge giải 1 lần? | [`scripts/poster/p1_rls_equals_ridge.py`](scripts/poster/p1_rls_equals_ridge.py) | CIFAR/Aircraft [`nsindbbk`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/nsindbbk) · DTD [`2ws7bvma`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/2ws7bvma) | Lệch $7.4\cdot 10^{-10}$ / $9.6\cdot 10^{-12}$ / $3.2\cdot 10^{-11}$; dự đoán trùng **100%** (`S1`). |
| **P2** | Cùng đặc trưng, đổi Head (`NCM/SLDA/RanPAC`) | [`scripts/poster/p2_head_swap.py`](scripts/poster/p2_head_swap.py) | CIFAR [`s3cbnbat`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/s3cbnbat) · DTD [`dj2lthl5`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/dj2lthl5) · Aircraft [`wb2rsfl3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/wb2rsfl3) | Aircraft: đổi head chỉ tăng tối đa `+4 pp` $A_{\text{last}}$ (`54.5 -> 58.5`). |
| **P3** | Giữ F-OAL, đổi Backbone (`in1k` vs `DINOv2`) | [`scripts/poster/p2_head_swap.py`](scripts/poster/p2_head_swap.py) | CIFAR [`vx7n5xoz`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/vx7n5xoz) · DTD [`0vams0sa`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/0vams0sa) · Aircraft [`tywxbku2`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/tywxbku2) | Aircraft: đổi sang `DINOv2` tăng **`+15.9 pp`** $A_{\text{last}}$ (`54.5 -> 70.4`). |
| **P4** | Kiểm chéo Long-Tail & AIR trên CIFAR / Aircraft | [`scripts/poster/p4_class_imbalance.py`](scripts/poster/p4_class_imbalance.py) | CIFAR [`fim2gobp`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/fim2gobp) · Aircraft [`gsskpowl`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/gsskpowl) | CIFAR AIR `72.4 -> 86.9`; Aircraft AIR chỉ lên `26.1 -> 34.6` (giới hạn Hướng 1). |
| **P5** | Ảnh đổi miền, nhãn giữ nguyên (`DTD`) | [`scripts/poster/p5_domain_drift.py`](scripts/poster/p5_domain_drift.py) | DTD [`zk1h1abj`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/zk1h1abj) | F-OAL (`68.8%`) vẫn vượt $\lambda = 0.99$ (`65.4%`) khi nhãn không đổi. |
| **P6** | Chọn $\gamma, D$ trên test vs validation & GCV | [`scripts/poster/p6_gamma_dim_selection.py`](scripts/poster/p6_gamma_dim_selection.py) | CIFAR [`tlg338cb`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/tlg338cb) · DTD [`kvkijtum`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/kvkijtum) · Aircraft [`j2oi0qze`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/j2oi0qze) | Lạc quan chọn trên test: `4.5 pp` (Aircraft), `2.4 pp` (DTD); GCV $\to \gamma \approx 1$. |
| **P7** | RLS ở `float32` vs `float64` & đối xứng hóa $\mathbf{R}$ | [`scripts/poster/p7_float32_precision.py`](scripts/poster/p7_float32_precision.py) | CIFAR [`gmd10cim`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/gmd10cim) · Aircraft [`quyy8ena`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/quyy8ena) | Ổn ở $\gamma=1$; vỡ ở $\gamma=0.001$ (`8.1%` CIFAR / `9.4%` Aircraft). |
| **P8** | Nhãn cũ bị đổi giữa luồng (`DTD`) | [`scripts/poster/p8_label_swap.py`](scripts/poster/p8_label_swap.py) | DTD [`huy3g0s0`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/huy3g0s0) | F-OAL kẹt nhãn cũ (`56.3%`) vs hệ số quên $\lambda = 0.99$ (`70.0%`). |
| **P9** | **Trần Backbone Đóng băng (CIFAR vs ImageNet-R)** | [`scripts/poster/p9_frozen_ceiling.py`](scripts/poster/p9_frozen_ceiling.py) | CIFAR [`7vxtw5kg`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/7vxtw5kg) · ImageNet-R [`mgdaw99i`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/mgdaw99i) | Cách trần `7.3` vs **`15.8 pp`**; Hướng 2 fine-tune Task 1 tăng **`+4.4 pp`** (`Điểm yếu 2`). |
| **P10** | **So độ quên ER & DER++ cùng harness (`3 seeds`)** | [`scripts/poster/p10_replay_forgetting.py`](scripts/poster/p10_replay_forgetting.py) | CIFAR [`rkp8i5x3`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/rkp8i5x3) · DTD [`1zjq4hlj`](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/runs/1zjq4hlj) | CIFAR: quên F-OAL **`5.7%`** vs ER **`16.9%`** vs DER++ **`20.6%`** (`S2`, `S3`). |

*(Ngoài 22 summary runs trên, 32 runs từng seed/nhánh chi tiết của `P9` và `P10` cũng đã đồng bộ đầy đủ với nhãn `poster` trên cùng W&B project).*

### 6.6. Minh bạch Kiểm toán & Giới hạn Khả năng Tái lập Chính xác
* **Các lượt chạy Pilot / Lịch sử ngoài thống kê chính:** Các pilot giới hạn mẫu (`172e2y2y`, `b4bao7ql`, `euwibfmj`, `zzzeg0k6`, `ixsoajxj`, `no13lg4t`), lượt DTD không giới hạn 40 mẫu/lớp (`u449ge40`, $\bar{A}=87.20\%$), bản đồng bộ trùng (`rce44mi0`), và 2 lượt lỗi lịch sử đã thay thế (`97nxs96l` failed $\to$ `xlcme1c3`; `jh6dbi0h` crashed $\to$ `u449ge40`) được giữ nguyên trên project để minh bạch lịch sử nhưng không gộp vào bảng chính.
* **Giới hạn Provenance của 4 source runs Lab 1 CIFAR-100 (`seed=42`):** Chi tiết kiểm toán tại [`docs/WANDB_PROVENANCE_AUDIT.md`](docs/WANDB_PROVENANCE_AUDIT.md) và [`docs/WANDB_PROVENANCE_REMEDIATION_REPORT.md`](docs/WANDB_PROVENANCE_REMEDIATION_REPORT.md): cả 4 runs gốc có `source_worktree_dirty=True` lúc chạy Colab; 3 baselines (`xlcme1c3`, `c5pjewk4`, `ifl3rz2u`) thuộc loại `POST_HOC_IMPORT` đã xác minh SHA256. Mọi thao tác gắn Artifact hay đồng bộ khóa hiển thị đều có snapshot backup kèm `.sha256`.

---

## 7. Bản đồ Toàn bộ Tài liệu Chuyên sâu (`docs/*.md`, `poster/`) & Tài liệu Tham khảo

### 7.1. Chỉ mục Báo cáo Khoa học

| Nhóm Chủ đề | Tài liệu Chuyên sâu | Nội dung Cốt lõi |
| :--- | :--- | :--- |
| **Quản trị & Tuân thủ Đề bài** | [`docs/TEACHER_COMPLIANCE_CHECKLIST.md`](docs/TEACHER_COMPLIANCE_CHECKLIST.md)<br>[`docs/hcmus_core_scope_matrix.md`](docs/hcmus_core_scope_matrix.md)<br>[`docs/repository_structure.md`](docs/repository_structure.md) | Checklist 13 tiêu chí chấm điểm HCMUS, ma trận phạm vi bắt buộc/mở rộng và cấu trúc toàn bộ kho mã nguồn. |
| **Tái lập & Kiểm toán CIFAR-100** | [`docs/CIFAR100_FINAL_REPRODUCTION_REPORT.md`](docs/CIFAR100_FINAL_REPRODUCTION_REPORT.md)<br>[`docs/CIFAR100_MULTISEED_ABLATION_REPORT.md`](docs/CIFAR100_MULTISEED_ABLATION_REPORT.md)<br>[`docs/CIFAR100_PREPROCESSING_AUDIT.md`](docs/CIFAR100_PREPROCESSING_AUDIT.md)<br>[`docs/original_vs_ours_protocol.md`](docs/original_vs_ours_protocol.md) | Báo cáo Headline Comparison, phân tích đa seed Table 4 (`42, 123, 2026`), kiểm toán khớp bitwise `C3-D` và đối chiếu từng dòng lệnh với code tác giả. |
| **Mở rộng Đa Miền: DTD & Aircraft** | [`docs/dtd_ablation_report.md`](docs/dtd_ablation_report.md)<br>[`docs/Limitations.md`](docs/Limitations.md) · [`docs/Limitations_2.md`](docs/Limitations_2.md)<br>[`docs/aircraft_ablation_report_vi.md`](docs/aircraft_ablation_report_vi.md) | Phân tích giai thừa $2 \times 2$ trên DTD & FGVC-Aircraft, kiểm định thống kê cặp và chứng minh định lý *Nghịch lý Độ quên khi tắt Smooth Projection*. |
| **Kiểm toán Pháp y W&B** | [`docs/WANDB_PROVENANCE_AUDIT.md`](docs/WANDB_PROVENANCE_AUDIT.md)<br>[`docs/WANDB_PROVENANCE_REMEDIATION_REPORT.md`](docs/WANDB_PROVENANCE_REMEDIATION_REPORT.md) | Hồ sơ kiểm toán nguồn gốc các runs W&B, bảng đối chiếu checksum SHA256 của toàn bộ Provenance Artifacts (`v0`). |
| **Critical Analysis, Lab 2 & Poster `v5`** | [`poster/README.md`](poster/README.md)<br>[`results/poster/p9_frozen_ceiling/RESULTS.md`](results/poster/p9_frozen_ceiling/RESULTS.md) · [`results/poster/figures/tables.md`](results/poster/figures/tables.md)<br>[`docs/CRITICAL_ANALYSIS_REPORT.md`](docs/CRITICAL_ANALYSIS_REPORT.md)<br>[`docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md`](docs/LAB2_EMPIRICAL_DEMONSTRATION_REPORT.md)<br>[`docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md`](docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md) | Toàn bộ kế hoạch đăng ký trước, luật bác bỏ, bảng ánh xạ số liệu Poster `v5` (`P0–P10` & `E1/E3`), chứng minh toán học và kịch bản thuyết trình + 15 câu hỏi vấn đáp Poster Workshop. |

### 7.2. Tài liệu Tham khảo
1. **Zhuang, H., Liu, Y., He, R., Tong, K., Zeng, Z., Chen, C., Wang, Y., & Chau, L.-P. (2024).** *F-OAL: Forward-only Online Analytic Learning with Fast Training and Low Memory Footprint in Class Incremental Learning*. NeurIPS 2024, 37, 41517–41538.
2. **Haykin, S. (2002).** *Adaptive Filter Theory* (4th ed.). Prentice Hall *(RLS & forgetting factor)*.
3. **Fang, Y., et al. (2024).** *AIR: Analytic Imbalance Rectifier for Class-Incremental Learning*. arXiv:2408.10349.
4. **Oquab, M., et al. (2024).** *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024.
5. **Golub, G. H., Heath, M., & Wahba, G. (1979).** *Generalized Cross-Validation as a Method for Choosing a Good Ridge Parameter*. Technometrics, 21(2), 215–223.
6. **Zhou, D.-W., et al. (2024).** *Revisiting Class-Incremental Learning with Pre-Trained Models: Generalizability and Adaptivity are All You Need (APER)*. IJCV 2024.
7. **McDonnell, M. D., Gong, D., Parvaneh, A., Abbasnejad, E., & van den Hengel, A. (2023).** *RanPAC: Random Projections and Pre-trained Models for Continual Learning*. NeurIPS 2023.
8. **Hendrycks, D., et al. (2021).** *The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization (ImageNet-R)*. ICCV 2021.
9. **Hayes, T. L., & Kanan, C. (2020).** *Lifelong Machine Learning with Deep Streaming Linear Discriminant Analysis (Deep SLDA)*. CVPRW 2020.
10. **Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020).** *Dark Experience for General Continual Learning: a Strong, Simple Baseline (DER++)*. NeurIPS 2020.
11. **Cover, T. M. (1965).** *Geometrical and Statistical Properties of Systems of Linear Inequalities with Applications in Pattern Recognition*. IEEE Trans. EC, 1965.
12. **Marchenko, V. A., & Pastur, L. A. (1967).** *Distribution of Eigenvalues for Some Sets of Random Matrices*. Math. USSR-Sbornik, 1967.
