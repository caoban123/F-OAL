# Poster: Critical Analysis + Empirical Demonstration (Nhóm 12)

> **Điều hướng nhanh:** [← Trang chủ `README.md`](../README.md) | [Kịch bản Bảo vệ Poster Workshop](../docs/POSTER_WORKSHOP_DEFENSE_GUIDE.md) | [Checklist Giảng viên](../docs/TEACHER_COMPLIANCE_CHECKLIST.md) | [W&B Report Poster A2](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-Gi%E1%BA%A3i-th%C3%ADch-poster-A2-h%E1%BB%8Dc-m%E1%BB%99t-l%C6%B0%E1%BB%A3t-%C3%ADt-qu%C3%AAn-nh%C6%B0ng-d%E1%BB%B1a-tr%C3%AAn-hai-gi%E1%BA%A3-%C4%91%E1%BB%8Bnh-ng%E1%BA%A7m--VmlldzoxODM1OTE5Mg)

## Bản nộp cuối: poster tiếng Anh (2026-12-05)

[`F-OAL_Poster_A2_EN.pptx`](F-OAL_Poster_A2_EN.pptx) (PDF in: [`F-OAL_Poster_A2_EN.pdf`](F-OAL_Poster_A2_EN.pdf), ảnh: [`F-OAL_Poster_A2_EN_preview.png`](F-OAL_Poster_A2_EN_preview.png)).
Dịch từ bản tiếng Việt sang tiếng Anh và sửa tiếp trên Canva; không dựng lại bằng script. Khác bản tiếng Việt:

* Tiêu đề: "F-OAL: One Pass, Little Forgetting — But Sensitive to Class Imbalance and Large Domain Gaps". "Domain gap" là chữ APER [6] và RanPAC [7] dùng cho khoảng cách giữa dữ liệu pretrain và dữ liệu đích; không dùng "domain shift" vì trong continual learning chữ đó hay hiểu là phân phối đổi giữa các task trong stream (P5 đã thử kiểu đó, giả thuyết không đứng). Điểm yếu 2 ghi "Assumption" thay cho "Hidden assumption", vì paper (trang 10, mục 4.8) đã tự nêu limitation "reliance on a powerful pre-trained backbone encoder". Điểm yếu 1 giữ "Hidden assumption" vì paper không nhắc chuyện lệch lớp.
* Điểm yếu 2: "W is already the optimal ridge fit… the main lever left is the features" (head đổi được vài điểm, xem Hình 3 phải, nên không viết "only the features").
* Điểm yếu 1: số lớp hiếm ở ρ = 100 lấy cùng một lượt P4 (`fim2gobp`): F-OAL 26.1, NCM 65.2, SLDA 65.6.
* Ô "Two other checks": N(0, 1) ghi là cách đọc theo chữ "normal distribution" (paper không ghi phương sai); số 16.5 / 18.8 ghi rõ ViT-B/16 in1k, seed 42 (`u7apoirr`, `do82b0k3`).
* Tài liệu [3] AIR: tác giả đầu là Di Fang. [2] bỏ ghi chú "forgetting factor".
* Mã run W&B không ghi giữa câu nữa: mỗi số trỏ tới [9]–[18]; bảng hình → config → run nằm trong W&B Report Poster A2 (QR góc phải trên, link ở đầu file này). Khổ file đúng A2 (420 × 594 mm).
* Dải chú thích cuối poster: viết tắt (RLS, DTD, ER/DER++, NCM, SLDA, GCV), chỉ số (A_last, A_avg, F) và mọi ký hiệu trong hai hộp công thức (W, ŵ_c, R, Φ, Ω, σ, f_θ, θ₁, 𝒟₁, ℒ_CE, N_c, V, μ̂_c, α, σ², ρ, γ, D). α, V, σ² theo mô hình đơn giản ở `docs/CRITICAL_ANALYSIS_REPORT.md` (L1.2).
* Điểm yếu 1: Fig. 3 của paper ghi "columns of W of similar length" (không phải "equal"): hình cho thấy độ dài cột gần nhau, không bằng hẳn.

## Bản tiếng Việt (2026-12-03)

[`F-OAL_Poster_A2_VI.pptx`](F-OAL_Poster_A2_VI.pptx) (ảnh: [`F-OAL_Poster_A2_VI_preview.png`](F-OAL_Poster_A2_VI_preview.png)).
ít chữ hơn (1.249 → khoảng 1.115 từ), tên mục 01, 02 ngắn lại, Hình 1 ghi tên hình gốc,
"Fig. 3" ghi rõ là hình của paper, điểm mạnh 1 thêm DTD, điểm mạnh 2 thêm DER++ (P10), điểm mạnh 3 so tốc độ
và bộ nhớ với phương pháp khác (F-OAL không nhanh hơn trên đặc trưng trích sẵn), hướng 1 viết bằng 2 bước chữ.

```bash
POSTER_THEME=classic python scripts/build_poster_assets.py
POSTER_THEME=classic python scripts/build_poster_a2.py poster/F-OAL_Poster_A2_VI.pptx
```

Số mới:

| Số trên poster | Run W&B | Nguồn |
|---|---|---|
| S1: DTD lệch 9,6·10⁻¹², dự đoán trùng 100% | `2ws7bvma` (P1_rls_equals_ridge_dtd) | `results/poster/p1_rls_equals_ridge_dtd/results.json` |
| S2: quên F-OAL 5,7%, ER 16,9%, DER++ 20,6% (CIFAR-100, 3 seed) | `rkp8i5x3` (P10_replay_forgetting_cifar100) | `results/poster/p10_replay_forgetting/summary.json` |
| S3: cả luồng F-OAL 34 s, ER 5 s, cùng máy; bộ đệm ER 5.000 × 768 float32 = 14,6 MB | `rkp8i5x3` | như trên, `seconds_mean` |
| S3: NCM, SLDA kém 8,6 và 0,8 điểm A_last | `s3cbnbat` (P2_head_swap_cifar100) | `results/poster/p2_head_swap/summary.json` |

P10 (kế hoạch: `results/poster/p10_replay_forgetting/PLAN.md`, đặt trước khi chạy): ER trong harness quên 16,9%,
khớp ER của bản tái lập (16,7%, `xlcme1c3`) trong ±5 điểm. Cả 3 seed ER và DER++ đều quên hơn F-OAL → điểm mạnh 2
giữ nguyên. Trên DTD (40 ảnh/lớp) hai cách ôn lại học kém hẳn trong một lượt: quên 52,4% (ER) và 67,1% (DER++),
F-OAL 8,2% (`1zjq4hlj`); không đưa lên poster vì một lượt với ít ảnh bất lợi cho SGD. Run từng seed (18 run)
nằm offline ở `F-OAL-poster-wandb/p10/`, chưa sync.

## 1. Thí nghiệm P0–P8

| Mã | Câu hỏi | Script | Kết quả | Trên poster |
|---|---|---|---|---|
| P0 | Feature cache có ra đúng A0 đã báo cáo? | `scripts/poster/p0_feature_cache_check.py` | `results/poster/p0_feature_cache_check/` | chân trang |
| P1 | RLS từng batch có bằng ridge học một lần? | `p1_rls_equals_ridge.py` | `p1_rls_equals_ridge/` | điểm mạnh S1 |
| P2 | Cùng feature, đổi bộ phân loại | `p2_head_swap.py` | `p2_head_swap/` | điểm yếu 1, S2 |
| P3 | Giữ F-OAL, đổi backbone | `p2_head_swap.py --backbone-tag ...` | `p3_backbone_swap/` | điểm yếu 1, hướng 1 |
| P4 | Luồng lệch lớp (ρ = 1…100) | `p4_class_imbalance.py` | `p4_class_imbalance/` | điểm yếu 2, hướng 2 |
| P5 | Ảnh đổi miền, nhãn giữ nguyên | `p5_domain_drift.py` | `p5_domain_drift/` | điểm mạnh S3 |
| P6 | γ, D chọn trên test vs validation; GCV; phổ trị riêng | `p6_gamma_dim_selection.py`, `p6b_spectrum.py` | `p6_gamma_dim_selection/` | giới hạn L1 |
| P7 | RLS ở float32 vs float64 | `p7_float32_precision.py` | `p7_float32_precision/` | giới hạn L2 |
| P8 | Nhãn đổi giữa luồng | `p8_label_swap.py` | `p8_label_swap/` | giới hạn L3 |

Hình và bảng markdown: `python scripts/poster/make_figures.py --results results/poster` → `results/poster/figures/`.

Tên cũ trong log và note nhóm: G1 → P0, E1 → P1, E3 → P2, E4 → P3, E11 → P4, E12 → P5, E5/E9/E5b → P6, E10 → P7, E12b → P8. Điểm yếu cũ W1 → W1, W5 → W2; giới hạn cũ W2 → L1, W4 → L2, W6 → L3. Khoá trong các file `summary.json` cũ (`w1`, `w5`, `w2_rejected`, `w6`, `w6_real_drift`) giữ nguyên để không đổi dữ liệu.

## 2. W&B

Project `hcmus-foal-reproduction`, tag `poster`. Mỗi thí nghiệm × dataset có **một run tóm tắt** (tag `summary`, nhóm `poster_P*`), tạo bằng `scripts/poster/log_summary_runs.py` từ file kết quả: summary chứa đúng số in trên poster, bảng `per_seed` chứa từng seed, file kết quả gắn làm artifact. 17 run:

`P0_feature_cache_check`, `P1_rls_equals_ridge`, `P2_head_swap_{cifar100,dtd,aircraft}`, `P3_backbone_swap_{cifar100,dtd,aircraft}`, `P4_class_imbalance_{cifar100,aircraft}`, `P5_domain_drift_dtd`, `P6_gamma_dim_selection_{cifar100,dtd,aircraft}`, `P7_float32_precision_{cifar100,aircraft}`, `P8_label_swap_dtd`.

444 run chi tiết (mỗi seed × cấu hình, do các script P* ghi lúc chạy) được giữ offline; đồng bộ khi cần đối chiếu từng seed.

## 3. Số trên poster → run

| Số trên poster | Run | Khoá trong summary |
|---|---|---|
| S1: W lệch 7,4·10⁻¹⁰, dự đoán trùng 100% | `P1_rls_equals_ridge` | `cifar100/relative_frobenius_diff`, `cifar100/test_prediction_agreement` |
| S2: 28 s cho cả luồng CIFAR-100 | `P2_head_swap_cifar100` | `foal/seconds_mean` (27,6 s, CPU); 8 MB = 1000² số float64 |
| S3: 68,8% vs 65,5% | `P5_domain_drift_dtd` | `foal/final_all_domains`, `foal_lam0.99/final_all_domains` |
| W1, biểu đồ chính: +2,7 / +1,4 / +15,6 và +1,2 / +0,3 / +2,0 | `P3_backbone_swap_*` | `gain/backbone_augreg2_to_dinov2`, `gain/head_foal_to_ranpac` |
| W1, biểu đồ 4 bộ phân loại | `P2_head_swap_*` | `{foal,ranpac,slda,ncm}/a_avg_mean` |
| W1: Aircraft +2,0, cả 3 seed | `P2_head_swap_aircraft` | `ranpac_minus_foal/mean`, `ranpac_minus_foal/seeds_positive` |
| W1: in1k mất 6,7–14,2 | `P3_backbone_swap_*` | `loss/backbone_augreg2_to_in1k` |
| Hướng 1: Aircraft 64,2 → 79,8, CIFAR +2,7 | `P3_backbone_swap_*` | `DINOv2/foal/a_avg_mean`, `augreg2 (paper)/foal/a_avg_mean` |
| W2, 2 biểu đồ (lớp hiếm, A_avg theo ρ) | `P4_class_imbalance_cifar100` | `{foal,foal_air,slda,ncm}/rho{1,10,50,100}/{few,a_avg}` |
| W2: NCM mất 12 điểm; RanPAC 75,0 | `P4_class_imbalance_cifar100` | `verdict/few_drop_ncm`, `ranpac/rho100/a_avg` |
| Hướng 2: 72,4 → 86,9; lớp hiếm 26,1 → 76,2 | `P4_class_imbalance_cifar100` | `foal/rho100/*`, `foal_air/rho100/*` |
| Hướng 2: Aircraft 26,1 → 34,6 | `P4_class_imbalance_aircraft` | `foal/rho100/a_avg`, `foal_air/rho100/a_avg` |
| L1: lạc quan 4,5 (Aircraft), 2,4 (DTD); GCV | `P6_gamma_dim_selection_*` | `optimism/mean`, `default/std_over_seeds`, `gcv_D1000/a_avg_mean` |
| L2: CIFAR γ = 0,001 float32 8,1% vs float64 90,5% | `P7_float32_precision_cifar100` | `D1000/gamma0.001/{float32,float64}/official/b10/a_avg_mean` |
| L3: 56,3% vs 70,0% | `P8_label_swap_dtd` | `foal/stage2_all`, `foal_lam0.99/stage2_all` |
| Chân trang: cache khớp 9/9 run, lệch ≤ 0,01 | `P0_feature_cache_check` | `runs_matching`, `max_abs_diff_*` |

"33/100 lớp Aircraft còn đúng 1 ảnh ở ρ = 100" đếm từ luồng của P4 (`imbalanced_stream` trong `p4_class_imbalance.py`), giống nhau ở cả 3 seed; không có run riêng.

## 4. Luật bác bỏ (đặt trước khi chạy) và kết quả

**W1. Điểm số đến từ backbone, không đến từ bộ phân loại (P2, P3).**
Lý thuyết: RLS cho đúng ridge trên toàn bộ dữ liệu đã thấy (P1), nên với feature đóng băng, F-OAL không vượt được bộ phân loại tuyến tính học offline trên cùng feature.
Bác bỏ nếu F-OAL hơn cả SLDA lẫn RanPAC trên ≥ 2/3 dataset, mỗi lần hơn > 2 std của hiệu ghép cặp cùng seed.
Kết quả: **không bị bác bỏ.** RanPAC ≥ F-OAL trên cả 3 dataset (Aircraft +1,64 / +1,96 / +2,30 theo seed).

**W2. Dữ liệu lệch lớp (P4).**
Lý thuyết: ridge cộng sai số bình phương của mọi ảnh như nhau, nên lớp có N_c ảnh kéo W theo tỉ lệ N_c.
Luật: (a) ở ρ = 100, độ chính xác 1/3 lớp hiếm của F-OAL tụt hơn NCM ≥ 5 điểm; (b) trọng số lớp kiểu AIR lấy lại ≥ nửa phần tụt.
Kết quả: (a) **đứng** trên cả 2 dataset (F-OAL tụt 60,6 / 52,8 điểm, NCM 12,3 / 26,4 ở CIFAR / Aircraft); (b) đạt ở CIFAR, không đạt ở Aircraft.
Nói rõ: luật ban đầu gộp (a) và (b) làm một; việc tách thành 2 vế làm **sau** lượt chạy thử Aircraft seed 42, khi đã thấy (a) đạt còn (b) không. Ngưỡng không đổi; luật gộp cũ vẫn nằm trong `p4_class_imbalance/summary.json` (khoá `stands`).

**L1. γ và D được chọn bằng tập test (P6).**
Bác bỏ nếu (chọn trên test − chọn trên validation) < 1 std giữa các seed ở cả Aircraft lẫn DTD.
Kết quả: **không bị bác bỏ**: 4,45 > 3,70 (Aircraft), 2,36 > 0,93 (DTD). GCV chọn γ không nhìn test cho kết quả ngang mặc định (63,2 / 85,6 so với 64,2 / 85,9). P6b: feature chưa trừ trung bình nên một trị riêng chiếm 99,2% vết của ZᵀZ (Aircraft, D = 1000), df(γ = 1) ≈ 388.

**L2. RLS ở float32 (P7).**
Luật: đứng nếu ở cấu hình paper (γ = 1, D = 1000) float32 lệch A_avg > 0,5 điểm hoặc sai số W > 1e-2.
Kết quả: **không đứng ở cấu hình paper** (lệch 0,00 điểm; code gốc dùng float64). Chỉ vỡ khi hạ γ ≤ 0,01: γ = 0,001 cho 8,1% (CIFAR) và 9,4% (Aircraft) ở float32, so với 90,5% và 55,5% ở float64. Đối xứng hoá R sau mỗi bước là đủ cứu (Aircraft γ = 0,01: 60,07 so với 60,06). Riêng batch = 1 trên CIFAR, sai số W cuối ở float32 là 8,1e-2, vượt ngưỡng 1e-2 dù γ = 1.

**L3. Không quên nên không bỏ được nhãn cũ (P5, P8).**
P5 (đặt trước): đứng nếu RLS có hệ số quên λ = 0,99 hơn F-OAL ≥ 2 điểm ở miền cuối mà trung bình các miền không tụt quá 1 điểm. Kết quả: **bị bác bỏ** (hơn −0,02 điểm). Ảnh đổi miền mà nhãn giữ nguyên thì dữ liệu cũ vẫn có ích, nên kết quả này lên poster thành điểm mạnh S3.
P8 (thêm **sau** khi P5 bác bỏ, ghi rõ là kiểm tra sau): 20/40 lớp DTD đổi nhãn giữa luồng; đứng nếu λ = 0,99 hơn F-OAL ≥ 2 điểm. Kết quả: **đứng**, 70,0% so với 56,3% (+13,7); F-OAL vẫn đoán nhãn cũ cho 36% ảnh của lớp đã đổi nhãn.

## 5. Ghi chú

- RanPAC chọn λ trên 20% train của task. Bản đầu để λ = 1e-8 thắng do nhiễu số khi task có ít ảnh hơn M, làm DTD sụp (76,8); đã sửa thành "bằng nhau thì chọn λ lớn" (commit `199bf64`) và chạy lại. Các run lỗi không dùng.
- Mỗi số trên poster là trung bình 3 seed; std nằm trong các run tóm tắt và `results/poster/figures/tables.md`.
- Tài liệu: [1] Zhuang et al., F-OAL, NeurIPS 2024 · [2] McDonnell et al., RanPAC, NeurIPS 2023 · [3] Hayes & Kanan, Deep SLDA, CVPRW 2020 · [4] Zhou et al., SimpleCIL, IJCV 2024 · [5] Fang et al., AIR, arXiv 2408.10349 · [6] Oquab et al., DINOv2, TMLR 2024.
