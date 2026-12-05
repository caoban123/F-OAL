# KỊCH BẢN TRÌNH BÀY & BỘ 15 CÂU HỎI VẤN ĐÁP POSTER WORKSHOP (BẢN NỘP CHÍNH THỨC `v5`)

> **Điều hướng nhanh:** [← Trang chủ `README.md`](../README.md) | [Tài liệu Poster `poster/README.md`](../poster/README.md) | [Poster A2 `v5` (`.pptx`)](../poster/F-OAL_Poster_A2_v5.pptx) | [Kết quả `P9` Frozen Ceiling](../results/poster/p9_frozen_ceiling/RESULTS.md) | [W&B Report Poster A2](https://forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction/reports/F-OAL-Gi%E1%BA%A3i-th%C3%ADch-poster-A2-h%E1%BB%8Dc-m%E1%BB%99t-l%C6%B0%E1%BB%A3t-%C3%ADt-qu%C3%AAn-nh%C6%B0ng-d%E1%BB%B1a-tr%C3%AAn-hai-gi%E1%BA%A3-%C4%91%E1%BB%8Bnh-ng%E1%BA%A7m--VmlldzoxODM1OTE5Mg)
>
> **Học phần:** Nhập môn Học máy (*Introduction to Machine Learning*) — Trường ĐHKHTN, ĐHQG-HCM (HCMUS)
> **Nhóm 12:** **Nguyễn Cao Bản · Võ Thái Thành · Phan Thế Phong** (`24122014 · 24122029 · 24122050`)
> **Poster treo tại Workshop:** [`poster/F-OAL_Poster_A2_v5.pptx`](../poster/F-OAL_Poster_A2_v5.pptx) (1 slide khổ dọc `Portrait A2`, `420 × 594 mm`, `theme_classic`).

---

## 1. Kịch Bản Pitch 3 Phút 30 Giây Đứng Cạnh Poster `v5` (Chia Đều Cho 3 Thành Viên)

### Thành viên 1 (0:00 – 1:10) — Kiến trúc F-OAL & Ba Điểm Mạnh Được Bảo Chứng (Ô `01` & `02`)
* *(Chỉ vào Hình 1 ở Ô `01`)*:
  "Chào thầy/cô. Nhóm em nghiên cứu bài báo **F-OAL (NeurIPS 2024)** giải bài toán Học tăng dần trực tuyến một lượt không lưu mẫu cũ (*Exemplar-Free OCIL*). Như Hình 1 của bài báo, F-OAL gồm hai khối: (1) một **ViT-B/16 tiền huấn luyện đóng băng hoàn toàn** kết hợp trung bình 12 tầng đặc trưng và phép chiếu ngẫu nhiên Sigmoid; và (2) một **bộ phân loại giải tích RLS** cập nhật theo từng mini-batch bằng đồng nhất thức Woodbury."
* *(Chỉ sang Ô `02` — 3 Điểm mạnh)*:
  "Qua kiểm chứng độc lập trên 3 bộ dữ liệu **CIFAR-100, DTD và FGVC-Aircraft**, nhóm xác nhận **3 điểm mạnh thực chất**:
  1. **Thứ nhất**: Cập nhật từng lô 10 ảnh bằng RLS cho đúng nghiệm Hồi quy Ridge học gộp một lần trên toàn bộ dữ liệu đã thấy — độ lệch trọng số chỉ ở mức sai số làm tròn `10⁻¹⁰` đến `10⁻¹²` và **dự đoán kiểm thử trùng 100%** trên cả 3 tập (`P1`).
  2. **Thứ hai**: Dù không giữ bất kỳ ảnh hay đặc trưng cũ nào, trên CIFAR-100 (3 seed, cùng luồng `P10`), F-OAL chỉ quên **`5,7%`**, thấp hơn hẳn hai phương pháp lưu `5.000` đặc trưng cũ là **ER (`16,9%`)** và **DER++ (`20,6%`)**.
  3. **Thứ ba**: Bộ nhớ trạng thái cố định ở mức **`7,6 MB`** (nhỏ hơn bộ đệm `14,6 MB` của ER), không lan truyền ngược qua ViT và đạt $A_{\text{last}}$ cao hơn NCM `+8,6` điểm, SLDA `+0,8` điểm — dù trên đặc trưng đã trích sẵn thì phép nhân ma trận của F-OAL (`34s`) không nhanh hơn ER (`5s`).
  Tuy nhiên, toàn bộ thành công đó dựa ngầm trên **hai giả định chí mạng** gắn đúng vào hai khối của Hình 1."

---

### Thành viên 2 (1:10 – 2:20) — Điểm yếu 1: Dữ liệu Lệch lớp & Hướng phát triển 1 (Ô `03` & Hình 2)
* *(Chỉ vào khung công thức đỏ ở Ô `03`)*:
  "Điểm yếu thứ nhất nằm ngay trong **khối RLS**. Ở Figure 3 của bài báo, tác giả vẽ độ lớn cột trọng số $\|\hat{\mathbf{w}}_c\|_2$ đều nhau để khẳng định RLS không thiên lệch lớp. Nhưng Hình 3 đó được đo trên tập DTD cân bằng tuyệt đối (mọi lớp đều 40 ảnh). Từ phương trình chuẩn luôn đúng $(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}+\gamma\mathbf{I})\hat{\mathbf{w}}_c = N_c\hat{\boldsymbol{\mu}}_c$, mỗi ảnh đóng góp bằng nhau vào sai số bình phương nên khi dữ liệu lệch lớp, lớp 5 ảnh có ít 'phiếu' hơn lớp 500 ảnh tới 100 lần — làm độ lớn cột $\|\hat{\mathbf{w}}_c\|_2$ co lại theo $N_c$."
* *(Chỉ sang Hình 2 bên phải)*:
  "Nhóm kiểm chứng trên CIFAR-100 (3 seed, phân bổ đều lớp hiếm qua cả 10 task): khi độ lệch $\rho = 100$, độ chính xác cuối của 1/3 lớp ít ảnh nhất rơi tự do **`60,8` điểm** — từ `87,5%` xuống chỉ còn **`26,6%`**, và tương quan giữa $\|\hat{\mathbf{w}}_c\|_2$ với $N_c$ đạt **`+0,89`** (Hình 2 phải).
  Hướng phát triển 1 vẫn giữ nguyên luật **1 lượt, 0 lưu mẫu** qua 2 bước: (1) lúc học nhân trọng số ngược tần suất $(N_{\text{ref}}/\hat{N}_c)^{0,65}$ ngay trong cập nhật Woodbury, và (2) lúc suy luận chia điểm lớp $c$ cho $\|\hat{\mathbf{w}}_c\|_2^{0,55}$. Kết quả khôi phục nhóm lớp hiếm từ `26,6%` lên **`69,3%`** (chỉ riêng bước chia cột cũng đạt `55,1%`). Nhóm cũng ghi rõ giới hạn là hai số mũ đang đặt tay và trên Aircraft khi lớp hiếm chỉ còn 1 ảnh, phương pháp trọng số kiểu AIR mới nâng `26,1%` lên `34,6%`."

---

### Thành viên 3 (2:20 – 3:30) — Điểm yếu 2: Backbone Đóng băng, Bảng 1 & Tổng kết (Ô `04`, Hình 3 & Bảng 1)
* *(Chỉ vào Ô `04` và Hình 3)*:
  "Điểm yếu thứ hai nằm ngay ở **khối ViT đóng băng**. Chính vì Điểm mạnh 1 chứng minh tầng phân loại $\hat{\mathbf{W}}$ đã đạt nghiệm Ridge tối ưu trên đặc trưng đóng băng, cách duy nhất để cải thiện mạnh là thay đổi bản thân đặc trưng $f_\theta$ — nhưng F-OAL không bao giờ cập nhật $\theta$.
  Để kiểm định nghiêm ngặt, nhóm đăng ký trước thí nghiệm **`P9`** trước khi chạy: so khoảng cách giữa F-OAL và trần *fine-tune toàn bộ ViT* trên tập **gần ảnh pretrain (CIFAR-100)** với tập **xa ảnh pretrain (ImageNet-R, 200 lớp tranh vẽ/phác thảo)**. Đúng như dự báo ở Hình 3 trái: trên CIFAR-100 F-OAL hụt trần **`7,3` điểm** (`85,7` vs `93,0`), nhưng sang ImageNet-R khoảng cách tăng hơn gấp đôi lên **`15,8` điểm** (`70,1` vs `85,8`)! Tương tự trên Aircraft ở Hình 3 phải, đổi hẳn đầu phân loại (`RanPAC`, `SLDA`) chỉ tăng tối đa **`+4` điểm**, trong khi giữ nguyên F-OAL và đổi backbone sang `DINOv2` tăng vọt **`+16` điểm** (`54,5` lên `70,4`).
  **Hướng phát triển 2**: fine-tune ViT trên riêng Task 1 rồi đóng băng lại cho cả luồng RLS (tương tự APER/RanPAC), giúp kéo ImageNet-R tăng **`+4,4` điểm** (`74,4%`) và CIFAR-100 tăng `+1,0` điểm (`86,7%`), với đánh đổi minh bạch là phá luật 1-pass tại riêng Task 1."
* *(Chỉ xuống Bảng 1)*:
  "Cuối cùng, **Bảng 1** tóm tắt **6 giới hạn phụ** mà nhóm đã kiểm chứng thêm — từ việc chọn $\gamma, D$ trên tập test (`P6`), chi phí bậc hai $\Theta(D^2)$ và Double-Descent ở $\gamma = 10^{-3}$ (`E3`), thiếu mô tả phương sai phép chiếu (`C1`), kẹt nhãn cũ khi nhãn đổi giữa luồng (`P8`), đến bất ổn `float32` ở $\gamma$ nhỏ (`P7`) — toàn bộ mã và W&B runs đều truy cập qua mã QR ở góc phải. Nhóm xin lắng nghe câu hỏi từ thầy/cô ạ!"

---

## 2. Bộ 15 Câu Hỏi Vấn Đáp Chuyên Sâu & Đáp Án Định Lượng

1. **Hỏi: Tại sao trên Hình 3 (phải) tiêu đề ghi `đổi backbone +16`, trong khi hai cột vẽ ở bên phải là `41,0` (`ViT in1k`) và `70,4` (`DINOv2`) chênh nhau tới `29,4` điểm?**
   - **Đáp:** Mốc so sánh chuẩn là cấu hình **F-OAL của bài báo (`augreg2`, cột ngoài cùng bên trái `54,5%`)**:
     - Giữ `augreg2` và đổi head (`F-OAL 54,5` $\to$ `SLDA 58,5`): tăng **`+4,0` điểm** (`+4`).
     - Giữ nguyên F-OAL và đổi backbone từ `augreg2` (`54,5`) lên `DINOv2` (`70,4`): tăng **`+15,9` điểm** (`+16`, ở $A_{\text{avg}}$ là `64,2 -> 79,8`, tức `+15,6`). Cột `ViT in1k` (`41,0`) cho thấy chiều ngược lại: hạ chất lượng backbone làm mất ngay `13,5` điểm $A_{\text{last}}$.

2. **Hỏi: Hướng phát triển 2 (fine-tune ViT trên Task 1) phá vỡ ràng buộc 1-pass và dùng Backpropagation — vậy có mâu thuẫn với mục tiêu *Forward-only* của F-OAL không?**
   - **Đáp:** Có đánh đổi rõ ràng và nhóm ghi thẳng vào mục *"Giới hạn của hướng 2"* trên Poster: nó **phá luật 1-pass ở riêng Task 1** (5 epoch AdamW trên 10% dữ liệu đầu tiên), sau đó đóng băng hoàn toàn nên từ **Task 2 đến Task 10** vẫn 100% *forward-only, one-pass, zero-replay* như F-OAL. Đây là cơ chế đã được kiểm chứng trong dòng nghiên cứu APER (IJCV 2024) và RanPAC Phase 1 (NeurIPS 2023), cho thấy chỉ cần một bước thích nghi miền ngắn ở đầu luồng đã gỡ được `+4,4` điểm trên ImageNet-R.

3. **Hỏi: Vì sao ở `P9` trần (Ceiling) chỉ chạy 1 lần với công thức cố định mà không tinh chỉnh siêu tham số?**
   - **Đáp:** Nhóm **đăng ký trước toàn bộ công thức** (`AdamW lr=3e-5, wd=0.05, 5 epochs, cosine, lấy đúng epoch 5`) trong `results/poster/p9_frozen_ceiling/PLAN.md` trước khi chạy bất kỳ thí nghiệm nào để đảm bảo **không chỉnh trên tập test** và áp dụng công bằng y hệt nhau cho cả CIFAR-100 và ImageNet-R. Thực tế nếu tinh chỉnh kỹ hơn nữa cho trần, khoảng cách `gap` trên ImageNet-R thậm chí còn rộng hơn `15,8` điểm — nên `15,8` là một cận dưới bảo thủ.

4. **Hỏi: Tại sao trong Điểm mạnh 3 nhóm lại nói F-OAL (`34s`) CHẬM HƠN ER (`5s`)? Bài báo gốc nói F-OAL nhanh hơn ER `2,5×` cơ mà?**
   - **Đáp:** Hai phép đo nằm ở hai tầng khác nhau và không hề mâu thuẫn:
     - **Toàn pipeline từ ảnh thô (`Table 3` bài báo):** ER phải chạy **Backpropagation qua toàn bộ mạng ViT 85,8 triệu tham số** trên cả ảnh mới lẫn ảnh replay, nên tốn `652s` còn F-OAL chỉ forward ViT nên tốn `261s` (nhanh hơn `2,5×`).
     - **Trên đặc trưng đã trích sẵn (`P10`):** Khi bỏ qua bước ViT và chỉ chạy đầu phân loại trên CPU, ER chỉ cập nhật 1 tầng tuyến tính `768 -> C` nên cực nhanh (`5s`), còn F-OAL phải nhân cập nhật ma trận $\mathbf{R} \in \mathbb{R}^{1000\times 1000}$ cỡ $\Theta(D^2 S)$ nên mất `34s`. Nói rõ cả hai giúp đánh giá đúng nguồn gốc thực sự của tốc độ F-OAL.

5. **Hỏi: Ở `P10`, tại sao nhóm chỉ đưa kết quả CIFAR-100 lên Poster mà không đưa DTD?**
   - **Đáp:** Nhóm có chạy đầy đủ cả DTD (`1zjq4hlj`): F-OAL quên `8,2%`, còn ER quên `52,4%` và DER++ quên `67,1%`. Tuy nhiên trên DTD chỉ có `40 ảnh/lớp`, một lượt duyệt duy nhất cực kỳ bất lợi cho SGD/AdamW của ER và DER++ (nhiều lớp học chưa tới đỉnh đã sang task sau), nên đưa con số DTD lên Poster sẽ phóng đại lợi thế của F-OAL một cách thiếu công bằng. Nhóm ghi minh bạch con số DTD ở `poster/README.md` và chỉ đưa CIFAR-100 (nơi ER khớp sát bản tái lập `16,9%` vs `16,7%`) lên Poster.

6. **Hỏi: Tại sao trong Hướng 1 (`BalancedOnlineRidgeRLS`), bước (1) trọng số ngược tần suất và bước (2) chia chuẩn cột đều cần thiết?**
   - **Đáp:** Mất cân bằng trong MSE gây hai hiệu ứng: (i) làm ngắn độ dài vector trọng số $\|\hat{\mathbf{w}}_c\|_2$, và (ii) làm xoay hướng vector $\hat{\mathbf{w}}_c$ lệch khỏi tâm lớp hiếm do bị áp đảo bởi $V - N_c$ mẫu âm trên nền kích hoạt dương $(0,1)^D$. Bước (2) chia cột chỉ sửa độ dài (gỡ `+28,5` điểm lên `55,1%`), còn bước (1) tái cân bằng ma trận Gram trong cập nhật Woodbury sửa cả hướng vector, nâng tiếp thêm `+14,2` điểm lên **`69,3%`**.

7. **Hỏi: Tại sao Hướng 1 / AIR lại hoạt động rất tốt trên CIFAR-100 (`72,4 -> 86,9`) nhưng chỉ tăng ít trên FGVC-Aircraft (`26,1 -> 34,6`) ở $\rho = 100$?**
   - **Đáp:** Vì FGVC-Aircraft chỉ có trung bình `33` ảnh/lớp ngay từ đầu; khi nén theo $\rho = 100$, có tới **33/100 lớp chỉ còn đúng 1 ảnh huấn luyện duy nhất** (*1-shot*). Khi một lớp máy bay tinh chỉ có 1 ảnh, không gian đặc trưng đóng băng không đủ thông tin ước lượng phương sai nội lớp — tăng trọng số mẫu duy nhất đó chỉ cứu được một phần thiên lệch chứ không thể tạo thêm dữ liệu mới.

8. **Hỏi: Vì sao nhóm chuyển Double-Descent & $O(D^2)$ xuống Bảng 1 thay vì giữ làm Điểm yếu 2 như bản đầu?**
   - **Đáp:** Qua phản biện chéo trong nhóm: hiện tượng Double-Descent ở $D \approx V = 1{,}600$ chỉ sập khi cố tình hạ $\gamma = 10^{-3}$, còn ở cấu hình mặc định $\gamma = 1$ của bài báo thì **không sập** (và $\gamma_{\text{auto}}$ đạt `87,74%` gần ngang $\gamma = 1$ là `87,71%` tại $D=1{,}000$). Ngược lại, **Backbone đóng băng (`P9`)** đánh thẳng vào cấu hình chuẩn của bài báo (`γ=1, D=1000`) trên 3 seeds và cho mức hụt trần gấp đôi khi rời xa miền pretrain (`15,8` vs `7,3` điểm).

9. **Hỏi: Giải thích vì sao chọn $\gamma, D$ trên tập test lại gây độ lạc quan tới `4,5` điểm trên Aircraft (`P6`)?**
   - **Đáp:** Trên Aircraft có 100 lớp nhưng tập test chỉ có 3.333 ảnh (~33 ảnh/lớp) và phương sai theo thứ tự lớp lớn (`std = 3,70 pp`). Khi quét lưới $\gamma \times D$ rồi nhặt cặp đạt điểm cao nhất trên tập test, bộ chọn vô tình ăn khớp vào nhiễu mẫu của tập test. Nếu chọn đúng quy trình trên tập validation tách từ train, độ chính xác tụt `4,45 pp` (`65,82% -> 61,37%`). Chọn $\gamma$ không nhìn test bằng **GCV** cho `63,22%` — tương đương dùng luôn mặc định $\gamma = 1$ (`64,22%`).

10. **Hỏi: Tại sao `float32` vẫn chạy đúng ở $\gamma = 1$ nhưng lại vỡ xuống `8,1%` khi $\gamma = 0,001$ (`P7`)?**
    - **Đáp:** Công thức Woodbury trừ liên tiếp $\mathbf{R}_t = \mathbf{R}_{t-1} - \Delta\mathbf{R}$ qua `5.000` mini-batch trên CIFAR-100. Khi $\gamma = 0,001$, chuẩn của $\mathbf{R}_0 = 1000\mathbf{I}$ rất lớn và số điều kiện của $\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \gamma\mathbf{I}$ xấu đi nghiêm trọng; sai số làm tròn `float32` (`~10⁻⁷`) tích tụ làm $\mathbf{R}_t$ mất tính đối xứng xác định dương và sinh trị riêng âm gây phân kỳ. Chỉ cần tính bằng `float64` (như code gốc) hoặc đối xứng hóa $\mathbf{R} \leftarrow \frac{1}{2}(\mathbf{R} + \mathbf{R}^\top)$ sau mỗi bước là khôi phục ổn định (tại $\gamma=0,01$ trên Aircraft: `52,79% -> 60,07%`).

11. **Hỏi: Tại sao thí nghiệm đổi miền `P5` lại bị bác bỏ trước khi nhóm làm thí nghiệm đổi nhãn `P8`?**
    - **Đáp:** Nhóm giữ đúng tinh thần khoa học đặt luật bác bỏ trước khi chạy: ở `P5`, ảnh DTD đổi miền (`clean -> blur -> noise -> gray -> lowres`) nhưng **nhãn lớp giữ nguyên**; khi đó thông tin từ ảnh sạch cũ vẫn giúp ích cho ảnh nhiễu mới nên hệ số quên $\lambda = 0,99$ làm mất `3,3` điểm (`68,8% -> 65,4%`). Nhóm ghi nhận `P5` bị bác bỏ, rồi mới làm kiểm tra bổ sung `P8` (đổi nhãn 20/40 lớp giữa luồng) để chỉ rõ ranh giới: RLS chỉ bị kẹt khi **chính ánh xạ đặc trưng $\to$ nhãn thay đổi** (`56,3%` vs `70,0%`), đồng thời nêu rõ `P8` nằm ngoài phạm vi bài toán OCIL chuẩn.

12. **Hỏi: Tại sao RanPAC lại nhỉnh hơn F-OAL trên cả 3 tập dữ liệu ở `P2` (Aircraft `+2,0 pp` cả 3 seed)?**
    - **Đáp:** Cả F-OAL và RanPAC đều giải bài toán Ridge trên phép chiếu ngẫu nhiên đóng băng, nhưng RanPAC mở rộng chiều chiếu lớn hơn ($M = 10{,}000$ với ReLU), tự chọn $\lambda$ thích nghi trên 20% dữ liệu huấn luyện và không bị ép vào $D = 1{,}000, \gamma = 1$. Kết quả này củng cố luận điểm: sức mạnh chính đến từ không gian đặc trưng pretrain + nghiệm Ridge, không phải thiết kế độc nhất của hàm Sigmoid hay $D=1{,}000$.

13. **Hỏi: Lỗi thiếu phương sai phép chiếu ở `C1` là lỗi của phương pháp F-OAL hay lỗi trình bày của bài báo?**
    - **Đáp:** Là **lỗi mô tả trong bài báo**, không phải lỗi thuật toán gốc — nhóm đã ghi nhận rất công bằng trên Bảng 1 của Poster `v5`. Mã nguồn tác giả dùng `nn.Linear(768, 1000, bias=False)` mặc định của PyTorch (Kaiming uniform $\sigma_P^2 = \frac{1}{3\cdot 768}$ nên `0%` bão hòa), nhưng văn bản bài báo trang 4 chỉ viết lấy mẫu từ *"normal distribution"* mà bỏ quên hệ số $1/d_{\text{in}}$, khiến bất kỳ ai cài độc lập theo chữ $\mathcal{N}(0, 1)$ đều bị bão hòa `>81%` Sigmoid và mất `16–19` điểm trên DTD/Aircraft.

14. **Hỏi: Kiểm chứng `P0` ở chân trang dùng để đảm bảo điều gì?**
    - **Đáp:** Vì các thí nghiệm `P1–P10` chạy trên **bộ nhớ đệm đặc trưng ViT đóng băng** để tiết kiệm GPU và đảm bảo mọi head so sánh đúng trên cùng 1 tensor đặc trưng, `P0` (`08stysqe`) kiểm tra chéo 9 runs `A0` (3 seeds × 3 tập dữ liệu) giữa chạy từ ảnh thô gốc và chạy từ cache — xác nhận khớp `9/9` runs với sai số $\le 0,01$ điểm phần trăm trước khi chấp nhận bất kỳ kết quả `P1–P10` nào.

15. **Hỏi: Nếu triển khai F-OAL cho một ứng dụng thực tế (ví dụ phân loại ảnh y tế có lệch lớp và xa ImageNet), nhóm sẽ đề xuất kiến trúc nào?**
    - **Đáp:** Kết hợp trực tiếp **cả 2 hướng phát triển** của Poster `v5` trên nền `float64` với $\gamma$ chọn qua GCV (hoặc $\gamma=1$):
      1. Dùng backbone tiền huấn luyện mạnh gần miền nhất (hoặc **fine-tune ViT / LoRA ở Task 1** rồi đóng băng như Hướng 2 — tăng mạnh nhất khi xa ImageNet).
      2. Thay tầng RLS gốc bằng **`BalancedOnlineRidgeRLS` (Hướng 1)** để chống sụp đổ các lớp bệnh hiếm mà vẫn giữ nguyên ưu điểm 1-pass và không cần lưu ảnh bệnh nhân (bảo vệ quyền riêng tư y tế).
