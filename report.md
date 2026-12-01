# Báo cáo Day 17 · Kiến trúc Mạng Nơ-ron trên MNIST

- **Học viên**: Nguyễn Khắc Bào (`2A202604072`) · K5-L34 · Track 4
- **Cấu hình dữ liệu & phần cứng**: `n_train = 55,000` ảnh huấn luyện (`val = 5,000`, `test = 10,000`), `epochs = 2`, chạy trên CPU `13th Gen Intel(R) Core(TM) i7-1355U` (Windows 11, PyTorch `2.15.0+cpu`).

---

## 1. MLP và CNN (`raw_mlp` vs `cnn w8-flatten`)

| Model | Config | Tham số (`params`) | `val_acc` (3 seed) | `val_shift4` (3 seed) | `p95_ms` (trung vị) | `train_s` (3 seed) |
|---|---|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 0.9523 ± 0.0041 (95.23 ± 0.41%) | 0.2796 ± 0.0101 (27.96 ± 1.01%) | 0.020 ms | 1.3 ± 0.1 s |
| `cnn` | `w8-flatten` | 9,098 | 0.9809 ± 0.0012 (98.09 ± 0.12%) | 0.6033 ± 0.0140 (60.33 ± 1.40%) | 0.321 ms | 16.3 ± 0.2 s |

**Vai trò của việc dùng chung kernel (weight sharing):**
- `raw_mlp` duỗi ảnh $28\times 28$ thành vector 784 chiều và nối đầy đủ vào 64 nơ-ron ẩn ($784\times 64 + 64 = 50,240$ tham số riêng ở tầng đầu). Mỗi nơ-ron phải học lại trọng số riêng cho từng toạ độ pixel tuyệt đối, vừa tốn tham số gấp **5.59 lần** CNN vừa rất nhạy khi chữ số rời khỏi tâm ảnh (`val_shift4` sụp xuống chỉ còn `0.2796`).
- `cnn` cắt ảnh thành các ô cục bộ $3\times 3$ qua `F.unfold` rồi nhân **cùng một bộ kernel** cho mọi vị trí không gian (tầng conv đầu chỉ cần $8\times 1\times 3\times 3 + 8 = 80$ tham số, tầng conv hai cần $16\times 8\times 3\times 3 + 16 = 1,168$ tham số). Nhờ chia sẻ trọng số kết hợp `MaxPool2d(2)`, một nét cong hay cạnh thẳng xuất hiện ở bất kỳ đâu trên ảnh đều được phát hiện bởi cùng một bộ lọc (tính đồng biến dịch / translation equivariance), giúp CNN đạt `val_acc` cao hơn **+2.86 điểm phần trăm** (`98.09%` so với `95.23%`) và chịu dịch tốt hơn gấp đôi (`60.33%` so với `27.96%`).

---

## 2. Xáo pixel ở `seed 0` (`--permute`)

| Model | Config | `val_acc` ảnh gốc (`seed 0`) | `val_acc` ảnh xáo (`--permute`) | Chênh lệch (điểm phần trăm) | `test_acc` gốc → xáo |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 0.9482 (94.82%) | 0.9528 (95.28%) | +0.46 điểm % | 0.9552 → 0.9586 |
| `cnn` | `w8-flatten` | 0.9818 (98.18%) | 0.9456 (94.56%) | −3.62 điểm % | 0.9848 → 0.9492 |

**Ảnh hưởng của vị trí tương đối giữa các pixel:**
- Với `raw_mlp`, phép nhân ma trận $x W_1 + b_1$ bất biến với một phép hoán vị cố định $P$ trên các cột đầu vào vì $(x P) W_1 = x (P W_1)$ và khởi tạo chuẩn đẳng hướng của $W_1$ đối xứng theo hàng. MLP vốn không sử dụng quan hệ láng giềng 2D giữa các pixel nên việc xáo trộn vị trí không làm mất thông tin đối với nó (mức lệch `+0.46` điểm % nằm trong phương sai ngẫu nhiên giữa các seed `±0.41%`).
- Ngược lại, sức mạnh của `cnn` dựa trực tiếp vào giả định cấu trúc không gian cục bộ: các pixel nằm sát nhau trong ô $3\times 3$ tạo nên nét bút liên tục. Khi áp dụng hoán vị cố định `--permute`, mỗi ô $3\times 3$ và vùng gộp `MaxPool2d(2)` gom các pixel rời rạc từ khắp bức ảnh, phá huỷ hoàn toàn quan hệ lân cận 2D. Kết quả là lợi thế quy nạp của CNN biến mất, kéo `val_acc` tụt mạnh **3.62 điểm phần trăm** (`98.18%` xuống `94.56%`, thấp hơn cả MLP).

---

## 3. Thử nghiệm cải tiến ở `seed 0`

Mốc lọc trên tập validation ở `seed 0`: `cnn w8-flatten` đạt `val_acc = 0.9818`, do đó ngưỡng chấp nhận (giảm tối đa 0.5 điểm phần trăm) là **`val_acc >= 0.9768`**.

| Model | Config | Họ kiến trúc | `val_acc` | `val_shift4` | `params` | `p95_ms` | `train_s` | Qua ngưỡng `>= 0.9768` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `cnn` | `w8-flatten` (mốc) | CNN | 0.9818 | 0.6140 | 9,098 | 0.321 | 16.5 | Mốc so sánh |
| **`cnn`** | **`w8-flatten-aug2`** | **CNN** | **0.9802** | **0.9094** | **9,098** | **0.334** | **19.9** | **Đạt (Chọn — max `val_shift4`)** |
| `cnn` | `w16-flatten` | CNN | 0.9866 | 0.6860 | 20,490 | 0.582 | 38.8 | Đạt |
| `cnn` | `w8-flatten-bn` | CNN | 0.9816 | 0.6416 | 9,146 | 0.391 | 20.3 | Đạt |
| `gru` | `default` | Recurrence | 0.9714 | 0.5264 | 22,762 | 0.762 | 13.8 | Loại (`−1.04` điểm %) |
| `lstm` | `default` | Recurrence | 0.9698 | 0.4982 | 24,714 | 0.389 | 9.2 | Loại (`−1.20` điểm %) |
| `cnn` | `w8-gap` | CNN | 0.6614 | 0.6486 | 1,418 | 0.504 | 18.3 | Loại (`−32.04` điểm %) |

**So sánh kiến trúc khác (`lstm`, `gru`) với CNN gốc và sự đánh đổi:**
- `lstm` (`24,714` tham số) và `gru` (`22,762` tham số) đọc ảnh tuần tự từng hàng (28 bước × 28 pixel) rồi phân loại từ trạng thái ẩn ở hàng cuối cùng. Dù dùng nhiều hơn CNN **2.5–2.7 lần tham số**, cả hai đều có `val_acc` thấp hơn CNN gốc khoảng `1.04–1.20` điểm phần trăm (`0.9698` và `0.9714`, không đạt ngưỡng `0.9768`) và chịu dịch ngang kém hơn hẳn (`val_shift4` chỉ đạt `0.4982` và `0.5264` so với `0.6140`). Nguyên nhân là tầng chiếu đầu vào của mỗi bước thời gian ánh xạ trực tiếp vector 28 cột pixel mà không chia sẻ trọng số theo chiều ngang: khi ảnh dịch phải 4 pixel, toàn bộ chỉ số cột trượt đi 4 vị trí làm sai lệch đầu vào ở cả 28 bước, đồng thời việc nén cả bức ảnh qua một vector trạng thái ẩn cuối gây nghẽn thông tin không gian 2D. Đổi lại, nhờ kernel C++ tối ưu sẵn của PyTorch cho chuỗi ngắn 28 bước, `lstm` huấn luyện nhanh hơn CNN tự viết bằng `F.unfold` (`9.2 s` so với `16.5 s`), trong khi `gru` có độ trễ đơn mẫu cao nhất (`p95_ms = 0.762 ms`).
- Trong các biến thể CNN: `--width 16` nâng `val_acc` lên cao nhất (`0.9866`) nhưng chỉ cải thiện vừa phải `val_shift4` (`0.6860`) với cái giá gấp `2.25 lần` tham số, gấp `2.35 lần` thời gian train (`38.8 s`) và tăng `p95_ms` lên `0.582 ms`. `--head gap` đạt tính bất biến dịch rất mạnh (`val_shift4 = 0.6486` gần bằng `val_acc = 0.6614`) nhưng làm mất hoàn toàn bố cục vị trí tương đối giữa các vùng đặc trưng trên lưới $7\times 7$ khi mạng mới chỉ có 2 lớp tích chập nhỏ, khiến độ chính xác chung sụp xuống `66.14%`.

---

## 4. Cấu hình đề xuất, Đánh giá qua 3 seed và Rủi ro thực tế

- **Cấu hình đề xuất**: Model `cnn`, config `w8-flatten-aug2` (`python train.py --model cnn --augment 2`).
- **Lý do chọn (theo tập validation ở `seed 0`)**: Trong 3 cấu hình thử nghiệm vượt ngưỡng `val_acc >= 0.9768` (`w8-flatten-aug2`: `0.9802`, `w8-flatten-bn`: `0.9816`, `w16-flatten`: `0.9866`), `cnn w8-flatten-aug2` đạt **`val_shift4 = 0.9094`**, cao hơn CNN gốc `+29.54` điểm phần trăm và bỏ xa cấu hình đứng thứ hai (`w16-flatten`: `0.6860`) tới `+22.34` điểm phần trăm, trong khi giữ nguyên `9,098` tham số và không làm tăng chi phí tính toán lúc dự đoán (vì `random_shift` chỉ chạy lúc train).

**Kết quả chi tiết 3 seed của `cnn w8-flatten-aug2` và đối chiếu với CNN gốc (`cnn w8-flatten`):**

| Cấu hình / Seed | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` | `p50_ms` | `p95_ms` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn w8-flatten-aug2` (`seed 0`) | 0.9802 | 0.9094 | 0.9858 | 0.9769 | 0.9172 | 0.170 | 0.334 | 19.9 |
| `cnn w8-flatten-aug2` (`seed 1`) | 0.9790 | 0.8952 | 0.9842 | 0.9766 | 0.9057 | 0.171 | 0.281 | 17.0 |
| `cnn w8-flatten-aug2` (`seed 2`) | 0.9782 | 0.8986 | 0.9849 | 0.9783 | 0.9085 | 0.186 | 0.390 | 17.5 |
| **TB ± ĐLC: `cnn w8-flatten-aug2`** | **0.9791 ± 0.0010** | **0.9011 ± 0.0074** | **0.9850 ± 0.0008** | **0.9773 ± 0.0009** | **0.9105 ± 0.0060** | **0.176 ± 0.009** | **0.335 ± 0.055** | **18.1 ± 1.6** |
| **TB ± ĐLC: `cnn w8-flatten` (gốc)** | **0.9809 ± 0.0012** | **0.6033 ± 0.0140** | **0.9847 ± 0.0011** | **0.9529 ± 0.0066** | **0.6282 ± 0.0145** | **0.194 ± 0.002** | **0.322 ± 0.002** | **16.3 ± 0.2** |

Qua 3 seed, trên tập test độc lập, `cnn w8-flatten-aug2` giữ độ chính xác ảnh chuẩn tương đương CNN gốc (`98.50 ± 0.08%` so với `98.47 ± 0.11%`), tăng `shift2_acc` lên `97.73 ± 0.09%` (`+2.44` điểm %) và tăng vọt `shift4_acc` từ `62.82 ± 1.45%` lên **`91.05 ± 0.60%`** (**`+28.23` điểm phần trăm**, vượt xa phương sai giữa các seed) mà chỉ tốn thêm trung bình `1.8 s` huấn luyện và giữ nguyên độ trễ suy luận đơn ảnh `~0.33 ms`.

- **Một rủi ro thực tế còn lại khi triển khai**: `random_shift` với `max_px = 2` chỉ bảo vệ mô hình trước phép dịch tịnh tiến nhỏ trên nền đen đồng nhất chuẩn hoá (`BG = -0.4242`), trong khi đầu phân loại `flatten` vẫn gắn cứng vào toạ độ lưới $7\times 7$. Khi đưa vào ứng dụng thực tế (đọc chữ số từ ảnh chụp hoá đơn, biểu mẫu giấy qua camera), chữ số dễ gặp **lệch tâm lớn hơn ($\ge 4\text{–}8$ pixel hoặc chạm mép làm đứt nét — ngay ở mức dịch 4 pixel tỉ lệ lỗi `8.95%` vẫn cao gấp ~6 lần mức lỗi `1.50%` trên ảnh căn tâm), kèm xoay nghiêng, thay đổi tỉ lệ (scale), bóng đổ/nhiễu nền giấy hoặc đảo tương phản (mực tối trên giấy trắng thay vì nét trắng trên nền đen của MNIST)**, khiến mạng đưa ra dự đoán sai với xác suất softmax cao giả tạo. Cần kết hợp bước tiền xử lý tách nền — căn trọng tâm hộp bao (bounding-box centering) và ngưỡng từ chối dự đoán (confidence/out-of-distribution abstention) trước khi dùng trong sản xuất.
