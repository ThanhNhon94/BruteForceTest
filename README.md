# BruteForceTest — So sánh Brute Force MD5: 1 core vs đa nhân vs GPU

Dự án minh hoạ thuật toán **brute force** (vét cạn) để dò lại một mật khẩu **4 ký tự**
từ mã băm **MD5** của nó, cài đặt theo **3 phiên bản** và **so sánh thời gian xử lý**
bằng một đồ thị.

| Phiên bản | File | Cách song song hoá |
|-----------|------|--------------------|
| 1 lõi CPU (tuần tự) | `single_core.py` | Không — duyệt lần lượt |
| Nhiều lõi CPU | `multi_core.py` | `multiprocessing`, chia theo tiền tố 2 ký tự (1.296 việc), gom lô |
| GPU (NVIDIA CUDA) | `gpu.py` | `numba.cuda`, mỗi luồng một tổ hợp, độ dài bất kỳ |

## Ý tưởng

Hệ thống thường lưu **mã băm** của mật khẩu chứ không lưu mật khẩu gốc. Brute force
nghĩa là thử lần lượt mọi tổ hợp ký tự, tính mã băm của từng tổ hợp rồi so với mã băm
mục tiêu. Với mật khẩu 4 ký tự và bộ ký tự 36 (chữ thường + số), không gian là
`36^4 = 1.679.616` tổ hợp.

Công việc này **song song hoá rất tốt**: mỗi tổ hợp độc lập nhau, nên chia cho nhiều
lõi CPU hoặc hàng nghìn nhân GPU đều được — đó chính là điều đồ thị muốn cho thấy.

> Điểm tinh tế: phần GPU tự cài đặt MD5 ngay trong kernel. Mật khẩu dài tới **55 ký tự**
> vẫn nằm gọn trong **1 block 512-bit** sau khi đệm, nên kernel chỉ cần tính 1 block.
> Phần toán này đã được đối chiếu **khớp 100% với `hashlib`** của Python với mọi độ
> dài từ 1 đến 55.

## Cài đặt

```bash
pip install -r requirements.txt
```

- Hai bản CPU chỉ cần `numpy` + `matplotlib` (đã đủ để chạy benchmark).
- Bản GPU cần thêm `numba` và một **GPU NVIDIA + CUDA**. Không có GPU thì benchmark
  tự bỏ qua bản GPU.

## Chạy

```bash
# Chạy cả 3 bản (bản GPU tự bỏ qua nếu không có CUDA) và vẽ đồ thị
python benchmark.py

# Bỏ qua GPU
python benchmark.py --no-gpu

# Chạy thử từng bản riêng lẻ
python single_core.py
python multi_core.py
python gpu.py
```

Kết quả in ra bảng thời gian và lưu đồ thị **`benchmark_result.png`**.

## GPU với mật khẩu độ dài bất kỳ

`gpu.py` không còn cố định 4 ký tự mà nhận độ dài từ **1 đến 55**:

```bash
python gpu.py                       # mặc định 4 ký tự (trường hợp xấu nhất)
python gpu.py --length 6            # mật khẩu 6 ký tự
python gpu.py --password abc12      # tự chọn mật khẩu để thử (độ dài = 5)
python gpu.py --length 7 --yes      # bỏ qua câu hỏi xác nhận
```

Khi độ dài **lớn hơn 6**, chương trình **cảnh báo** và hỏi lại trước khi chạy, vì mỗi
ký tự thêm vào làm thời gian tăng khoảng 36 lần:

```
CẢNH BÁO: mật khẩu dài 7 ký tự (> 6) sẽ mất RẤT NHIỀU thời gian để thực thi!
  Không gian tìm kiếm: 36^7 = 78,364,164,096 tổ hợp, gấp 46,656 lần so với 4 ký tự.
  Mỗi ký tự thêm vào làm thời gian tăng khoảng 36 lần.
Bạn vẫn muốn tiếp tục? (y/N):
```

| Độ dài | Số tổ hợp (36 ký tự) | Gấp bao nhiêu lần 4 ký tự |
|--------|----------------------|---------------------------|
| 4 | 1.679.616 | 1 |
| 5 | 60.466.176 | 36 |
| 6 | 2.176.782.336 | 1.296 |
| 7 | 78.364.164.096 | 46.656 |
| 8 | 2.821.109.907.456 | 1.679.616 |

Cách hoạt động:

- Mỗi luồng GPU giải mã chỉ số thành `length` ký tự, xếp từng byte vào block 512-bit
  (little-endian), thêm byte đệm `0x80` và ghi độ dài `length × 8` bit vào word 14.
- Không gian được chạy theo **từng đợt** khoảng 67 triệu tổ hợp. Tìm thấy ở đợt nào thì
  **dừng ngay** ở đợt đó, và mỗi đợt in **tiến độ + thời gian còn lại** ước tính.
- Giới hạn: tối đa 55 ký tự (1 block MD5), và tổng số tổ hợp phải nhỏ hơn 2^63
  (với 36 ký tự thì tối đa 12 ký tự).

Khi gọi từ code, `gpu.crack(target, charset, length)` in cảnh báo ra stderr nếu
`length > 6` nhưng không hỏi lại, để không chặn các script như `benchmark.py`.

## Đo Speedup & Efficiency theo số CPU

`scaling.py` chạy bản đa nhân với số tiến trình **p = 1, 2, 4, …** (tới số lõi của
máy) và vẽ hai đồ thị: **Speedup** và **Efficiency** theo số CPU.

```bash
python scaling.py                          # p = 1, 2, 4, ... tới số lõi máy
python scaling.py --workers 1 2 3 4 6 8    # tự chọn danh sách p
python scaling.py --repeat 5               # đo 5 vòng, lấy lần nhanh nhất
python scaling.py --split 2                # chỉ đo cách chia 2 ký tự
```

Kết quả: bảng in ra màn hình, file số liệu **`scaling_result.csv`** và đồ thị
**`scaling_result.png`**.

### Công thức

| Đại lượng | Công thức | Ý nghĩa |
|-----------|-----------|---------|
| Speedup | `S(p) = T_tuần_tự / T(p)` | Nhanh gấp bao nhiêu lần bản 1 lõi |
| Efficiency | `E(p) = S(p) / p` | Mỗi CPU được tận dụng bao nhiêu % (100% là lý tưởng) |
| Karp–Flatt | `e(p) = (1/S − 1/p) / (1 − 1/p)` | Tỉ lệ tuần tự đo được; tăng theo p nghĩa là overhead đang lớn dần |

`T_tuần_tự` là thời gian của `single_core.py`, nên efficiency phản ánh cả chi phí
của `multiprocessing` (tạo tiến trình, gửi việc, nhận kết quả).

Để số đo ổn định, mỗi vòng đo chạy **xen kẽ** mọi cấu hình (kể cả bản tuần tự), và
mỗi cấu hình lấy **lần nhanh nhất**. Nhờ vậy nhiễu từ máy (chương trình khác đang
chạy) ảnh hưởng đều lên mọi cấu hình.

### So sánh 2 cách chia việc (cân bằng tải)

Mặc định `scaling.py` đo cả hai cách chia không gian tìm kiếm:

- **Chia theo 1 ký tự đầu → 36 việc lớn.** Khi số lõi không chia hết 36 (ví dụ 8
  lõi: 36/8 = 4,5) thì ở vòng cuối một số lõi phải ngồi chờ, gọi là **mất cân bằng
  tải**, nên efficiency giảm.
- **Chia theo 2 ký tự đầu → 1.296 việc nhỏ** (mặc định mới của `multi_core.py`).
  Lõi nào rảnh thì lấy việc tiếp ngay, nên tải đều hơn. Các việc được **gom lô**
  (`chunksize` ≈ số việc / (4 × số lõi)) để không tốn quá nhiều chi phí gửi/nhận
  giữa các tiến trình.

### Đồ thị mẫu

Chạy `python scaling.py --workers 1 2 3 4 --repeat 5` trên máy **2 lõi** (số liệu
trong `sample_scaling.csv`):

![Speedup và Efficiency theo số CPU](sample_scaling.png)

| p | Chia 1 ký tự: E(p) | Chia 2 ký tự: E(p) |
|---|---------------------|---------------------|
| 1 | 101% | 102% |
| 2 | 91% | 95% |
| 3 | 64% | 66% |
| 4 | 46% | 48% |

Nhận xét:

- Trong phạm vi số lõi thật (p ≤ 2), efficiency **trên 90%**. Đây là bài toán
  *embarrassingly parallel*: các tổ hợp độc lập, gần như không cần giao tiếp.
- Cách chia 2 ký tự cho efficiency cao hơn nhờ tải đều hơn.
- Khi **p vượt số lõi thật** (p = 3, 4), speedup không tăng thêm (đứng ở khoảng 2)
  nên efficiency rơi xuống khoảng 2/p. Thêm tiến trình không có nghĩa là thêm CPU.
- Các giá trị E(1) hơi trên 100% là sai số đo, vì bản 1 tiến trình và bản tuần
  tự chạy gần như cùng một đoạn code.

Muốn đồ thị đẹp hơn (nhiều điểm hơn), hãy chạy trên máy có **8–16 lõi** hoặc tăng
bộ ký tự lên 62 (xem mục dưới) để mỗi lần chạy lâu hơn, giảm tỉ lệ overhead.

## Đồ thị mẫu

`sample_result.png` là kết quả chạy thử trên máy **2 nhân, không GPU** (bản GPU bị bỏ qua):

![Đồ thị mẫu](sample_result.png)

Để có đồ thị **đủ 3 cột** (gồm cả GPU), hãy chạy `python benchmark.py` trên máy có GPU
NVIDIA. Không có sẵn GPU? Dùng **Google Colab** miễn phí:
*Runtime → Change runtime type → GPU*, rồi upload các file và chạy `benchmark.py`.

## Mẹo để thấy rõ khác biệt

Không gian 36^4 khá nhỏ nên GPU có thể xong gần như tức thì. Muốn thấy GPU bỏ xa CPU,
hãy mở `common.py` và tăng bộ ký tự, ví dụ:

```python
CHARSET = string.ascii_letters + string.digits   # 62 ký tự -> 62^4 ≈ 14,8 triệu
```

## Cấu trúc

```
common.py        # bộ ký tự, ánh xạ chỉ số -> chuỗi, hàm MD5 dùng chung
single_core.py   # brute force 1 lõi
multi_core.py    # brute force đa nhân (multiprocessing, chia việc + gom lô)
gpu.py           # brute force GPU (numba CUDA), mật khẩu độ dài 1..55
benchmark.py     # chạy cả 3 + vẽ đồ thị so sánh thời gian
scaling.py       # đo Speedup / Efficiency theo số CPU + vẽ đồ thị
requirements.txt
```

## Ghi chú học thuật

Đây là bài tập minh hoạ về **tính toán song song** và **độ phức tạp hàm mũ** của brute
force, chỉ dùng để học trên mã băm do chính mình tạo ra. Trong thực tế, mật khẩu nên
**dài** và hệ thống nên băm bằng thuật toán **chậm có salt** (bcrypt, scrypt, Argon2)
thay vì MD5 để chống lại chính kiểu tấn công này.
