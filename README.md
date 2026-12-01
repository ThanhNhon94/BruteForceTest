# BruteForceTest — So sánh Brute Force MD5: 1 core vs đa nhân vs GPU

Dự án minh hoạ thuật toán **brute force** (vét cạn) để dò lại một mật khẩu **4 ký tự**
từ mã băm **MD5** của nó, cài đặt theo **3 phiên bản** và **so sánh thời gian xử lý**
bằng một đồ thị.

| Phiên bản | File | Cách song song hoá |
|-----------|------|--------------------|
| 1 lõi CPU (tuần tự) | `single_core.py` | Không — duyệt lần lượt |
| Nhiều lõi CPU | `multi_core.py` | `multiprocessing`, chia theo ký tự đầu |
| GPU (NVIDIA CUDA) | `gpu.py` | `numba.cuda`, mỗi luồng một tổ hợp |

## Ý tưởng

Hệ thống thường lưu **mã băm** của mật khẩu chứ không lưu mật khẩu gốc. Brute force
nghĩa là thử lần lượt mọi tổ hợp ký tự, tính mã băm của từng tổ hợp rồi so với mã băm
mục tiêu. Với mật khẩu 4 ký tự và bộ ký tự 36 (chữ thường + số), không gian là
`36^4 = 1.679.616` tổ hợp.

Công việc này **song song hoá rất tốt**: mỗi tổ hợp độc lập nhau, nên chia cho nhiều
lõi CPU hoặc hàng nghìn nhân GPU đều được — đó chính là điều đồ thị muốn cho thấy.

> Điểm tinh tế: phần GPU tự cài đặt MD5 cho thông điệp đúng **4 byte** (1 block 512-bit,
> phần đệm cố định) nên kernel gọn và nhanh. Phần toán này đã được đối chiếu **khớp
> 100% với `hashlib`** của Python.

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
multi_core.py    # brute force đa nhân (multiprocessing)
gpu.py           # brute force GPU (numba CUDA, MD5 1-block)
benchmark.py     # chạy cả 3 + vẽ đồ thị so sánh
requirements.txt
```

## Ghi chú học thuật

Đây là bài tập minh hoạ về **tính toán song song** và **độ phức tạp hàm mũ** của brute
force, chỉ dùng để học trên mã băm do chính mình tạo ra. Trong thực tế, mật khẩu nên
**dài** và hệ thống nên băm bằng thuật toán **chậm có salt** (bcrypt, scrypt, Argon2)
thay vì MD5 để chống lại chính kiểu tấn công này.
