"""
gpu.py - Brute force MD5 chạy SONG SONG HÀNG LOẠT trên GPU (NVIDIA CUDA + numba).

Mỗi luồng (thread) của GPU xử lý một tổ hợp mật khẩu: nó tự tính MD5 ngay trên
GPU rồi so sánh với mã băm mục tiêu. GPU có hàng nghìn nhân nên thử được rất
nhiều tổ hợp cùng lúc.

Hỗ trợ mật khẩu có ĐỘ DÀI BẤT KỲ (1 .. 55 ký tự ASCII):
  * Mật khẩu ngắn hơn 56 byte thì sau khi đệm (padding) vẫn nằm gọn trong
    1 block MD5 512-bit, nên kernel chỉ cần tính 1 block.
  * Cách đệm: các byte mật khẩu, tiếp theo byte 0x80, các byte 0, và 64 bit cuối
    ghi độ dài thông điệp tính bằng bit (length * 8).
  * Độ dài > 6 sẽ được CẢNH BÁO vì số tổ hợp tăng theo hàm mũ (36^7 ≈ 78 tỷ).

Không gian tìm kiếm được chạy theo từng ĐỢT (batch) thay vì một lần khổng lồ:
  * Tìm thấy mật khẩu ở đợt nào thì dừng ngay, không chạy các đợt sau.
  * Mỗi lần gọi kernel đủ ngắn để không bị driver ngắt (watchdog) và in được
    tiến độ khi chạy lâu.

Cần GPU NVIDIA + CUDA và gói `numba`. Nếu không có, benchmark.py sẽ tự bỏ qua.
Không có GPU? Chạy miễn phí trên Google Colab (Runtime -> Change runtime type -> GPU).
"""

import math
import sys
import time

import numpy as np

from common import CHARSET, PASSWORD_LENGTH, index_to_candidate, total_space

# Thử nạp numba.cuda; nếu môi trường không có thì đánh dấu GPU không khả dụng.
try:
    from numba import cuda, uint32
    GPU_AVAILABLE = cuda.is_available()
    _IMPORT_ERROR = None
except Exception as e:  # numba chưa cài hoặc không có driver CUDA
    GPU_AVAILABLE = False
    _IMPORT_ERROR = e

# ----------------------------------------------------------------------------
# Giới hạn độ dài
# ----------------------------------------------------------------------------
WARN_LENGTH = 6          # dài hơn mức này -> cảnh báo sẽ chạy rất lâu
MAX_LENGTH = 55          # 1 block MD5 chứa tối đa 55 byte dữ liệu
MAX_INDEX = 2 ** 63 - 1  # chỉ số tổ hợp phải vừa kiểu int64 trên GPU

# Số tổ hợp xử lý trong một lần gọi kernel (một đợt).
BATCH_SIZE = 1 << 26     # ≈ 67 triệu

# ----------------------------------------------------------------------------
# Hằng số MD5
# ----------------------------------------------------------------------------
# Bảng dịch bit s[i]
_S = np.array(
    [7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
     5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
     4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
     6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21],
    dtype=np.uint32,
)
# Bảng hằng K[i] = floor(2^32 * |sin(i+1)|)
_K = np.array(
    [int(abs(math.sin(i + 1)) * (2 ** 32)) & 0xFFFFFFFF for i in range(64)],
    dtype=np.uint32,
)


# ----------------------------------------------------------------------------
# Kiểm tra độ dài + cảnh báo
# ----------------------------------------------------------------------------
def length_warning(length, charset=CHARSET):
    """Trả về chuỗi cảnh báo nếu length > WARN_LENGTH, ngược lại trả về None."""
    if length <= WARN_LENGTH:
        return None
    n = total_space(charset, length)
    ratio = n / total_space(charset, PASSWORD_LENGTH)
    return (
        f"CẢNH BÁO: mật khẩu dài {length} ký tự (> {WARN_LENGTH}) sẽ mất RẤT NHIỀU "
        f"thời gian để thực thi!\n"
        f"  Không gian tìm kiếm: {len(charset)}^{length} = {n:,} tổ hợp, "
        f"gấp {ratio:,.0f} lần so với {PASSWORD_LENGTH} ký tự.\n"
        f"  Mỗi ký tự thêm vào làm thời gian tăng khoảng {len(charset)} lần."
    )


def check_length(length, charset=CHARSET):
    """Báo lỗi nếu độ dài không thể xử lý được."""
    if not 1 <= length <= MAX_LENGTH:
        raise ValueError(
            f"Độ dài mật khẩu phải từ 1 đến {MAX_LENGTH} ký tự (nhận {length}).")
    if total_space(charset, length) - 1 > MAX_INDEX:
        raise ValueError(
            f"Không gian {len(charset)}^{length} quá lớn (vượt quá 2^63 tổ hợp); "
            f"hãy giảm độ dài hoặc bộ ký tự.")


# ----------------------------------------------------------------------------
# Kernel CUDA
# ----------------------------------------------------------------------------
if GPU_AVAILABLE:

    @cuda.jit(device=True, inline=True)
    def _rotl(x, c):
        """Xoay trái 32-bit."""
        return (x << c) | (x >> (uint32(32) - c))

    @cuda.jit
    def _md5_kernel(charset, base, length, ta, tb, tc, td, K, S,
                    offset, count, result):
        """Mỗi luồng kiểm tra các chỉ số offset + i, với i trong [0, count)."""
        pos = cuda.grid(1)
        stride = cuda.gridsize(1)

        M = cuda.local.array(16, uint32)

        i = pos
        while i < count:
            # --- 1. Dựng block 512-bit (16 word) từ chỉ số ---
            for j in range(16):
                M[j] = uint32(0)

            # Giải mã chỉ số -> `length` ký tự, ký tự bên PHẢI thay đổi nhanh nhất
            # (cùng thứ tự với common.index_to_candidate). Byte thứ p của thông
            # điệp nằm ở word p // 4, dịch 8 * (p % 4) bit (MD5 dùng little-endian).
            idx = offset + i
            for k in range(length):
                ch = uint32(charset[idx % base])
                idx //= base
                p = length - 1 - k
                M[p >> 2] |= ch << uint32(8 * (p & 3))

            # Đệm: byte 0x80 ngay sau dữ liệu, độ dài (bit) ở word 14
            M[length >> 2] |= uint32(0x80) << uint32(8 * (length & 3))
            M[14] = uint32(length * 8)

            # --- 2. 64 vòng MD5 ---
            a = uint32(0x67452301)
            b = uint32(0xEFCDAB89)
            c = uint32(0x98BADCFE)
            d = uint32(0x10325476)

            for n in range(64):
                if n < 16:
                    f = (b & c) | (~b & d)
                    g = n
                elif n < 32:
                    f = (d & b) | (~d & c)
                    g = (5 * n + 1) % 16
                elif n < 48:
                    f = b ^ c ^ d
                    g = (3 * n + 5) % 16
                else:
                    f = c ^ (b | ~d)
                    g = (7 * n) % 16

                f = f + a + K[n] + M[g]
                a = d
                d = c
                c = b
                b = b + _rotl(f, S[n])

            a = a + uint32(0x67452301)
            b = b + uint32(0xEFCDAB89)
            c = c + uint32(0x98BADCFE)
            d = d + uint32(0x10325476)

            # --- 3. So sánh với mã băm mục tiêu ---
            if a == ta and b == tb and c == tc and d == td:
                result[0] = offset + i

            i += stride


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH,
          batch_size=BATCH_SIZE, verbose=False, warn=True, timings=None):
    """Tìm mật khẩu dài `length` ký tự khớp target_hash bằng GPU.

    batch_size : số tổ hợp mỗi lần gọi kernel.
    verbose    : in tiến độ sau mỗi đợt (hữu ích khi mật khẩu dài).
    warn       : in cảnh báo nếu length > WARN_LENGTH.
    timings    : nếu truyền vào một dict, hàm điền thời gian từng phần (xem
                 common.print_breakdown). Phần SONG SONG = thời gian kernel chạy
                 trên hàng nghìn nhân CUDA; phần TUẦN TỰ = chuẩn bị + copy dữ
                 liệu giữa host (CPU) và device (GPU).

    Trả về (mật_khẩu_hoặc_None, số_tổ_hợp_đã_thử).
    """
    if not GPU_AVAILABLE:
        raise RuntimeError(f"Không dùng được GPU CUDA: {_IMPORT_ERROR}")
    check_length(length, charset)
    if warn:
        msg = length_warning(length, charset)
        if msg:
            print(msg, file=sys.stderr)

    # --- (TUẦN TỰ) Chuẩn bị trên host + chép dữ liệu lên GPU (Host->Device) ---
    _t = time.perf_counter()
    digest = bytes.fromhex(target_hash)
    ta = int.from_bytes(digest[0:4], "little")
    tb = int.from_bytes(digest[4:8], "little")
    tc = int.from_bytes(digest[8:12], "little")
    td = int.from_bytes(digest[12:16], "little")

    cs = np.frombuffer(charset.encode("ascii"), dtype=np.uint8)
    N = total_space(charset, length)

    d_cs = cuda.to_device(cs)
    d_K = cuda.to_device(_K)
    d_S = cuda.to_device(_S)
    d_result = cuda.to_device(np.array([-1], dtype=np.int64))
    t_setup = time.perf_counter() - _t

    # Tích luỹ riêng thời gian 2 loại việc trong vòng lặp đợt (batch):
    t_kernel = 0.0  # (SONG SONG) kernel chạy trên GPU
    t_copy = 0.0    # (TUẦN TỰ)  chép kết quả về host (Device->Host) sau mỗi đợt

    threads_per_block = 256
    t0 = time.perf_counter()
    offset = 0
    found = None
    while offset < N:
        count = min(batch_size, N - offset)
        blocks = min(4096, (count + threads_per_block - 1) // threads_per_block)

        # (SONG SONG) phóng kernel + chờ GPU tính xong cả đợt
        _tk = time.perf_counter()
        _md5_kernel[blocks, threads_per_block](
            d_cs, np.int64(len(charset)), np.int64(length),
            np.uint32(ta), np.uint32(tb), np.uint32(tc), np.uint32(td),
            d_K, d_S, np.int64(offset), np.int64(count), d_result,
        )
        cuda.synchronize()
        t_kernel += time.perf_counter() - _tk
        offset += count

        # (TUẦN TỰ) đọc kết quả từ GPU về CPU
        _tc = time.perf_counter()
        idx = int(d_result.copy_to_host()[0])
        t_copy += time.perf_counter() - _tc

        if verbose:
            dt = time.perf_counter() - t0
            rate = offset / dt if dt > 0 else 0
            eta = (N - offset) / rate if rate > 0 else float("inf")
            print(f"  [GPU] {offset / N:6.1%}  {offset:,}/{N:,}  "
                  f"~{rate / 1e6:,.0f}M hash/s  còn ~{eta:,.0f}s", end="\r")
        if idx >= 0:  # đã tìm thấy -> dừng sớm
            found = index_to_candidate(idx, charset, length)
            break

    if verbose:
        print()

    tried = offset if found is not None else N
    if timings is not None:
        timings["parallel"] = {"kernel MD5 trên GPU": t_kernel}
        timings["serial"] = {
            "chuẩn bị + copy Host->Device": t_setup,
            "copy kết quả Device->Host": t_copy,
        }
    return found, tried


# ----------------------------------------------------------------------------
# Chạy độc lập
# ----------------------------------------------------------------------------
def _confirm(msg):
    """Hỏi người dùng có muốn tiếp tục không (mặc định: Không)."""
    print(msg)
    try:
        answer = input("Bạn vẫn muốn tiếp tục? (y/N): ").strip().lower()
    except EOFError:
        answer = ""
    return answer in ("y", "yes", "c", "co", "có")


if __name__ == "__main__":
    import argparse
    from common import md5_hex

    parser = argparse.ArgumentParser(description="Brute force MD5 trên GPU")
    parser.add_argument("--length", type=int, default=PASSWORD_LENGTH,
                        help=f"Độ dài mật khẩu (mặc định {PASSWORD_LENGTH})")
    parser.add_argument("--password", default=None,
                        help="Mật khẩu để tạo mã băm thử (mặc định: tổ hợp cuối - "
                             "trường hợp xấu nhất). Nếu có thì --length = len(password)")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Không hỏi lại khi độ dài > 6")
    args = parser.parse_args()

    length = len(args.password) if args.password else args.length
    try:
        check_length(length)
    except ValueError as e:
        print("Lỗi:", e)
        raise SystemExit(1)
    if args.password and any(ch not in CHARSET for ch in args.password):
        print(f"Lỗi: mật khẩu chỉ được dùng các ký tự trong CHARSET ({CHARSET!r})")
        raise SystemExit(1)

    warning = length_warning(length)
    if warning and not args.yes and not _confirm(warning):
        print("Đã huỷ.")
        raise SystemExit(0)

    if not GPU_AVAILABLE:
        print("GPU/CUDA không khả dụng trong môi trường này:", _IMPORT_ERROR)
        raise SystemExit(0)

    N = total_space(CHARSET, length)
    password = args.password or index_to_candidate(N - 1, CHARSET, length)
    target = md5_hex(password)
    print(f"[GPU] Độ dài: {length} | Không gian: {N:,} | mục tiêu: {password} ({target})")

    # Lần chạy đầu để biên dịch kernel (warm-up), dùng mật khẩu ngắn cho nhanh
    crack(md5_hex(CHARSET[0]), CHARSET, 1, warn=False)

    from common import print_breakdown

    timings = {}
    t0 = time.perf_counter()
    found, tried = crack(target, CHARSET, length, verbose=True, warn=False,
                         timings=timings)
    dt = time.perf_counter() - t0
    print(f"[GPU] Tìm thấy: {found} sau {tried:,} lần thử trong {dt:.3f}s "
          f"(~{tried / dt / 1e6:.1f} triệu hash/giây)")
    print_breakdown("GPU", timings)
