"""
gpu.py - Brute force MD5 chạy SONG SONG HÀNG LOẠT trên GPU (NVIDIA CUDA + numba).

Mỗi luồng (thread) của GPU xử lý một tổ hợp mật khẩu: nó tự tính MD5 ngay trên
GPU rồi so sánh với mã băm mục tiêu. GPU có hàng nghìn nhân nên thử được rất
nhiều tổ hợp cùng lúc.

Lưu ý quan trọng:
  * Phiên bản này cài đặt MD5 cho đúng thông điệp 4 BYTE (mật khẩu 4 ký tự ASCII).
    Khi đó thông điệp chỉ gồm 1 block 512-bit với phần đệm cố định, nên kernel rất
    gọn và nhanh. Phần toán MD5 đã được đối chiếu khớp 100% với hashlib.
  * Cần GPU NVIDIA + CUDA và gói `numba`. Nếu không có, benchmark.py sẽ tự bỏ qua.
    Không có GPU? Chạy miễn phí trên Google Colab (Runtime -> Change runtime type -> GPU).
"""

import math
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


if GPU_AVAILABLE:

    @cuda.jit(device=True, inline=True)
    def _rotl(x, c):
        """Xoay trái 32-bit."""
        return (x << c) | (x >> (uint32(32) - c))

    @cuda.jit
    def _md5_kernel(charset, base, ta, tb, tc, td, K, S, total, result):
        """Mỗi luồng duyệt một dải chỉ số (grid-stride) và kiểm tra MD5."""
        pos = cuda.grid(1)
        stride = cuda.gridsize(1)

        M = cuda.local.array(16, uint32)

        i = pos
        while i < total:
            # Giải mã chỉ số -> 4 ký tự (ký tự phải thay đổi nhanh nhất)
            idx = i
            i3 = idx % base
            idx //= base
            i2 = idx % base
            idx //= base
            i1 = idx % base
            idx //= base
            i0 = idx % base

            c0 = uint32(charset[i0])
            c1 = uint32(charset[i1])
            c2 = uint32(charset[i2])
            c3 = uint32(charset[i3])

            for j in range(16):
                M[j] = uint32(0)
            # 4 byte dữ liệu + đệm 0x80 + độ dài 32 bit (ở vị trí word 14)
            M[0] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
            M[1] = uint32(0x80)
            M[14] = uint32(32)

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

            if a == ta and b == tb and c == tc and d == td:
                result[0] = i

            i += stride


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH):
    """Tìm mật khẩu khớp target_hash bằng GPU.

    Trả về (mật_khẩu_hoặc_None, tổng_số_tổ_hợp).
    """
    if not GPU_AVAILABLE:
        raise RuntimeError(f"Không dùng được GPU CUDA: {_IMPORT_ERROR}")
    if length != 4:
        raise ValueError("Kernel GPU chỉ hỗ trợ mật khẩu đúng 4 ký tự.")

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

    threads_per_block = 256
    blocks = min(4096, (N + threads_per_block - 1) // threads_per_block)

    _md5_kernel[blocks, threads_per_block](
        d_cs, np.uint64(len(charset)),
        np.uint32(ta), np.uint32(tb), np.uint32(tc), np.uint32(td),
        d_K, d_S, np.uint64(N), d_result,
    )
    cuda.synchronize()

    idx = int(d_result.copy_to_host()[0])
    if idx < 0:
        return None, N
    return index_to_candidate(idx, charset, length), N


if __name__ == "__main__":
    import time
    from common import md5_hex

    if not GPU_AVAILABLE:
        print("GPU/CUDA không khả dụng trong môi trường này:", _IMPORT_ERROR)
        raise SystemExit(0)

    N = total_space()
    password = index_to_candidate(N - 1)
    target = md5_hex(password)
    print(f"[GPU] Không gian: {N:,} | mục tiêu: {password} ({target})")

    crack(target)  # lần chạy đầu để biên dịch kernel (warm-up)
    t0 = time.perf_counter()
    found, tried = crack(target)
    dt = time.perf_counter() - t0
    print(f"[GPU] Tìm thấy: {found} trong {dt:.3f}s "
          f"(~{tried/dt/1e6:.1f} triệu hash/giây)")
