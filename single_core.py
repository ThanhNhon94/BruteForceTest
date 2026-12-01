"""
single_core.py - Brute force MD5 chạy TUẦN TỰ trên 1 lõi CPU.

Đây là bản tham chiếu đơn giản nhất: duyệt lần lượt mọi tổ hợp bằng
itertools.product rồi so sánh mã băm. Toàn bộ công việc nằm trên một lõi.
"""

import itertools
import time

from common import CHARSET, PASSWORD_LENGTH, md5_hex, total_space


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH):
    """Tìm mật khẩu khớp với target_hash.

    Trả về (mật_khẩu_hoặc_None, số_lần_thử).
    """
    tried = 0
    for combo in itertools.product(charset, repeat=length):
        candidate = "".join(combo)
        tried += 1
        if md5_hex(candidate) == target_hash:
            return candidate, tried
    return None, tried


if __name__ == "__main__":
    # Chạy thử độc lập: python single_core.py
    from common import index_to_candidate

    N = total_space()
    password = index_to_candidate(N - 1)  # trường hợp xấu nhất: tổ hợp cuối cùng
    target = md5_hex(password)
    print(f"[1 core] Không gian: {N:,} | mục tiêu: {password} ({target})")

    t0 = time.perf_counter()
    found, tried = crack(target)
    dt = time.perf_counter() - t0

    print(f"[1 core] Tìm thấy: {found} sau {tried:,} lần thử trong {dt:.3f}s "
          f"(~{tried/dt/1e6:.2f} triệu hash/giây)")
