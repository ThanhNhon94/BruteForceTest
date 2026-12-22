"""
single_core.py - Brute force MD5 chạy TUẦN TỰ trên 1 lõi CPU.

Đây là bản tham chiếu đơn giản nhất: duyệt lần lượt mọi tổ hợp bằng
itertools.product rồi so sánh mã băm. Toàn bộ công việc nằm trên một lõi.
"""

import itertools
import time

from common import CHARSET, PASSWORD_LENGTH, md5_hex, total_space


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH, timings=None):
    """Tìm mật khẩu khớp với target_hash.

    timings : nếu truyền vào một dict, hàm sẽ điền thời gian đo được (xem
              common.print_breakdown). Ở bản 1 lõi, TOÀN BỘ vòng băm chính là
              phần "song song hóa được" (embarrassingly parallel) nhưng đang
              chạy dồn trên một lõi; chi phí điều phối gần như bằng 0.

    Trả về (mật_khẩu_hoặc_None, số_lần_thử).
    """
    tried = 0
    found = None
    # (Phần song song hóa được, nhưng ở đây chạy tuần tự trên 1 lõi)
    _t = time.perf_counter()
    for combo in itertools.product(charset, repeat=length):
        candidate = "".join(combo)
        tried += 1
        if md5_hex(candidate) == target_hash:
            found = candidate
            break
    t_search = time.perf_counter() - _t

    if timings is not None:
        timings["parallel"] = {"vòng băm (phần song song hóa được)": t_search}
        timings["serial"] = {}  # bản 1 lõi không có chi phí chia việc/điều phối
    return found, tried


if __name__ == "__main__":
    # Chạy thử độc lập: python single_core.py
    from common import index_to_candidate

    N = total_space()
    password = index_to_candidate(N - 1)  # trường hợp xấu nhất: tổ hợp cuối cùng
    target = md5_hex(password)
    print(f"[1 core] Không gian: {N:,} | mục tiêu: {password} ({target})")

    from common import print_breakdown

    timings = {}
    t0 = time.perf_counter()
    found, tried = crack(target, timings=timings)
    dt = time.perf_counter() - t0

    print(f"[1 core] Tìm thấy: {found} sau {tried:,} lần thử trong {dt:.3f}s "
          f"(~{tried/dt/1e6:.2f} triệu hash/giây)")
    print_breakdown("1 core", timings)
