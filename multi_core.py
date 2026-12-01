"""
multi_core.py - Brute force MD5 chạy SONG SONG trên nhiều lõi CPU.

Ý tưởng: chia không gian tìm kiếm theo tiền tố (prefix). Mỗi "công việc" ứng với
một tiền tố dài `prefix_len` ký tự và phải vét cạn các ký tự còn lại. Pool tiến
trình của multiprocessing phân phối các công việc này cho các lõi CPU.
Mặc định prefix_len = 2 (1.296 việc nhỏ) để cân bằng tải tốt khi có nhiều lõi.

Vì các tiến trình không chia sẻ bộ nhớ nên đây là song song thật sự, vượt qua
giới hạn GIL của Python.
"""

import multiprocessing as mp
import itertools
import time

from common import CHARSET, PASSWORD_LENGTH, md5_hex, total_space


def _worker(args):
    """Vét cạn mọi tổ hợp bắt đầu bằng prefix. Trả về mật khẩu nếu tìm thấy."""
    prefix, target_hash, charset, length = args
    for combo in itertools.product(charset, repeat=length - len(prefix)):
        candidate = prefix + "".join(combo)
        if md5_hex(candidate) == target_hash:
            return candidate
    return None


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH, workers=None,
          prefix_len=2):
    """Tìm mật khẩu khớp target_hash bằng nhiều tiến trình.

    workers    : số tiến trình (mặc định = số lõi CPU).
    prefix_len : độ dài tiền tố dùng để chia việc.
        - 1 -> len(charset) công việc (36 việc với bộ 36 ký tự). Việc "to", dễ
          bị MẤT CÂN BẰNG TẢI khi số lõi không chia hết 36 (vd 8 lõi: 36/8 = 4,5
          nên vòng cuối chỉ 4/8 lõi làm việc -> efficiency tối đa 90%).
        - 2 -> len(charset)^2 công việc (1.296 việc). Việc "nhỏ", các lõi rảnh
          lấy việc tiếp ngay nên tải đều hơn, efficiency cao hơn khi nhiều lõi.

    Trả về (mật_khẩu_hoặc_None, số_lần_thử_ước_lượng).
    """
    workers = workers or mp.cpu_count()
    prefix_len = max(1, min(prefix_len, length))
    # Mỗi tiền tố là một công việc độc lập -> len(charset)^prefix_len công việc.
    tasks = [("".join(p), target_hash, charset, length)
             for p in itertools.product(charset, repeat=prefix_len)]

    # Gom việc thành lô (chunk) để giảm chi phí gửi/nhận giữa các tiến trình (IPC),
    # nhưng vẫn đủ nhiều lô (~4 lô/lõi) để lõi nào rảnh thì lấy lô tiếp -> tải đều.
    chunksize = max(1, len(tasks) // (workers * 4))

    with mp.Pool(processes=workers) as pool:
        for result in pool.imap_unordered(_worker, tasks, chunksize=chunksize):
            if result is not None:
                pool.terminate()  # dừng sớm khi đã tìm ra
                return result, total_space(charset, length)
    return None, total_space(charset, length)


if __name__ == "__main__":
    from common import index_to_candidate

    N = total_space()
    password = index_to_candidate(N - 1)
    target = md5_hex(password)
    print(f"[{mp.cpu_count()} core] Không gian: {N:,} | mục tiêu: {password} ({target})")

    t0 = time.perf_counter()
    found, tried = crack(target)
    dt = time.perf_counter() - t0

    print(f"[{mp.cpu_count()} core] Tìm thấy: {found} trong {dt:.3f}s "
          f"(~{tried/dt/1e6:.2f} triệu hash/giây)")
