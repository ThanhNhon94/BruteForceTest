"""
multi_core.py - Brute force MD5 chạy SONG SONG trên nhiều lõi CPU.

Ý tưởng: chia không gian tìm kiếm theo ký tự đầu tiên. Mỗi "công việc" ứng với
một tiền tố (prefix) 1 ký tự và phải vét cạn (length-1) ký tự còn lại. Pool tiến
trình của multiprocessing phân phối các công việc này cho các lõi CPU.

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


def crack(target_hash, charset=CHARSET, length=PASSWORD_LENGTH, workers=None):
    """Tìm mật khẩu khớp target_hash bằng nhiều tiến trình.

    Trả về (mật_khẩu_hoặc_None, số_lần_thử_ước_lượng).
    """
    workers = workers or mp.cpu_count()
    # Mỗi ký tự đầu là một công việc độc lập -> len(charset) công việc.
    tasks = [(p, target_hash, charset, length) for p in charset]

    with mp.Pool(processes=workers) as pool:
        for result in pool.imap_unordered(_worker, tasks):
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
