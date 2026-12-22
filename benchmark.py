"""
benchmark.py - Chạy cả 3 phiên bản brute force và vẽ đồ thị so sánh thời gian.

Cách chạy:
    python benchmark.py                # dùng cấu hình mặc định trong common.py
    python benchmark.py --no-gpu       # bỏ qua GPU

Để so sánh công bằng, mật khẩu mục tiêu được đặt là tổ hợp CUỐI CÙNG (trường hợp
xấu nhất), nên cả 3 phiên bản đều phải duyệt gần như toàn bộ không gian.

Kết quả: in ra bảng thời gian + lưu đồ thị 'benchmark_result.png'.
"""

import argparse
import multiprocessing as mp
import time

import matplotlib
matplotlib.use("Agg")  # không cần màn hình, chỉ lưu file ảnh
import matplotlib.pyplot as plt

import single_core
import multi_core
from common import (CHARSET, PASSWORD_LENGTH, index_to_candidate, make_target,
                   print_breakdown, split_times, total_space)


def _timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def run_benchmarks(use_gpu=True):
    charset, length = CHARSET, PASSWORD_LENGTH
    N = total_space(charset, length)
    password = index_to_candidate(N - 1, charset, length)  # trường hợp xấu nhất
    target = make_target(password)

    print("=" * 60)
    print(f"Không gian tìm kiếm : {N:,} tổ hợp ({len(charset)} ký tự ^ {length})")
    print(f"Mật khẩu mục tiêu   : {password}")
    print(f"MD5 mục tiêu        : {target}")
    print("=" * 60)

    results = {}  # tên -> (thời gian giây, mật khẩu tìm được, timings)

    # --- 1 lõi CPU ---
    timings = {}
    (found, tried), dt = _timed(single_core.crack, target, charset, length,
                                timings=timings)
    results["1 core\n(CPU)"] = (dt, found, timings)
    print(f"[1 core]      {dt:8.3f}s  -> {found}  (~{tried/dt/1e6:.2f}M hash/s)")
    print_breakdown("1 core", timings)

    # --- Nhiều lõi CPU ---
    ncpu = mp.cpu_count()
    timings = {}
    (found, tried), dt = _timed(multi_core.crack, target, charset, length,
                                timings=timings)
    results[f"{ncpu} core\n(CPU)"] = (dt, found, timings)
    print(f"[{ncpu} core]      {dt:8.3f}s  -> {found}  (~{tried/dt/1e6:.2f}M hash/s)")
    print_breakdown(f"{ncpu} core", timings)

    # --- GPU ---
    if use_gpu:
        try:
            import gpu
            if gpu.GPU_AVAILABLE:
                gpu.crack(target, charset, length)  # warm-up (biên dịch kernel)
                timings = {}
                (found, tried), dt = _timed(gpu.crack, target, charset, length,
                                            timings=timings)
                results["GPU\n(CUDA)"] = (dt, found, timings)
                print(f"[GPU]         {dt:8.3f}s  -> {found}  (~{tried/dt/1e6:.1f}M hash/s)")
                print_breakdown("GPU", timings)
            else:
                print(f"[GPU]         BỎ QUA - không có CUDA ({gpu._IMPORT_ERROR})")
        except Exception as e:
            print(f"[GPU]         BỎ QUA - lỗi: {e}")
    else:
        print("[GPU]         BỎ QUA (--no-gpu)")

    return results, N


def plot(results, N, outfile="benchmark_result.png"):
    labels = list(results.keys())
    times = [results[k][0] for k in labels]

    # Màu: CPU xanh dương, GPU cam để nổi bật
    colors = ["#4C78A8", "#4C78A8", "#F58518", "#F58518"][: len(labels)]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(labels, times, color=colors, width=0.6, zorder=3)

    base = times[0]  # thời gian 1 core làm mốc tính tăng tốc
    for bar, t in zip(bars, times):
        speedup = base / t if t > 0 else 0
        ax.annotate(f"{t:.3f}s\n({speedup:.1f}x)",
                    xy=(bar.get_x() + bar.get_width() / 2, t),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Thời gian xử lý (giây) — thấp hơn là nhanh hơn")
    ax.set_title(f"So sánh Brute Force MD5 (4 ký tự)\nKhông gian: {N:,} tổ hợp")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.margins(y=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(outfile, dpi=130)
    print(f"\nĐã lưu đồ thị: {outfile}")


def plot_breakdown(results, outfile="benchmark_breakdown.png"):
    """Cột chồng: mỗi phiên bản = phần SONG SONG + phần TUẦN TỰ.

    Cho thấy trực quan phần nào song song hóa được và chi phí tuần tự (overhead)
    còn lại — chính thứ giới hạn tăng tốc theo định luật Amdahl.
    """
    labels = list(results.keys())
    par = [split_times(results[k][2])[0] for k in labels]   # song song
    ser = [split_times(results[k][2])[1] for k in labels]   # tuần tự

    fig, ax = plt.subplots(figsize=(8, 5.5))
    b1 = ax.bar(labels, par, width=0.6, color="#54A24B", zorder=3,
                label="Phần song song được")
    b2 = ax.bar(labels, ser, width=0.6, bottom=par, color="#E45756", zorder=3,
                label="Phần tuần tự (không song song)")

    for i, k in enumerate(labels):
        total = par[i] + ser[i]
        if total <= 0:
            continue
        # Ghi % tuần tự lên đầu cột (fraction serial càng lớn, speedup càng kém)
        ax.annotate(f"tuần tự {100*ser[i]/total:.1f}%",
                    xy=(i, total), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Thời gian (giây)")
    ax.set_title("Phân rã thời gian: phần song song được vs phần tuần tự", pad=16)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.margins(y=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(outfile, dpi=130)
    print(f"Đã lưu đồ thị phân rã: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark brute force MD5")
    parser.add_argument("--no-gpu", action="store_true", help="Bỏ qua phiên bản GPU")
    parser.add_argument("--out", default="benchmark_result.png", help="Tên file đồ thị")
    args = parser.parse_args()

    results, N = run_benchmarks(use_gpu=not args.no_gpu)
    plot(results, N, outfile=args.out)
    plot_breakdown(results)


if __name__ == "__main__":
    main()
