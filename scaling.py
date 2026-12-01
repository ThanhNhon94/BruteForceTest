"""
scaling.py - Đo khả năng mở rộng (scalability) của bản đa nhân theo SỐ CPU.

Chạy multi_core.crack với số tiến trình p = 1, 2, 4, ... rồi tính:

    Speedup     S(p) = T_tuần_tự / T(p)
    Efficiency  E(p) = S(p) / p            (1.0 = 100% là lý tưởng)
    Karp-Flatt  e(p) = (1/S - 1/p) / (1 - 1/p)
                -> "tỉ lệ tuần tự đo được"; e tăng theo p nghĩa là overhead
                   (tạo tiến trình, chia việc, đồng bộ) đang lớn dần.

T_tuần_tự là thời gian của single_core.py (thuật toán tuần tự tốt nhất), nên
efficiency phản ánh cả overhead của multiprocessing.

Mặc định so sánh 2 cách chia việc để thấy ảnh hưởng của CÂN BẰNG TẢI:
    prefix_len = 1  ->  36 việc lớn
    prefix_len = 2  ->  1.296 việc nhỏ

Cách chạy:
    python scaling.py                          # p = 1, 2, 4, ... tới số lõi máy
    python scaling.py --workers 1 2 3 4 6 8    # tự chọn danh sách p
    python scaling.py --repeat 5               # lặp 5 lần, lấy lần nhanh nhất
    python scaling.py --split 2                # chỉ đo cách chia 2 ký tự

Kết quả: bảng in ra màn hình, file 'scaling_result.csv' và đồ thị
'scaling_result.png' (Speedup và Efficiency theo số CPU).
"""

import argparse
import csv
import multiprocessing as mp
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import multi_core
import single_core
from common import CHARSET, PASSWORD_LENGTH, index_to_candidate, make_target, total_space

COLORS = {1: "#4C78A8", 2: "#F58518", 3: "#54A24B", 4: "#B279A2"}


def default_workers():
    """1, 2, 4, 8, ... tới số lõi logic của máy (luôn gồm chính số lõi đó)."""
    ncpu = mp.cpu_count()
    ps, p = [], 1
    while p < ncpu:
        ps.append(p)
        p *= 2
    ps.append(ncpu)
    return ps


def best_times(configs, repeat):
    """Đo thời gian NHANH NHẤT của từng cấu hình, chạy XEN KẼ (round-robin).

    configs: dict  tên -> hàm không đối số, trả về mật khẩu tìm được.

    - Lấy min (thay vì trung bình): các lần chậm hơn thường do nhiễu bên ngoài
      (tiến trình khác, hệ điều hành), không phải do thuật toán.
    - Chạy xen kẽ: mỗi vòng chạy lần lượt MỌI cấu hình (kể cả bản tuần tự), nên
      nếu máy bị nhiễu trong một lúc thì mọi cấu hình đều chịu như nhau, tránh
      trường hợp mốc tuần tự bị đo lúc máy bận làm efficiency vọt trên 100%.
    """
    best = {name: float("inf") for name in configs}
    found = {}
    for r in range(repeat):
        print(f"  vòng đo {r + 1}/{repeat}...", end="\r", flush=True)
        for name, fn in configs.items():
            t0 = time.perf_counter()
            found[name] = fn()
            best[name] = min(best[name], time.perf_counter() - t0)
    print(" " * 40, end="\r")
    return best, found


def karp_flatt(speedup, p):
    if p <= 1:
        return None
    return (1 / speedup - 1 / p) / (1 - 1 / p)


def run(workers, splits, repeat):
    charset, length = CHARSET, PASSWORD_LENGTH
    N = total_space(charset, length)
    password = index_to_candidate(N - 1, charset, length)  # trường hợp xấu nhất
    target = make_target(password)

    print("=" * 72)
    print(f"Không gian: {N:,} tổ hợp | mục tiêu: {password} | lõi logic: {mp.cpu_count()}")
    print(f"Đo xen kẽ {repeat} vòng, mỗi cấu hình lấy lần nhanh nhất")
    print("=" * 72)

    configs = {"seq": lambda: single_core.crack(target, charset, length)[0]}
    for split in splits:
        for p in workers:
            configs[(split, p)] = (
                lambda split=split, p=p: multi_core.crack(
                    target, charset, length, workers=p, prefix_len=split)[0])

    times, found = best_times(configs, repeat)
    for name, pw in found.items():
        assert pw == password, f"Cấu hình {name} tìm sai mật khẩu!"

    t_seq = times["seq"]
    print(f"Tuần tự (single_core): {t_seq:.3f}s\n")

    rows = []
    for split in splits:
        n_tasks = len(charset) ** split
        print(f"--- Chia theo tiền tố {split} ký tự ({n_tasks:,} việc) ---")
        print(f"{'p':>4} {'T(p) s':>9} {'Speedup':>9} {'Efficiency':>11} {'Karp-Flatt':>11}")
        for p in workers:
            t = times[(split, p)]
            s = t_seq / t
            e = s / p
            kf = karp_flatt(s, p)
            rows.append(dict(split=split, tasks=n_tasks, p=p, time=t,
                             speedup=s, efficiency=e, karp_flatt=kf))
            kf_txt = f"{kf:11.3f}" if kf is not None else f"{'-':>11}"
            print(f"{p:>4} {t:9.3f} {s:9.2f} {e:10.1%} {kf_txt}")
        print()
    return rows, t_seq, N


def save_csv(rows, t_seq, outfile):
    with open(outfile, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prefix_len", "so_viec", "so_cpu", "thoi_gian_s",
                    "t_tuan_tu_s", "speedup", "efficiency", "karp_flatt"])
        for r in rows:
            w.writerow([r["split"], r["tasks"], r["p"], f"{r['time']:.4f}",
                        f"{t_seq:.4f}", f"{r['speedup']:.4f}", f"{r['efficiency']:.4f}",
                        "" if r["karp_flatt"] is None else f"{r['karp_flatt']:.4f}"])
    print(f"Đã lưu số liệu: {outfile}")


def plot(rows, t_seq, N, outfile):
    ps = sorted({r["p"] for r in rows})
    splits = sorted({r["split"] for r in rows})
    ncpu = mp.cpu_count()

    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(12, 5.2))

    # --- Speedup ---
    ax_s.plot(ps, ps, "--", color="gray", label="Lý tưởng (S = p)", zorder=2)
    # --- Efficiency ---
    ax_e.axhline(1.0, linestyle="--", color="gray", label="Lý tưởng (E = 100%)", zorder=2)

    for split in splits:
        rs = sorted((r for r in rows if r["split"] == split), key=lambda r: r["p"])
        x = [r["p"] for r in rs]
        color = COLORS.get(split, None)
        label = f"Chia {split} ký tự ({rs[0]['tasks']:,} việc)"
        ax_s.plot(x, [r["speedup"] for r in rs], "o-", color=color, label=label, zorder=3)
        ax_e.plot(x, [r["efficiency"] for r in rs], "o-", color=color, label=label, zorder=3)
        # Nhãn %: điểm cao nhất tại mỗi p ghi phía trên, các điểm còn lại ghi phía dưới
        for r in rs:
            best = max(q["efficiency"] for q in rows if q["p"] == r["p"])
            dy, va = (8, "bottom") if r["efficiency"] >= best else (-9, "top")
            ax_e.annotate(f"{r['efficiency']:.0%}", (r["p"], r["efficiency"]),
                          xytext=(0, dy), textcoords="offset points",
                          ha="center", va=va, fontsize=8, color=color)

    for ax in (ax_s, ax_e):
        ax.axvline(ncpu, color="#E45756", linestyle=":", alpha=0.8,
                   label=f"Số lõi logic của máy ({ncpu})")
        ax.set_xlabel("Số CPU / số tiến trình (p)")
        ax.set_xticks(ps)
        ax.grid(linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, loc="best")

    ax_s.set_ylabel("Speedup S(p) = T_tuần_tự / T(p)")
    ax_s.set_title("Speedup theo số CPU")
    ax_e.set_ylabel("Efficiency E(p) = S(p) / p")
    ax_e.set_title("Efficiency theo số CPU")
    ax_e.set_ylim(0, 1.15)
    ax_e.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

    fig.suptitle(f"Brute Force MD5 đa nhân — không gian {N:,} tổ hợp, "
                 f"T_tuần_tự = {t_seq:.3f}s", fontsize=12)
    fig.tight_layout()
    fig.savefig(outfile, dpi=130)
    print(f"Đã lưu đồ thị: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="Đo speedup/efficiency theo số CPU")
    parser.add_argument("--workers", type=int, nargs="+", default=None,
                        help="Danh sách số tiến trình cần đo (mặc định 1,2,4,.. tới số lõi)")
    parser.add_argument("--split", type=int, nargs="+", default=[1, 2],
                        help="Độ dài tiền tố để chia việc (mặc định: 1 2)")
    parser.add_argument("--repeat", type=int, default=3,
                        help="Số lần lặp mỗi phép đo, lấy lần nhanh nhất (mặc định 3)")
    parser.add_argument("--out", default="scaling_result.png", help="File đồ thị")
    parser.add_argument("--csv", default="scaling_result.csv", help="File số liệu")
    args = parser.parse_args()

    workers = sorted(set(args.workers or default_workers()))
    rows, t_seq, N = run(workers, args.split, max(1, args.repeat))
    save_csv(rows, t_seq, args.csv)
    plot(rows, t_seq, N, args.out)


if __name__ == "__main__":
    main()
