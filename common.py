"""
common.py - Thành phần dùng chung cho cả 3 phiên bản brute force.

Mục tiêu bài toán: cho trước một mã băm MD5 của một mật khẩu gồm 4 ký tự,
hãy thử mọi tổ hợp có thể để tìm lại mật khẩu gốc (tấn công vét cạn - brute force).
"""

import hashlib
import string

# ----------------------------------------------------------------------------
# Cấu hình không gian tìm kiếm
# ----------------------------------------------------------------------------
# Bộ ký tự dùng để sinh ứng viên mật khẩu.
#   - Mặc định: chữ thường + chữ số = 36 ký tự  ->  36^4 = 1,679,616 tổ hợp.
#   - Muốn nặng hơn (thấy rõ chênh lệch GPU): đổi thành string.printable[:94]
#     hoặc string.ascii_letters + string.digits (62 ký tự -> 62^4 ≈ 14.8 triệu).
CHARSET = string.ascii_lowercase + string.digits
PASSWORD_LENGTH = 4


def total_space(charset=CHARSET, length=PASSWORD_LENGTH):
    """Tổng số tổ hợp cần thử trong trường hợp xấu nhất = |charset| ^ length."""
    return len(charset) ** length


def index_to_candidate(index, charset=CHARSET, length=PASSWORD_LENGTH):
    """Chuyển một chỉ số nguyên thành chuỗi ứng viên.

    Giống như đếm số trong hệ cơ số len(charset): index 0 -> 'aaaa',
    index 1 -> 'aaab', ... Ký tự bên phải thay đổi nhanh nhất.
    Nhờ ánh xạ này mà cả 3 phiên bản (CPU, đa nhân, GPU) duyệt cùng một thứ tự.
    """
    base = len(charset)
    chars = []
    for _ in range(length):
        index, r = divmod(index, base)
        chars.append(charset[r])
    return "".join(reversed(chars))


def md5_hex(text):
    """Trả về chuỗi hex MD5 của một chuỗi ASCII."""
    return hashlib.md5(text.encode("ascii")).hexdigest()


def make_target(password):
    """Tạo mã băm mục tiêu từ một mật khẩu đã biết (phục vụ kiểm thử/benchmark)."""
    return md5_hex(password)
