"""
Build a >=N MB demo corpus (demo.txt) by downloading public-domain novels.

Author: @wangziheng07
动机/影响面：
- 动机：你需要至少 10MB 训练文本；手动复制粘贴不稳定且难复现，因此提供可重复的脚本自动抓取公版小说并拼接。
- 影响面：只会生成/覆盖你指定的输出文件（默认仓库根目录 `demo.txt`），不影响模型/训练代码逻辑。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.request
from typing import Iterable, List, Tuple


GUTENBERG_DEFAULT_URLS: List[str] = [
    # Plain text UTF-8 landing pages (they redirect to actual .txt)
    "https://www.gutenberg.org/ebooks/1342.txt.utf-8",  # Pride and Prejudice
    "https://www.gutenberg.org/ebooks/84.txt.utf-8",  # Frankenstein
    "https://www.gutenberg.org/ebooks/11.txt.utf-8",  # Alice's Adventures in Wonderland
    "https://www.gutenberg.org/ebooks/98.txt.utf-8",  # A Tale of Two Cities
    "https://www.gutenberg.org/ebooks/2701.txt.utf-8",  # Moby Dick
    "https://www.gutenberg.org/ebooks/1661.txt.utf-8",  # Sherlock Holmes
    "https://www.gutenberg.org/ebooks/76.txt.utf-8",  # Huckleberry Finn
    "https://www.gutenberg.org/ebooks/74.txt.utf-8",  # Tom Sawyer
    "https://www.gutenberg.org/ebooks/1400.txt.utf-8",  # Great Expectations
    "https://www.gutenberg.org/ebooks/5200.txt.utf-8",  # Metamorphosis
]


def fetch_text(url: str, timeout_s: int = 180) -> str:
    """
    Download text from a URL.

    Author: @wangziheng07
    动机/影响面：
    - 动机：使用标准库下载，避免新增依赖；便于在服务器上最小化环境要求。
    - 影响面：依赖网络；若服务器无网，请提前在有网机器生成 `demo.txt` 后再拷贝过去。
    """

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "bert_mini/1.0 (+educational; public-domain-corpus-builder)",
            "Accept": "text/plain,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read()
    # Gutenberg UTF-8 texts sometimes include BOM.
    return data.decode("utf-8-sig", errors="replace")


def strip_gutenberg_boilerplate(text: str) -> Tuple[str, bool]:
    """
    Remove Gutenberg header/footer if present.

    Author: @wangziheng07
    动机/影响面：
    - 动机：减少许可证/目录等噪声，让训练文本更像“真实语料”。
    - 影响面：这是启发式规则，个别书籍可能无法完全匹配；不匹配时会返回原文（仍可训练）。
    """

    start_pat = re.compile(r"\*\*\*\s*START OF (THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
    end_pat = re.compile(r"\*\*\*\s*END OF (THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)

    start_m = start_pat.search(text)
    end_m = end_pat.search(text)
    if not start_m or not end_m or end_m.start() <= start_m.end():
        return text, False

    core = text[start_m.end() : end_m.start()]
    return core.strip(), True


def normalize_whitespace(text: str) -> str:
    """
    Light normalization: collapse long blank runs.

    Author: @wangziheng07
    动机/影响面：
    - 动机：减少过长空白带来的无效 token；保持文本可读性以便你抽样检查语料质量。
    - 影响面：不会改变语义，只做轻度空行压缩；不做 aggressive 清洗，避免“清洗过度”误导学习。
    """

    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def write_until_size_mb(
    out_path: str,
    urls: Iterable[str],
    target_mb: int,
    per_book_sleep_s: float = 0.5,
) -> None:
    """
    Download books and append until output reaches target size.

    Author: @wangziheng07
    动机/影响面：
    - 动机：保证输出至少达到目标大小（比如 10MB），让你能立刻跑更像样的训练曲线。
    - 影响面：会覆盖 `out_path`；下载次数受 urls 列表和目标大小共同决定。
    """

    target_bytes = target_mb * 1024 * 1024
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

    # Start fresh (overwrite).
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("")

    written = 0
    used = 0

    # Some environments have flaky connectivity to Gutenberg; we allow multiple passes.
    # If a whole pass makes no progress, we fail fast with a helpful error.
    url_list = list(urls)
    max_passes = 5

    for pass_i in range(1, max_passes + 1):
        progressed = False
        for url in url_list:
            if written >= target_bytes:
                break
            try:
                raw = fetch_text(url)
            except Exception as e:
                # Best-effort: skip flaky downloads rather than failing late.
                print(f"[skip] failed to download {url}: {type(e).__name__}: {e}")
                continue

            core, stripped = strip_gutenberg_boilerplate(raw)
            text = normalize_whitespace(core)

            header = (
                f"\n\n=== SOURCE ===\n"
                f"url: {url}\n"
                f"gutenberg_boilerplate_stripped: {stripped}\n"
                f"pass: {pass_i}\n"
                f"=== TEXT ===\n"
            )
            chunk = header + text + "\n"
            b = chunk.encode("utf-8")

            with open(out_path, "a", encoding="utf-8") as f:
                f.write(chunk)

            written += len(b)
            used += 1
            progressed = True
            print(f"[{used}] wrote {len(b)/1024/1024:.2f} MB (total {written/1024/1024:.2f} MB) from {url}")
            time.sleep(per_book_sleep_s)

        if written >= target_bytes:
            break
        if not progressed:
            break

    if written < target_bytes:
        raise RuntimeError(
            f"Not enough text downloaded: got {written/1024/1024:.2f} MB < target {target_mb} MB. "
            f"Try running again, increase --urls, or run on a machine with better network."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="demo.txt", help="Output text path (will be overwritten).")
    p.add_argument("--target_mb", type=int, default=10, help="Minimum output size in MB.")
    p.add_argument("--urls", type=str, nargs="*", default=None, help="Optional list of Gutenberg UTF-8 text URLs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    urls = args.urls if args.urls else GUTENBERG_DEFAULT_URLS
    print(f"Building corpus to {args.out} with target >= {args.target_mb} MB")
    write_until_size_mb(args.out, urls=urls, target_mb=args.target_mb)
    size = os.path.getsize(args.out) / 1024 / 1024
    print(f"Done. Output size: {size:.2f} MB -> {args.out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        raise

