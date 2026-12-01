"""Convert the saved arXiv HTML into plain text with section markers.

Usage: python html_to_text.py <input.html> <output.txt>
"""
import html
import re
import sys


def main(source, destination):
    raw = open(source, encoding="utf-8").read()
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<math[^>]*>.*?</math>", " [MATH] ", raw, flags=re.S | re.I)
    raw = re.sub(r"</(p|div|li|h[1-6]|tr|section)>", "\n", raw, flags=re.I)
    raw = re.sub(r"<br[^>]*>", "\n", raw, flags=re.I)
    raw = re.sub(r"<[^>]+>", "", raw)
    text = html.unescape(raw)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    open(destination, "w", encoding="utf-8", newline="\n").write(text)
    print(len(text), "chars ->", destination)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
