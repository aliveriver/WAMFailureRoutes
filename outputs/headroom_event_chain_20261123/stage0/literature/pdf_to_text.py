import sys

from pypdf import PdfReader

reader = PdfReader(sys.argv[1])
parts = []
for index, page in enumerate(reader.pages):
    parts.append(f"\n===== page {index + 1} =====\n" + (page.extract_text() or ""))
text = "".join(parts)
open(sys.argv[2], "w", encoding="utf-8").write(text)
print(len(text), "chars,", len(reader.pages), "pages")
