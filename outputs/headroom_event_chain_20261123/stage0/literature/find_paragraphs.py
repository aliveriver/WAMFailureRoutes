"""Print paragraphs of the extracted paper text that contain a keyword."""
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
keywords = sys.argv[2:]
for index, paragraph in enumerate(paragraphs):
    if any(key.lower() in paragraph.lower() for key in keywords):
        print(f"--- paragraph {index} ---")
        print(paragraph[:3000])
