# -*- coding: utf-8 -*-
"""Собирает JSON-спеку для docx_create.py из markdown-отчёта.

Нужен, чтобы документ собирался из текстового источника: правки вносятся
в отчёт, документ пересобирается, а не редактируется вручную.
Поддерживаю заголовки, абзацы, списки и таблицы — этого достаточно для
отчёта по заданию.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BOLD = re.compile(r"\*\*(.+?)\*\*")
CODE = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def clean(text: str) -> str:
    text = BOLD.sub(r"\1", text)
    text = CODE.sub(r"\1", text)
    text = LINK.sub(r"\1", text)
    return text.replace("\\|", "|").strip()


def parse(md: str) -> list[dict]:
    blocks: list[dict] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            blocks.append({"type": "heading", "level": min(level, 3), "text": clean(line[level:])})
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:-|]+\|?\s*$", lines[i + 1]):
            header = [clean(c) for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append([clean(c) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append({"type": "table", "header": header, "rows": rows, "style": "Table Grid"})
            continue
        if re.match(r"^\s*(\d+\.|[-*])\s+", line):
            items, numbered = [], bool(re.match(r"^\s*\d+\.\s+", line))
            while i < len(lines) and re.match(r"^\s*(\d+\.|[-*])\s+", lines[i]):
                items.append(clean(re.sub(r"^\s*(\d+\.|[-*])\s+", "", lines[i])))
                i += 1
            blocks.append({"type": "numbered_list" if numbered else "bullet_list", "items": items})
            continue
        blocks.append({"type": "paragraph", "text": clean(line)})
        i += 1
    return blocks


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    blocks = parse(src.read_text(encoding="utf-8"))
    spec = {
        "page": {"size": "A4", "margins_mm": {"top": 20, "bottom": 20, "left": 25, "right": 15}},
        "footer_page_numbers": True,
        "blocks": blocks,
    }
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"blocks": len(blocks), "out": str(out)}))


if __name__ == "__main__":
    main()
