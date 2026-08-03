import csv
import re
from pathlib import Path

D = Path("data/k3_university")

REQ = [
    "doc_id",
    "title",
    "source_url",
    "retrieved_at",
    "document_version"
]

mds = sorted(D.glob("*.md"))

with open(D / "sources.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

ids = []
roles = {}

KEY = "audience"  # K4 đổi thành customer_role

for p in mds:
    content = p.read_text(encoding="utf-8")

    metadata_block = content.split("---")[1]

    fm = dict(
        re.findall(
            r"^(\w+):\s*(.+)$",
            metadata_block,
            re.M
        )
    )

    ids.append(fm.get("doc_id"))

    roles[fm.get(KEY)] = roles.get(fm.get(KEY), 0) + 1

    ok = (
        all(k in fm for k in REQ)
        and KEY in fm
        and fm.get("doc_id") == p.stem
    )

    print(
        f"{p.name:40} {'OK' if ok else 'THIEU METADATA'}"
    )


print("so file :", len(mds), "(can 5-10)")

print(
    "csv     :",
    "khop"
    if sorted(r["doc_id"] for r in rows) == sorted(ids)
    else "LECH"
)

print(KEY, ":", roles)