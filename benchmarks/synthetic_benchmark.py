import csv
import unicodedata
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[(i, f"training example {i%8000}" if i<9900 else "") for i in range(10000)]
with (p/"synthetic_records.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["id","text"]); w.writerows(rows)
seen=set(); clean=[]; missing=duplicates=0
for i,t in rows:
    t=unicodedata.normalize("NFKC",t).strip().casefold()
    if not t: missing+=1
    elif t in seen: duplicates+=1
    else: seen.add(t); clean.append((i,t))
with (p/"clean_records.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["id","text"]); w.writerows(clean)
assert len(rows)==len(clean)+missing+duplicates
print(dict(input=len(rows), retained=len(clean), missing=missing, duplicates=duplicates))
