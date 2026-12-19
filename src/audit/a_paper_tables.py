"""Paper tables as machine-readable CSV.

Table 1 (EC code + PV tick per entity): EC codes were cross-checked row by row against
the PDF text layer (pdftotext -layout, results/audit/paper/paper_text.txt); PV ticks are not in
the text layer and were transcribed from the page-6 image.
Table 4 (Range per entity) is parsed from the text layer.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import re
import subprocess

import pandas as pd

from common import AUDIT, PAPER

PDIR = AUDIT / "paper"
PDIR.mkdir(exist_ok=True)
TXT = PDIR / "paper_text.txt"
if not TXT.exists():
    subprocess.run(["pdftotext", "-layout", str(PAPER), str(TXT)], check=True)

# entity: (EC code, PV tick)
T1 = """Total ALL 1|CN01 ALL 1|BN001 ALL 0|BN002 E&C 1|BN003 E 0|BN004 E 0|BN005 E 0|BN006 E 0|BN007 E 0|
BN008 E 0|BN009 E 0|BN010 E&C 0|BN011 E 0|CN02 ALL 1|BN012 E 0|BN013 E 0|BN014 E&C 0|BN015 E 0|BN016 E 0|
BN017 E&C 0|BN018 E&C 0|BN019 E 0|BN020 ALL 0|BN021 E&C 0|BN022 E 0|BN023 E 0|BN024 E 0|BN025 E 0|BN026 E&C 0|
BN027 E 0|BN028 E&C 0|BN029 E&C 0|BN030 E 0|BN031 E 0|BN032 E&C 1|BN033 E&C 0|BN034 E&C 0|BN035 E 0|BN036 E&C 0|
CN03 ALL 0|BN037 E 1|BN038 ALL 0|BN039 E 0|BN040 ALL 1|BN041 ALL 1|BN042 ALL 1|BN043 ALL 0|BN044 E&C 0|BN045 ALL 1|
BN046 E&C 0|BN047 ALL 0|BN048 E 0|BN049 E 0|BN050 E 1|BN051 ALL 0|BN052 ALL 1|BN053 E 0|BN054 ALL 1|BN055 E&H 1|
BN056 ALL 1|BN057 ALL 1|BN058 ALL 0|BN059 ALL 0|BN060 ALL 0|BN061 ALL 0|BN062 ALL 0|BN063 ALL 1|BN064 E 1|
BN065 E&C 0|BN066 E 1|BN067 ALL 0|BN068 E 0|BN069 ALL 1|BN070 ALL 1|BN071 ALL 1|BN072 E&C 1|BN073 E&C 0|
BN074 E&C 1|BN075 - 1|BN076 ALL 1|BN077 E 0|BN078 ALL 0|BN079 ALL 1|BN080 ALL 0|BN081 ALL 0|BN082 E 1|BN083 ALL 0|
BN084 ALL 0|BN085 ALL 0|BN086 ALL 0|BN087 E&H 0|BN088 ALL 0|BN089 E&C 1|BN090 ALL 0|BN091 E 1|BN092 ALL 0|
BN093 E&C 0|BN094 ALL 1|BN095 ALL 0|BN096 ALL 0|BN097 E&C 1|BN098 E 1|BN099 E 1|BN100 ALL 1|BN101 ALL 0|
BN102 ALL 0|BN103 ALL 0|BN104 ALL 0|BN105 E&H 1|BN106 ALL 0|BN107 E&C 0|BN108 E&C 0|BN109 E&C 0|BN110 E&H 0|
BN111 E&C 0|BN112 E&C 0|BN113 E&C 0|BN114 ALL 1|BN115 ALL 1|BN116 ALL 0|BN117 E 0|BN118 ALL 0|BN119 E&C 1|
BN120 ALL 0|BN121 E 0|BN122 E&C 0|BN123 E&C 0|BN124 E&C 0|BN125 E 0|BN126 E 1|BN127 E 1|BN128 E&C 0|BN129 E 1|
BN130 E 1|BN131 E 1|BN132 ALL 1|BN133 ALL 0|BN134 E 0|BN135 E 0|BN136 E&C 1|CN04 E&C 1|BN137 E&C 0|BN138 E&C 0|
BN139 E 0|BN140 E&C 0|BN141 E&C 0|BN142 E&C 0|BN143 E&C 0|BN144 E&C 1|BN145 E&C 0|BN146 E&C 0|BN147 E&C 0"""

rows = []
for tok in T1.replace("\n", "").split("|"):
    ent, ec, pv = tok.split()
    rows.append(dict(entity=ent, EC=ec, paper_E=int("E" in ec or ec == "ALL"),
                     paper_C=int(ec in ("E&C", "ALL")), paper_H=int(ec in ("E&H", "ALL")),
                     paper_PV=int(pv)))
t1 = pd.DataFrame(rows)
assert len(t1) == 152 and t1.entity.is_unique
t1.to_csv(PDIR / "table1_transcribed.csv", index=False)

# Table 4: "<entity> <yyyy>~22 <MR> <AR>" triples on each line
txt = TXT.read_text(encoding="utf-8", errors="replace")
t4 = re.findall(r"\b(Total|CN0\d+|BN\d{3})\s+(20\d\d)~(\d\d)\s+(\S+)\s+(\S+)", txt)
t4 = pd.DataFrame(t4, columns=["entity", "start_year", "end_yy", "MR", "AR"]).drop_duplicates("entity")
t4["entity"] = t4.entity.map(lambda e: "CN0" + e[-1] if e.startswith("CN") else e)
t4.to_csv(PDIR / "table4_ranges.csv", index=False)

bn = t1[t1.entity.str.startswith("BN")]
print("Table1 BN shares (of 147): E %.1f%%  PV %.1f%%  C %.1f%%  H %.1f%%" % tuple(
    100 * bn[c].mean() for c in ["paper_E", "paper_PV", "paper_C", "paper_H"]))
print("Table4 entities parsed:", len(t4), " non-2014 starts:",
      t4[t4.start_year != "2014"][["entity", "start_year"]].values.tolist())
