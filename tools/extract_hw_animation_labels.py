#!/usr/bin/env python3
"""
Regenerates animation_labels.tsv from Hades Workshop's animation database.

Hades Workshop (Tirlititi, GPL-3.0, https://github.com/Tirlititi/hades-workshop) labels
every FF9 animation by hand ("Idle", "Hit", "Goblin Punch 1", ...). ff9rip appends those
labels to animation names that are otherwise just numbers (ANH_MON_B3_001_030 ->
ANH_MON_B3_001_030_Goblin_Punch_1).

usage: tools/extract_hw_animation_labels.py path/to/hades-workshop/Source/Database_Animation.cpp
writes animation_labels.tsv (columns: name, label) next to ff9rip.py
"""
import os
import re
import sys

# { model, id, L"name", L"label" }  and  { model, id, id2, L"name", L"label" }
ENTRY = re.compile(r'\{\s*\d+,\s*\d+,\s*(?:-?\d+,\s*)?L"([^"]+)",\s*L"([^"]*)"\s*\}')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    raw = open(sys.argv[1], "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")     # the file is Windows-1252 (e.g. "Devil’s Bell")
    labels = {}
    for name, label in ENTRY.findall(text):
        labels.setdefault(name, label)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "animation_labels.tsv")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Animation labels from Hades Workshop by Tirlititi (GPL-3.0),\n")
        f.write("# https://github.com/Tirlititi/hades-workshop Source/Database_Animation.cpp\n")
        f.write("name\tlabel\n")
        for name in sorted(labels):
            f.write(f"{name}\t{labels[name]}\n")
    print(f"{len(labels)} labels -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
