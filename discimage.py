"""
Pull FF9.IMG out of a PlayStation disc image (.bin/.cue raw 2352-byte sectors,
or a 2048-byte .iso; .bin.ecm files are decoded first by ecm.py) by reading the ISO9660 file system. No external tools needed.
"""
import os
import re
import struct

SYNC = b"\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00"


def bin_from_cue(cue):
    with open(cue, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r'\s*FILE\s+"?(.+?)"?\s+BINARY', line, re.I)
            if m:
                return os.path.join(os.path.dirname(cue), m.group(1))
    raise ValueError(f"{cue}: no BINARY FILE entry")


class DiscImage:
    def __init__(self, path):
        if path.lower().endswith(".cue"):
            path = bin_from_cue(path)
        self.path = path
        self.f = open(path, "rb")
        head = self.f.read(16)
        size = os.path.getsize(path)
        if head[:12] == SYNC and size % 2352 == 0:
            self.sector_size, self.data_offset = 2352, 24     # Mode 2 Form 1 (PS1)
            self.f.seek(15)
            if self.f.read(1) == b"\x01":
                self.data_offset = 16                          # Mode 1
        elif size % 2048 == 0:
            self.sector_size, self.data_offset = 2048, 0
        else:
            raise ValueError(f"{path}: unrecognised disc image (supported: .cue, .bin, .iso, .bin.ecm, FF9.IMG; "
                             f"convert .chd/.pbp to .bin/.cue first)")

    def read_sectors(self, lba, count):
        out = bytearray()
        for i in range(count):
            self.f.seek((lba + i) * self.sector_size + self.data_offset)
            out += self.f.read(2048)
        return bytes(out)

    def _dir_records(self, lba, size):
        data = self.read_sectors(lba, (size + 2047) // 2048)
        p = 0
        while p < len(data):
            n = data[p]
            if n == 0:
                p = (p // 2048 + 1) * 2048
                continue
            rec = data[p:p + n]
            ext_lba = struct.unpack_from("<I", rec, 2)[0]
            ext_len = struct.unpack_from("<I", rec, 10)[0]
            flags = rec[25]
            name = rec[33:33 + rec[32]].decode("ascii", "replace").split(";")[0]
            yield name, ext_lba, ext_len, bool(flags & 2)
            p += n

    def find(self, wanted):
        pvd = self.read_sectors(16, 1)
        if pvd[1:6] != b"CD001":
            raise ValueError(f"{self.path}: no ISO9660 volume descriptor")
        root = pvd[156:156 + 34]
        lba, size = struct.unpack_from("<I", root, 2)[0], struct.unpack_from("<I", root, 10)[0]
        stack = [(lba, size)]
        seen = set()
        while stack:
            lba, size = stack.pop()
            if lba in seen:
                continue
            seen.add(lba)
            for name, l, s, is_dir in self._dir_records(lba, size):
                if name in ("\x00", "\x01", ""):
                    continue
                if is_dir:
                    stack.append((l, s))
                elif name.upper() == wanted.upper():
                    return l, s
        raise FileNotFoundError(f"{wanted} not found in {self.path}")

    def extract(self, wanted, dest):
        lba, size = self.find(wanted)
        with open(dest, "wb") as out:
            remaining, i = size, 0
            chunk = 512
            while remaining > 0:
                n = min(chunk, (remaining + 2047) // 2048)
                data = self.read_sectors(lba + i, n)
                out.write(data[:remaining])
                remaining -= len(data)
                i += n
        return dest

    def close(self):
        self.f.close()
