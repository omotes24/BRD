# lsun_stream.py -- images of an official LSUN lmdb zip (dl.yf.io) without lmdb and without the whole download: the image files (JPEG in
#   the scene databases) are stored whole in data.mdb, so they are found by walking the JPEG markers from each SOI to its EOI in the
#   decompressed member; the encoded bytes are kept as they are (no decoding, no re-encoding).  Also records, per image, what the file says
#   about its making (provenance): width, height, bytes, progressive, luma sampling, the luminance and chrominance quantisation tables and the
#   IJG quality they correspond to.
#   usage: curl -s http://dl.yf.io/lsun/scenes/<cat>_train_lmdb.zip | python data_prep/lsun_stream.py --out $BRD_ROOT/data/raw/lsun/<cat>_train.npz --n N
#          python data_prep/lsun_stream.py --zip $BRD_ROOT/data/raw/lsun/<cat>_val_lmdb.zip --out $BRD_ROOT/data/raw/lsun/<cat>_val.npz
#   output npz: blob (uint8, the files concatenated), off (int64, N+1), meta (float64 [N, 9]: w, h, bytes, progressive, luma sampling (16H+V),
#               IJG quality of the luminance table, sum of the luminance table, sum of the chrominance table, number of tables), qhash (int64 [N])
import sys, zlib, struct, argparse, hashlib
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--zip', default='')
p.add_argument('--out', required=True)
p.add_argument('--n', type=int, default=10**9)
a = p.parse_args()
f = open(a.zip, 'rb') if a.zip else sys.stdin.buffer
STD_L = [
    16,
    11,
    10,
    16,
    24,
    40,
    51,
    61,
    12,
    12,
    14,
    19,
    26,
    58,
    60,
    55,
    14,
    13,
    16,
    24,
    40,
    57,
    69,
    56,
    14,
    17,
    22,
    29,
    51,
    87,
    80,
    62,
    18,
    22,
    37,
    56,
    68,
    109,
    103,
    77,
    24,
    35,
    55,
    64,
    81,
    104,
    113,
    92,
    49,
    64,
    78,
    87,
    103,
    121,
    120,
    101,
    72,
    92,
    95,
    98,
    112,
    100,
    103,
    99,
]


def read(n):
    b = b''
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            break
        b += c
    return b


def jpeg(buf, j):
    """(end, meta, qhash) of the JPEG starting at buf[j] (SOI); end = -1 if the buffer ends first, -2 if it is not a JPEG"""
    i, n = j + 2, len(buf)
    w = h = prog = samp = np.nan
    tabs = []
    while True:
        if i + 4 > n:
            return -1, None, None
        if buf[i] != 0xFF:
            return -2, None, None
        m = buf[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xD9:
            sl = sum(tabs[0]) if tabs else np.nan
            sc = sum(tabs[1]) if len(tabs) > 1 else np.nan
            s = 100.0 * sl / sum(STD_L) if tabs else np.nan
            q = (200 - s) / 2 if s <= 100 else 5000 / s
            qh = int.from_bytes(hashlib.md5(b''.join(bytes(t) for t in tabs)).digest()[:7], 'little')
            return i + 2, [w, h, i + 2 - j, prog, samp, q, sl, sc, len(tabs)], qh
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            i += 2
            continue
        L = (buf[i + 2] << 8) | buf[i + 3]
        if i + 2 + L > n:
            return -1, None, None
        seg = buf[i + 4 : i + 2 + L]
        if m == 0xDB:
            k = 0
            while k < len(seg):
                pq = seg[k] >> 4
                sz = 128 if pq else 64
                tabs.append(
                    list(struct.unpack('>64H', seg[k + 1 : k + 1 + sz])) if pq else list(seg[k + 1 : k + 1 + 64])
                )
                k += 1 + sz
        elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC) and len(seg) >= 9:
            h, w = struct.unpack('>HH', seg[1:5])
            prog = float(m == 0xC2)
            samp = seg[7]
        i += 2 + L
        if m == 0xDA:  # entropy-coded data: up to the next marker that is not a stuffed byte or RSTn
            while True:
                k = buf.find(b'\xff', i)
                if k < 0 or k + 1 >= n:
                    return -1, None, None
                nb = buf[k + 1]
                if nb == 0x00 or 0xD0 <= nb <= 0xD7:
                    i = k + 2
                    continue
                if nb == 0xFF:
                    i = k + 1
                    continue
                i = k
                break


imgs, meta, qh = [], [], []
while len(imgs) < a.n:
    hd = read(30)
    if len(hd) < 30 or hd[:4] != b'PK\x03\x04':
        break
    ver, flags, method, _, _, crc, csz, usz, nl, el = struct.unpack('<HHHHHIIIHH', hd[4:30])
    name = read(nl).decode('utf-8', 'replace')
    extra = read(el)
    if csz == 0xFFFFFFFF:  # zip64: the sizes are in the extra field (id 0x0001: uncompressed, compressed)
        j = 0
        while j + 4 <= len(extra):
            eid, esz = struct.unpack('<HH', extra[j : j + 4])
            if eid == 1:
                usz, csz = struct.unpack('<QQ', extra[j + 4 : j + 20])
                break
            j += 4 + esz
    if not name.endswith('data.mdb'):
        read(csz)
        if flags & 8:
            read(16)
        continue
    dec = zlib.decompressobj(-15) if method == 8 else None
    buf = b''
    left = csz if csz else float('inf')
    while len(imgs) < a.n and left > 0:
        c = f.read(int(min(1 << 20, left)))
        if not c:
            break
        left -= len(c)
        buf += dec.decompress(c) if dec else c
        i = 0
        while len(imgs) < a.n:
            j = buf.find(b'\xff\xd8\xff', i)
            if j < 0:
                i = max(i, len(buf) - 2)
                break
            e, m, q = jpeg(buf, j)
            if e == -1:
                i = j
                break
            if e == -2:
                i = j + 1
                continue
            imgs.append(buf[j:e])
            meta.append(m)
            qh.append(q)
            i = e
        buf = buf[i:]
    break
off = np.concatenate([[0], np.cumsum([len(x) for x in imgs])]).astype(np.int64)
np.savez(
    a.out,
    blob=np.frombuffer(b''.join(imgs), dtype=np.uint8),
    off=off,
    meta=np.array(meta, dtype=np.float64).reshape(-1, 9),
    qhash=np.array(qh, dtype=np.int64),
)
print(a.out, len(imgs), 'images', f'{off[-1] / 1e6:.1f} MB', flush=True)
