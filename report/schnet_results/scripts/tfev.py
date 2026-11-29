"""Minimal TensorBoard event reader (scalars only): python tfev.py <files...>"""
import struct, sys, collections
def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if c < 128: return r, i
def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 5: v = b[i:i+4]; i += 4
        elif w == 2: n, i = varint(b, i); v = b[i:i+n]; i += n
        else: raise ValueError(w)
        yield f, w, v
out = collections.defaultdict(list)
for path in sys.argv[1:]:
    data = open(path, 'rb').read(); i = 0
    while i + 12 <= len(data):
        n = struct.unpack('<Q', data[i:i+8])[0]; rec = data[i+12:i+12+n]; i += 12 + n + 4
        step = 0; vals = []
        for f, w, v in fields(rec):
            if f == 2: step = v
            if f == 5:
                for f2, _, v2 in fields(v):
                    if f2 == 1:
                        d = {f3: v3 for f3, _, v3 in fields(v2)}
                        if 2 in d: vals.append((d[1].decode(), struct.unpack('<f', d[2])[0]))
        for t, x in vals: out[t].append((step, x))
for t, v in sorted(out.items()):
    print(t, [(s, round(x, 5)) for s, x in sorted(v)][:12], '...' if len(v) > 12 else '')
