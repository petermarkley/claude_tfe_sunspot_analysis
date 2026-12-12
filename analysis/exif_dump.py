import sys, os, json
from PIL import Image, ExifTags
d = sys.argv[1]
rows = []
for f in sorted(os.listdir(d)):
    if not f.lower().endswith('.jpg'): continue
    im = Image.open(os.path.join(d, f))
    ex = im.getexif()
    sub = ex.get_ifd(0x8769)
    g = lambda k: sub.get(k, ex.get(k))
    rows.append(dict(file=f, size=im.size,
        dt=g(36867), off=g(36881), subsec=g(37521),
        iso=g(34855), exp=str(g(33434)), fnum=str(g(33437)),
        wb=g(41987), expmode=g(41986), expprog=g(34850), ev=str(g(37380)),
        meter=g(37383), model=ex.get(272), fl=str(g(37386))))
json.dump(rows, open(sys.argv[2], 'w'), indent=0, default=str)
print(len(rows))
