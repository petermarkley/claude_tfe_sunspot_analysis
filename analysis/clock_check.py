import sys, json, numpy as np
from datetime import datetime, timedelta
sys.path.insert(0, sys.argv[1])
from solar import sun_altaz
exif = {r['file']: r for r in json.load(open(sys.argv[2]))}
svg = json.load(open(sys.argv[3]))
H0, PXDEG_V = 1199.75, 342.64/2   # SVG units
def poster_el(y): return (H0 - y)/PXDEG_V*10
def poster_az(x): return (255 + (2*x - 365)/(550/15)) % 360
pe = np.array([poster_el(s['y']) for s in svg]); pa = np.array([poster_az(s['x']) for s in svg])
t = [datetime.strptime(exif[s['file']]['dt'], '%Y:%m:%d %H:%M:%S') for s in svg]
best=[]
for dmin in range(-120, 121, 1):
    alt=[];az=[]
    for ti in t:
        _, a, z, *_ = sun_altaz(ti + timedelta(minutes=dmin)); alt.append(a); az.append(z)
    alt=np.array(alt); az=np.array(az)
    r_el = pe - alt
    daz = ((pa - az + 180) % 360) - 180
    best.append((dmin, r_el.std(), r_el.mean(), daz.std(), daz.mean()))
best=np.array(best)
for col,name in [(1,'elev resid std'),(3,'azim resid std')]:
    i=np.argmin(best[:,col]); print(f'min {name}: offset {best[i,0]:+.0f} min -> std {best[i,col]:.2f}, mean bias el {best[i,2]:+.2f} az {best[i,4]:+.2f}')
for d in (-60, -4, 0, 10, 60):
    i=np.where(best[:,0]==d)[0][0]; print(f'offset {d:+4d}: el std {best[i,1]:.2f} bias {best[i,2]:+.2f} | az std {best[i,3]:.2f} bias {best[i,4]:+.2f}')
print('noon/midnight check, offset 0:')
for s,ti,e,a in zip(svg,t,pe,pa):
    _, alt, az, *_ = sun_altaz(ti); print(s['file'], ti.strftime('%H:%M'), f'poster el {e:5.1f} az {a:5.1f} | ephem el {alt:5.1f} az {az:5.1f}')
