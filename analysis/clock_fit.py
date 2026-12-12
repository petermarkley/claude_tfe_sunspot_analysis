"""How well can the camera clock be pinned down?
 (a) from the poster's 24 sun positions (azimuth from vertical gridlines, elevation from horizontal ones)
 (b) independently of the poster, from the photos' own brightness: attenuation depends on airmass, which is
     symmetric about local midnight/noon, so a wrong clock splits the rising and falling branches.
Usage: python clock_fit.py <analysis_dir> <exif.json> <svg.json> <results.csv> <measurements.csv>
"""
import sys, json, csv
import numpy as np
from datetime import datetime, timedelta
sys.path.insert(0, sys.argv[1])
from solar import sun_altaz, airmass

exif = {r['file']: r for r in json.load(open(sys.argv[2]))}
svg = json.load(open(sys.argv[3]))
H0, PXV = 1199.75, 342.64 / 2
pe = np.array([(H0 - s['y']) / PXV * 10 for s in svg])
pa = np.array([(255 + (2 * s['x'] - 365) / (550 / 15)) % 360 for s in svg])
t = [datetime.strptime(exif[s['file']]['dt'], '%Y:%m:%d %H:%M:%S') for s in svg]
lab = [datetime.strptime(s['label'].replace(' UTC', ''), '%Y-%m-%d %H:%M') for s in svg]
print('poster label minus EXIF time (min):', sorted(round((l - e).total_seconds() / 60, 1) for l, e in zip(lab, t)))

def eph(times):
    out = [sun_altaz(x) for x in times]
    return np.array([o[1] for o in out]), np.array([o[2] for o in out])

grid = np.arange(-120, 121, 1.0)
def scan(resid_fn):
    return np.array([resid_fn(d) for d in grid])

# azimuth: only free parameter is the clock (north fixed by the poster's grid)
def az_rms(d):
    _, az = eph([x + timedelta(minutes=d) for x in t])
    return np.sqrt(np.mean((((pa - az + 180) % 360) - 180) ** 2))
# elevation, constant bias free
def el_rms(d, tilt=False):
    alt, az = eph([x + timedelta(minutes=d) for x in t])
    cols = [np.ones_like(alt)] + ([np.sin(np.radians(az)), np.cos(np.radians(az))] if tilt else [])
    A = np.column_stack(cols); r = pe - alt
    c, *_ = np.linalg.lstsq(A, r, rcond=None); return np.sqrt(np.mean((r - A @ c) ** 2))

def report(name, s, n_par, n=24):
    i = np.argmin(s); best = grid[i]
    # ~1-sigma interval: where chi2 rises by 1, using sigma^2 = min rms^2 * n/(n-n_par)
    s2 = s[i] ** 2 * n / (n - n_par)
    chi = n * s ** 2 / s2
    ok = grid[chi <= chi[i] + 1]
    at = lambda d: s[np.where(grid == d)[0][0]]
    print(f'{name:44s} best {best:+4.0f} min (1σ {ok.min():+.0f}..{ok.max():+.0f}); rms at 0: {at(0):.2f}, '
          f'at +10: {at(10):.2f}, at -60: {at(-60):.2f}, at +60: {at(60):.2f}')
    return chi - chi[i]
ca = report('(a) poster azimuth', scan(az_rms), 1)
ce = report('(a) poster elevation (+ const bias)', scan(el_rms), 2)
report('(a) poster elevation (+ bias + camera tilt)', scan(lambda d: el_rms(d, True)), 4)
print(f'    azimuth: delta-chi2 for -60 min = {ca[grid == -60][0]:.0f}, for +10 min = {ca[grid == 10][0]:.1f}')

# (b) photo brightness
res = [x for x in csv.DictReader(open(sys.argv[4])) if x['usable'] == '1' and x['in_24h_run'] == '1']
meas = {r['file']: r for r in csv.DictReader(open(sys.argv[5]))}
tt = [datetime.fromisoformat(x['exif_time_utc']) for x in res]
lnY = np.log([float(x['flatfield_corrected_luminance']) for x in res])
clear = np.array([float(meas[x['file']]['sky_8bit']) < 0.05 for x in res])
def br_rms(d, sel):
    alt = np.array([sun_altaz(x + timedelta(minutes=d))[1] for x in tt])
    X = airmass(alt)[sel]; A = np.column_stack([np.ones_like(X), X])
    c, *_ = np.linalg.lstsq(A, lnY[sel], rcond=None); return np.sqrt(np.mean((lnY[sel] - A @ c) ** 2))
grid_b = np.arange(-120, 121, 2.0)
for name, sel in (('(b) photo brightness, all frames', np.ones(len(res), bool)), ('(b) photo brightness, cloud-free', clear)):
    s = np.array([br_rms(d, sel) for d in grid_b])
    i = np.argmin(s)
    # hourly blocks as the effective independent samples (residuals are strongly autocorrelated)
    nb = 23; s2 = s[i] ** 2 * nb / (nb - 2); chi = nb * s ** 2 / s2
    ok = grid_b[chi <= chi[i] + 1]
    at = lambda d: s[np.where(grid_b == d)[0][0]]
    print(f'{name:44s} best {grid_b[i]:+4.0f} min (≈1σ {ok.min():+.0f}..{ok.max():+.0f}); resid rms at 0: {100*at(0):.2f}%, '
          f'+10: {100*at(10):.2f}%, -60: {100*at(-60):.2f}%, +60: {100*at(60):.2f}%')
