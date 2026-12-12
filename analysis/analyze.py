"""Join EXIF + disc measurements, compute sun elevation, correct exposure,
fit atmospheric extinction, compute correlations, and draw the scatter plot.

Usage: python analyze.py <analysis_dir> <exif.json> <measurements.csv> <out_dir>
"""
import sys, json, csv, os
from datetime import datetime, timedelta
import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
from solar import sun_altaz, airmass

exif = {r['file']: r for r in json.load(open(sys.argv[2]))}
meas = {r['file']: r for r in csv.DictReader(open(sys.argv[3]))}
OUT = sys.argv[4]
os.makedirs(OUT, exist_ok=True)

CLOCK_OFFSET_MIN = 0          # EXIF clock ~= UTC (checked against poster, see clock_check.py)
RUN_START = datetime(2024, 12, 15, 1, 28, 0)   # DSC08810: start of continuous 24 h run (SVG window)
RUN_END = datetime(2024, 12, 16, 0, 28, 0)     # DSC00192
REF_EXPOSURE = 200 * (1 / 125)                 # normalise everything to ISO 200, 1/125 s
LUMA = np.array([0.2126, 0.7152, 0.0722])      # Rec.709 luminance from linear RGB

rows = []
for f, m in meas.items():
    e = exif[f]
    t = datetime.strptime(e['dt'], '%Y:%m:%d %H:%M:%S') + timedelta(minutes=CLOCK_OFFSET_MIN)
    true_alt, app_alt, az, decl, _ = sun_altaz(t)
    r = dict(file=f, t=t, iso=e['iso'], exp=float(e['exp']), ok=m['ok'] == '1', reason=m['reason'],
             elev=app_alt, true_elev=true_alt, az=az, X=airmass(app_alt),
             in_run=RUN_START <= t <= RUN_END)
    if r['ok']:
        k = REF_EXPOSURE / (r['iso'] * r['exp'])
        lin = np.array([float(m['R_lin']), float(m['G_lin']), float(m['B_lin'])]) * k
        r.update(Rc=lin[0], Gc=lin[1], Bc=lin[2], Y=float(LUMA @ lin), sat=float(m['sat_frac']),
                 spot=float(m['spot_frac_in_sample']), sky=float(m['sky_8bit']),
                 raw_lum8=float(m['lum8_median']), cx=float(m['cx']), cy=float(m['cy']))
    rows.append(r)
rows.sort(key=lambda r: r['t'])

# ---------- bookkeeping ----------
print('total photos', len(rows))
print('usable (full disc in frame)', sum(r['ok'] for r in rows))
for reason in sorted({r['reason'] for r in rows if not r['ok']}):
    print('  rejected:', reason, sum(1 for r in rows if r['reason'] == reason))
print('in 24 h run', sum(r['in_run'] for r in rows), 'usable in run', sum(r['in_run'] and r['ok'] for r in rows))
print('max saturated fraction', max(r['sat'] for r in rows if r['ok']))

# ---------- tone-curve check: 1/100 s vs 1/125 s test shots, 3 min apart ----------
byf = {r['file']: r for r in rows}
test = [byf[f] for f in ('DSC08780.jpg', 'DSC08781.jpg', 'DSC08782.jpg')]
if all(r['ok'] for r in test):
    raw = lambda r: np.array([r['Rc'], r['Gc'], r['Bc']]) * (r['iso'] * r['exp']) / REF_EXPOSURE
    a = (raw(test[0]) + raw(test[1])) / 2
    b = raw(test[2])
    print('tone check: sRGB-linear ratio 1/100 vs 1/125 (ideal 1.25):', (a / b).round(3))
# continuity across the 13:20 exposure change (ISO250 1/160 -> ISO200 1/125)
sw = [i for i in range(1, len(rows)) if rows[i]['ok'] and rows[i - 1]['ok']
      and (rows[i]['iso'], rows[i]['exp']) != (rows[i - 1]['iso'], rows[i - 1]['exp']) and rows[i]['in_run']]
for i in sw:
    before = [r['Y'] for r in rows[i - 5:i] if r['ok']]
    after = [r['Y'] for r in rows[i:i + 5] if r['ok']]
    print(f"exposure change at {rows[i]['file']} {rows[i]['t']:%H:%M}: corrected Y before {np.mean(before):.4f} "
          f"after {np.mean(after):.4f} (ratio {np.mean(after) / np.mean(before):.3f}, ideal 1.000)")

# ---------- main dataset ----------
D = [r for r in rows if r['ok'] and r['in_run']]
el = np.array([r['elev'] for r in D]); X = np.array([r['X'] for r in D])
Y = np.array([r['Y'] for r in D]); RGB = np.array([[r['Rc'], r['Gc'], r['Bc']] for r in D])
hours = np.array([(r['t'] - RUN_START).total_seconds() / 3600 for r in D])
Y_raw = Y.copy()

# ---------- flat field (lens + filter falloff across the frame) ----------
# Calibrated ONLY from consecutive-frame pairs 1 min apart, where elevation barely changes, so the
# correction cannot borrow signal from elevation. Re-aiming jumps make this well constrained.
tsec = np.array([r['t'].timestamp() for r in D])
u = (np.array([r['cx'] for r in D]) - 3000) / 3000; v = (np.array([r['cy'] for r in D]) - 2000) / 3000
FB = np.column_stack([u, v, u * u, v * v, u * v])
pair = np.where(np.diff(tsec) <= 70)[0]
A = np.column_stack([FB[pair + 1] - FB[pair], -(X[pair + 1] - X[pair])])
jump = np.hypot(np.diff(u), np.diff(v))[pair] * 3000 > 50
def flat_for(lnv):
    c, *_ = np.linalg.lstsq(A, lnv[pair + 1] - lnv[pair], rcond=None)
    f = FB @ c[:-1]; return f - f.mean(), c
flatY, cY = flat_for(np.log(Y))
dL = np.diff(np.log(Y))[pair]; pred = (FB[pair + 1] - FB[pair]) @ cY[:-1]
print(f'flat field: {len(pair)} pairs, {jump.sum()} re-aim jumps; predicted vs observed jump r = '
      f'{np.corrcoef(pred[jump], dL[jump])[0, 1]:.3f}; falloff span {100 * (np.exp(np.ptp(flatY)) - 1):.1f}%; '
      f'corr(flat, airmass) = {np.corrcoef(flatY, X)[0, 1]:+.3f}')
Y = np.exp(np.log(Y) - flatY)
RGB = np.column_stack([np.exp(np.log(RGB[:, i]) - flat_for(np.log(RGB[:, i]))[0]) for i in range(3)])
pr0 = stats.pearsonr(el, Y_raw)
print(f'(before flat field: Pearson r = {pr0.statistic:.3f}, Spearman = {stats.spearmanr(el, Y_raw).statistic:.3f})')
print(f'\nN = {len(D)} frames, elevation {el.min():.1f}..{el.max():.1f} deg, airmass {X.min():.2f}..{X.max():.2f}')
print(f"spot fraction masked in sample: median {np.median([r['spot'] for r in D]):.3f}, max {max(r['spot'] for r in D):.3f}")

pr = stats.pearsonr(el, Y); sr = stats.spearmanr(el, Y)
print(f'Pearson r (elevation vs corrected brightness) = {pr.statistic:.3f}  (R^2 = {pr.statistic**2:.3f})')
print(f'Spearman rho = {sr.statistic:.3f}')
lnY = np.log(Y)
pl = stats.pearsonr(X, lnY)
print(f'Pearson r (airmass vs ln brightness) = {pl.statistic:.3f} (R^2 = {pl.statistic**2:.3f})')

# conservative significance: consecutive frames aren't independent -> use 24 hourly means
hb = np.floor(hours).astype(int)
hel = np.array([el[hb == h].mean() for h in np.unique(hb)])
hY = np.array([Y[hb == h].mean() for h in np.unique(hb)])
ph = stats.pearsonr(hel, hY)
print(f'Hourly means (n={len(hel)}): Pearson r = {ph.statistic:.3f}, p = {ph.pvalue:.2e}')

# lag-1 autocorrelation of residuals -> effective sample size
def fit_line(x, y):
    s = stats.linregress(x, y); return s, y - (s.intercept + s.slope * x)
s_lin, resid = fit_line(X, lnY)
rho1 = np.corrcoef(resid[:-1], resid[1:])[0, 1]
neff = len(D) * (1 - rho1) / (1 + rho1)
print(f'residual lag-1 autocorrelation {rho1:.3f} -> effective N ~ {neff:.0f}')

# ---------- extinction (Bouguer-Lambert-Beer): ln I = ln I0 - tau * X ----------
def tau_fit(x, y, sel=None):
    # uncertainty: residuals drift slowly (haze), so use a block jackknife over 6 x 4-hour blocks
    s = stats.linregress(x, np.log(y))
    blk = np.floor(hours[sel] / 4).astype(int) if sel is not None else np.floor(hours / 4).astype(int)
    ks = np.unique(blk)
    jk = np.array([-stats.linregress(x[blk != k], np.log(y[blk != k])).slope for k in ks])
    se = np.sqrt((len(ks) - 1) / len(ks) * ((jk - jk.mean()) ** 2).sum())
    return -s.slope, se, np.exp(s.intercept)
tauY, seY, I0 = tau_fit(X, Y)
print(f'\nFitted optical depth (luminance): tau = {tauY:.3f} +/- {seY:.3f} '
      f'({1.0857 * tauY:.3f} mag/airmass)')
taus = {}
for i, c in enumerate('RGB'):
    t_, se_, _ = tau_fit(X, RGB[:, i]); taus[c] = (t_, se_)
    print(f'  {c}: tau = {t_:.3f} +/- {se_:.3f}')
# rising vs setting branches (tests for haze changes over the day)
rising = np.gradient(el, hours) > 0
for name, m in (('sun rising (after local midnight)', rising), ('sun falling', ~rising)):
    t_, se_, _ = tau_fit(X[m], Y[m], m); print(f'  {name}: tau = {t_:.3f} +/- {se_:.3f}, n={m.sum()}')

# cloud sensitivity: thin cloud scatters light into the sky ring around the disc
sky = np.array([r['sky'] for r in D]); clear = sky < 0.05
pc = stats.pearsonr(el[clear], Y[clear]); tc = -stats.linregress(X[clear], np.log(Y[clear])).slope
print(f'cloud-free subset (sky ring < 0.05; {clear.sum()} of {len(D)} frames, {(~clear).sum()} flagged): '
      f'Pearson r = {pc.statistic:.3f} (R^2 {pc.statistic**2:.3f}), Spearman = {stats.spearmanr(el[clear], Y[clear]).statistic:.3f}, tau = {tc:.3f}')

# ---------- expected extinction ----------
# Rayleigh (Bucholtz 1995 sea-level fit) scaled by station pressure, + ozone + aerosol.
P_RATIO = 0.90           # ~700 m ASL on the Antarctic ice; polar surface pressure is low
def tau_rayleigh(lam_um):
    return 0.008569 * lam_um**-4 * (1 + 0.0113 * lam_um**-2 + 0.00013 * lam_um**-4) * P_RATIO
OZONE_DU = 280           # mid-December, Antarctic ozone mostly recovered
O3_XS = {0.46: 0.3e-21, 0.55: 3.3e-21, 0.60: 5.0e-21}   # cm^2/molecule (Chappuis band)
def tau_ozone(lam):
    return O3_XS[lam] * OZONE_DU * 2.687e16
AEROSOL_550 = (0.01, 0.04)   # typical Antarctic interior/coastal range (very clean air)
def tau_expected(lam, aer):
    return tau_rayleigh(lam) + tau_ozone(lam) + aer * (lam / 0.55) ** -1.0
for lam, name in ((0.60, 'R'), (0.55, 'G/lum'), (0.46, 'B')):
    lo, hi = (tau_expected(lam, a) for a in AEROSOL_550)
    print(f'expected tau {name} ({lam*1000:.0f} nm): {lo:.3f}..{hi:.3f}')
tau_exp_lo, tau_exp_hi = (tau_expected(0.55, a) for a in AEROSOL_550)
tau_exp_mid = 0.5 * (tau_exp_lo + tau_exp_hi)

# ---------- outputs ----------
with open(os.path.join(OUT, 'sun_brightness_vs_elevation.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['file', 'exif_time_utc', 'iso', 'exposure_s', 'usable', 'reject_reason', 'in_24h_run',
                'sun_elevation_deg', 'sun_azimuth_deg', 'airmass', 'corrected_R', 'corrected_G',
                'corrected_B', 'corrected_luminance', 'sunspot_fraction_masked', 'sun_x_px', 'sun_y_px',
                'flatfield_corrected_luminance'])
    fcl = {r['file']: Y[i] for i, r in enumerate(D)}
    for r in rows:
        w.writerow([r['file'], r['t'].isoformat(), r['iso'], r['exp'], int(r['ok']), r['reason'], int(r['in_run']),
                    f"{r['elev']:.3f}", f"{r['az']:.2f}", f"{r['X']:.4f}"] +
                   ([f"{r['Rc']:.5f}", f"{r['Gc']:.5f}", f"{r['Bc']:.5f}", f"{r['Y']:.5f}", f"{r['spot']:.4f}",
                     f"{r['cx']:.1f}", f"{r['cy']:.1f}", f"{fcl[r['file']]:.5f}" if r['file'] in fcl else '']
                    if r['ok'] else [''] * 8))

# ---------- plot ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
C_RISE, C_FALL = '#257de0', '#f47230'
norm = I0   # express brightness as a fraction of the fitted above-the-atmosphere value
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
ax.scatter(el[rising], Y[rising] / norm, s=14, c=C_RISE, alpha=0.75, linewidths=0.4, edgecolors='white',
           label='Sun climbing (≈05:20–17:20 UTC)', zorder=3)
ax.scatter(el[~rising], Y[~rising] / norm, s=14, c=C_FALL, alpha=0.75, linewidths=0.4, edgecolors='white',
           label='Sun descending', zorder=3)
eg = np.linspace(12.5, 34.5, 300); Xg = airmass(eg)
ax.plot(eg, np.exp(-tauY * Xg), color=TEXT, lw=2, zorder=4,
        label=f'Best-fit extinction curve (τ = {tauY:.3f} per airmass)')
ax.fill_between(eg, np.exp(-tau_exp_hi * Xg), np.exp(-tau_exp_lo * Xg), color='#9c9c9c', alpha=0.28, lw=0,
                zorder=1, label=f'Expected for clean Antarctic air (τ = {tau_exp_lo:.2f}–{tau_exp_hi:.2f})')
ax.plot(eg, np.exp(-tau_exp_mid * Xg), color=TEXT2, lw=1.2, ls='--', zorder=2)
ax.set_xlabel('Sun elevation above horizon (degrees)', color=TEXT, fontsize=11)
ax.set_ylabel('Corrected brightness\n(fraction of above-atmosphere value)', color=TEXT, fontsize=11)
ax.set_title('Sun disc brightness vs. elevation — Union Glacier, 15–16 Dec 2024',
             color=TEXT, fontsize=13, loc='left', pad=22)
ax.text(0, 1.02, f'{len(D)} sunspot photos (D. McKeegan), exposure- and vignetting-corrected, sunspots masked.  '
        f'Pearson r = {pr.statistic:.2f}, R² = {pr.statistic**2:.2f}',
        transform=ax.transAxes, color=TEXT2, fontsize=9)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color('#b0b0b0')
ax.tick_params(colors=TEXT2)
ax.set_xlim(12.5, 34.5)
leg = ax.legend(loc='lower right', frameon=False, fontsize=9.5)
for t in leg.get_texts(): t.set_color(TEXT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'sun_brightness_vs_elevation.png'))

# per-channel companion plot (shows reddening)
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
for i, (c, col, lab) in enumerate((('R', '#ec4647', 'Red'), ('G', '#008a17', 'Green'), ('B', '#257de0', 'Blue'))):
    t_, se_, i0 = tau_fit(X, RGB[:, i])
    ax.scatter(el, RGB[:, i] / i0, s=8, c=col, alpha=0.45, linewidths=0, zorder=3)
    ax.plot(eg, np.exp(-t_ * Xg), color=col, lw=2, zorder=4, label=f'{lab} channel: τ = {t_:.3f}')
ax.set_xlabel('Sun elevation above horizon (degrees)', color=TEXT, fontsize=11)
ax.set_ylabel('Corrected brightness\n(fraction of above-atmosphere value)', color=TEXT, fontsize=11)
ax.set_title('Per-colour attenuation: blue fades fastest, red slowest (why the low sun looks orange)',
             color=TEXT, fontsize=12, loc='left')
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.tick_params(colors=TEXT2); ax.set_xlim(12.5, 34.5)
leg = ax.legend(loc='lower right', frameon=False, fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'sun_brightness_by_colour.png'))

# time-series diagnostic (residuals over the day; would reveal clouds / drift)
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=140)
ax.plot(hours + 1.4667, 100 * (Y / (I0 * np.exp(-tauY * X)) - 1), '.', ms=3, color=C_RISE)
ax.axhline(0, color=TEXT2, lw=1)
ax.set_xlabel('Hours UTC since 00:00 on 15 Dec 2024', color=TEXT)
ax.set_ylabel('Residual from fit (%)', color=TEXT)
ax.set_title('Residuals over time (scatter not explained by elevation)', color=TEXT, loc='left')
ax.grid(True, color=GRID); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'residuals_over_time.png'))
print('\nwrote', OUT)
