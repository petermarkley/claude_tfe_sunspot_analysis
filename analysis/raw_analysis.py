"""Per-colour extinction from Sony ARW raw files (linear sensor data, no JPEG colour processing),
and a direct comparison with the JPEG-derived values for the same frames.

Usage: python raw_analysis.py <raw_dir> <results.csv> <out_dir>
"""
import sys, os, csv
import numpy as np
import rawpy
from scipy import ndimage as ndi, stats
from multiprocessing import Pool

R_SAMPLE, SPOT_THRESH, SPOT_GROW = 0.6, 0.94, 6


def measure(path):
    with rawpy.imread(path) as r:
        raw = r.raw_image_visible.astype(np.float32)
        pat = r.raw_pattern
        black = np.array(r.black_level_per_channel, float)
        white = r.white_level
    # split the 2x2 Bayer mosaic into colour planes (each ~half resolution, like the JPEG pass)
    planes = {}
    for dy in (0, 1):
        for dx in (0, 1):
            ci = pat[dy, dx]
            planes.setdefault(ci, []).append(raw[dy::2, dx::2] - black[ci])
    Rp = planes[0][0]; Gp = 0.5 * (planes[1][0] + planes[3][0]); Bp = planes[2][0]
    clip = (raw.max() >= white - 1)
    lum = Rp + Gp + Bp
    H, W = lum.shape
    peak = np.percentile(lum, 99.9)
    mask = lum > 0.5 * peak
    lab, n = ndi.label(mask)
    k = int(np.argmax(ndi.sum(mask, lab, range(1, n + 1)))) + 1
    disc = lab == k
    ys, xs = np.nonzero(disc)
    cy, cx, R = ys.mean(), xs.mean(), np.sqrt(disc.sum() / np.pi)
    # work in a crop around the disc for speed
    pad = int(R * 1.2)
    y0, y1, x0, x1 = max(0, int(cy) - pad), min(H, int(cy) + pad), max(0, int(cx) - pad), min(W, int(cx) + pad)
    sl = (slice(y0, y1), slice(x0, x1))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - cy, xx - cx) / R
    L = lum[sl]
    inner = rr < 0.95
    bins = np.linspace(0, 0.95, 39)
    idx = np.digitize(rr[inner], bins) - 1
    lv = L[inner]
    prof = np.array([np.median(lv[idx == i]) for i in range(len(bins) - 1)])
    expected = np.interp(rr, 0.5 * (bins[1:] + bins[:-1]), prof)
    spots = (np.where(inner, L / np.maximum(expected, 1), 1) < SPOT_THRESH) & inner
    spots = ndi.binary_dilation(spots, iterations=SPOT_GROW)
    sample = (rr < R_SAMPLE) & ~spots
    return dict(file=os.path.basename(path).replace('.ARW', '.jpg'), clip=int(clip),
                R=float(Rp[sl][sample].mean()), G=float(Gp[sl][sample].mean()), B=float(Bp[sl][sample].mean()),
                spot=float(spots[rr < R_SAMPLE].mean()), cx=2 * cx, cy=2 * cy)


def main():
    raw_dir, res_csv, out = sys.argv[1:4]
    files = sorted(os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith('.ARW'))
    with Pool() as p:
        M = {m['file']: m for m in p.map(measure, files)}
    rows = {x['file']: x for x in csv.DictReader(open(res_csv))}
    print(f'{len(M)} raw frames measured; any clipped: {any(m["clip"] for m in M.values())}')

    # tone check: test shots at 1/100 s vs 1/125 s (ISO 200), 3 min apart
    if all(f in M for f in ('DSC08780.jpg', 'DSC08781.jpg', 'DSC08782.jpg')):
        for c in 'RGB':
            a = (M['DSC08780.jpg'][c] + M['DSC08781.jpg'][c]) / 2; b = M['DSC08782.jpg'][c]
            print(f'  raw {c}: 1/100 vs 1/125 ratio = {a / b:.3f} (ideal 1.250)')

    F = [f for f in M if rows[f]['in_24h_run'] == '1' and rows[f]['usable'] == '1']
    F.sort(key=lambda f: rows[f]['exif_time_utc'])
    X = np.array([float(rows[f]['airmass']) for f in F]); el = np.array([float(rows[f]['sun_elevation_deg']) for f in F])
    exp_k = np.array([(200 / 125) / (float(rows[f]['iso']) * float(rows[f]['exposure_s'])) for f in F])
    # flat field: reuse the luminance vignetting correction from the full JPEG analysis (optical, ~colour-neutral)
    flat = np.array([np.log(float(rows[f]['corrected_luminance']) / float(rows[f]['flatfield_corrected_luminance']))
                     for f in F])
    print(f'{len(F)} frames in the 24 h run; elevation {el.min():.1f}..{el.max():.1f}')

    def tau(v):
        s = stats.linregress(X, np.log(v) - flat)
        res = np.log(v) - flat - (s.intercept + s.slope * X)
        # jackknife over 6 four-hour blocks
        t0 = np.array([np.datetime64(rows[f]['exif_time_utc']) for f in F])
        blk = ((t0 - t0[0]) / np.timedelta64(4, 'h')).astype(int)
        jk = np.array([-stats.linregress(X[blk != k], (np.log(v) - flat)[blk != k]).slope for k in np.unique(blk)])
        se = np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum())
        return -s.slope, se, s.rvalue, np.exp(s.intercept), res.std()

    out_rows = []
    print('\nper-colour extinction tau (per airmass), same frames:')
    print('            raw sensor           JPEG (sRGB-linearised)   expected (clean Antarctic air)')
    expected = {'R': '0.11-0.14 (600 nm)', 'G': '0.12-0.15 (550 nm)', 'B': '0.20-0.23 (460 nm)'}
    fits = {}
    for c in 'RGB':
        raw_v = np.array([M[f][c] for f in F]) * exp_k
        jpg_v = np.array([float(rows[f][f'corrected_{c}']) for f in F])
        tr = tau(raw_v); tj = tau(jpg_v); fits[c] = (raw_v, tr)
        print(f'  {c}:  {tr[0]:.3f} ± {tr[1]:.3f} (r={tr[2]:+.3f})   {tj[0]:.3f} ± {tj[1]:.3f} (r={tj[2]:+.3f})   {expected[c]}')
        # JPEG vs raw: if the JPEG pipeline were linear per channel, ln(jpg) vs ln(raw) slope = 1
        s = stats.linregress(np.log(raw_v), np.log(jpg_v))
        print(f'       JPEG-vs-raw log-log slope = {s.slope:.3f} (1.000 = JPEG faithfully linear in this channel)')
    # colour ratios (independent of flat field and exposure)
    for a, b in (('B', 'R'), ('G', 'R')):
        rv = fits[a][0] / fits[b][0]
        s = stats.linregress(X, np.log(rv))
        print(f'  raw {a}/{b} ratio: d ln / d airmass = {s.slope:.3f} (r={s.rvalue:+.3f})')
    # broadband: sum of raw channels
    tot = sum(fits[c][0] for c in 'RGB')
    tt = tau(tot)
    print(f'  raw R+G+B total: tau = {tt[0]:.3f} ± {tt[1]:.3f}; Pearson r(elev, brightness) = '
          f'{stats.pearsonr(el, np.exp(np.log(tot) - flat)).statistic:.3f}')

    with open(os.path.join(out, 'raw_sample_measurements.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'exif_time_utc', 'sun_elevation_deg', 'airmass', 'raw_R', 'raw_G', 'raw_B',
                    'flatfield_log_correction', 'sunspot_fraction_masked'])
        for i, f in enumerate(F):
            w.writerow([f.replace('.jpg', '.ARW'), rows[f]['exif_time_utc'], f'{el[i]:.3f}', f'{X[i]:.4f}',
                        *(f'{fits[c][0][i]:.2f}' for c in 'RGB'), f'{flat[i]:.5f}', f"{M[f]['spot']:.4f}"])

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
    eg = np.linspace(12.5, 34.5, 300)
    import importlib.util
    spec = importlib.util.spec_from_file_location('solar', os.path.join(os.path.dirname(__file__), 'solar.py'))
    solar = importlib.util.module_from_spec(spec); spec.loader.exec_module(solar)
    Xg = solar.airmass(eg)
    for c, col, name in (('R', '#ec4647', 'Red'), ('G', '#008a17', 'Green'), ('B', '#257de0', 'Blue')):
        v, (t_, se_, r_, i0, _) = fits[c]
        ax.scatter(el, np.exp(np.log(v) - flat) / i0, s=22, c=col, alpha=0.8, linewidths=0.5, edgecolors='white', zorder=3)
        ax.plot(eg, np.exp(-t_ * Xg), color=col, lw=2, zorder=4, label=f'{name} (raw sensor): τ = {t_:.3f} ± {se_:.3f}')
    ax.set_xlabel('Sun elevation above horizon (degrees)', color=TEXT, fontsize=11)
    ax.set_ylabel('Brightness\n(fraction of above-atmosphere value)', color=TEXT, fontsize=11)
    ax.set_title('Per-colour attenuation from raw sensor data', color=TEXT, fontsize=13, loc='left', pad=20)
    ax.text(0, 1.015, f'{len(F)} cloud-free ARW frames, exposure- and vignetting-corrected, sunspots masked',
            transform=ax.transAxes, color=TEXT2, fontsize=9)
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.tick_params(colors=TEXT2); ax.set_xlim(12.5, 34.5)
    ax.legend(loc='lower right', frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'raw_brightness_by_colour.png'))


if __name__ == '__main__':
    main()
