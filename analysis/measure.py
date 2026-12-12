"""Measure the sun's disc brightness in each photo.

For each JPEG:
  1. Decode at half resolution (fast DCT-scaled decode; disc is ~380 px across).
  2. Find the sun's disc (largest bright blob), its centre and radius.
  3. Flag frames where the disc touches the frame edge (sun partly out of frame).
  4. Build a robust radial limb-darkening profile (median per radius bin), then flag
     sunspot pixels as those noticeably darker than the profile at their radius, and
     grow that mask to cover penumbrae.
  5. Average the remaining pixels inside 0.6 R (avoids the steep limb) per channel,
     both as raw 8-bit values and as sRGB-linearised values.
  6. Also record the sky level in an annulus 1.15-1.5 R (thin cloud scatters light there).

Usage: python measure.py <photo_dir> <out_csv> [--debug <file> <png>]
"""
import sys, os, csv
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool

R_SAMPLE = 0.6        # sample radius as a fraction of disc radius
SPOT_THRESH = 0.94    # pixel / limb profile below this -> sunspot
SPOT_GROW = 6         # px (half-res) dilation of the sunspot mask


def srgb_to_linear(v):
    v = np.asarray(v, float) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def load(path):
    im = Image.open(path)
    im.draft('RGB', (im.size[0] // 2, im.size[1] // 2))
    return np.asarray(im.convert('RGB'), dtype=np.float32)


def analyse(path, want_debug=False):
    a = load(path)
    H, W, _ = a.shape
    lum = a.mean(axis=2)
    res = dict(file=os.path.basename(path), ok=0, reason='')
    peak = np.percentile(lum, 99.9)
    if peak < 40:
        res['reason'] = 'no sun'
        return res
    mask = lum > 0.5 * peak
    lab, n = ndi.label(mask)
    if n == 0:
        res['reason'] = 'no sun'
        return res
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    disc = lab == k
    ys, xs = np.nonzero(disc)
    area = disc.sum()
    cy, cx = ys.mean(), xs.mean()
    R = np.sqrt(area / np.pi)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    res.update(cx=2 * cx, cy=2 * cy, R=2 * R, bbox_w=2 * (x1 - x0 + 1), bbox_h=2 * (y1 - y0 + 1))
    edge = min(y0, x0, H - 1 - y1, W - 1 - x1)
    res['edge_margin'] = 2 * edge
    # circularity: a clipped disc has bbox dims smaller than 2R in one direction
    circ = min(x1 - x0 + 1, y1 - y0 + 1) / (2 * R)
    res['circularity'] = circ
    if edge < 3 or circ < 0.97:
        res['reason'] = 'disc clipped by frame edge'
        return res

    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy - cy, xx - cx) / R
    inner = rr < 0.95
    # robust limb-darkening profile from median in radial bins
    bins = np.linspace(0, 0.95, 39)
    idx = np.digitize(rr[inner], bins) - 1
    lv = lum[inner]
    prof = np.array([np.median(lv[idx == i]) if np.any(idx == i) else np.nan for i in range(len(bins) - 1)])
    centers = 0.5 * (bins[1:] + bins[:-1])
    good = ~np.isnan(prof)
    expected = np.interp(rr, centers[good], prof[good])
    ratio = np.where(inner, lum / np.maximum(expected, 1), 1)
    spots = (ratio < SPOT_THRESH) & inner
    spots = ndi.binary_dilation(spots, iterations=SPOT_GROW)
    sample = (rr < R_SAMPLE) & ~spots
    core = rr < R_SAMPLE
    res['spot_frac_in_sample'] = float(spots[core].mean())
    px = a[sample]
    res['n_px'] = int(sample.sum())
    res['sat_frac'] = float((a[core] >= 254).any(axis=1).mean())
    for i, c in enumerate('RGB'):
        res[f'{c}_8bit'] = float(px[:, i].mean())
        res[f'{c}_lin'] = float(srgb_to_linear(px[:, i]).mean())
    # brightness of the very centre, robust: median luminance inside 0.6R w/o spots
    res['lum8_median'] = float(np.median(lum[sample]))
    # sky ring (scattered light from thin cloud / haze)
    ring = (rr > 1.15) & (rr < 1.5)
    res['sky_8bit'] = float(lum[ring].mean()) if ring.any() else np.nan
    res['dark_8bit'] = float(np.median(lum[rr > 3])) if (rr > 3).any() else np.nan
    res['ok'] = 1
    if want_debug:
        return res, a, spots, sample, (cx, cy, R)
    return res


def debug_png(path, out):
    res, a, spots, sample, (cx, cy, R) = analyse(path, want_debug=True)
    pad = int(R * 1.1)
    y0, x0 = int(cy) - pad, int(cx) - pad
    crop = a[y0:y0 + 2 * pad, x0:x0 + 2 * pad].copy()
    s = spots[y0:y0 + 2 * pad, x0:x0 + 2 * pad]
    m = sample[y0:y0 + 2 * pad, x0:x0 + 2 * pad]
    # stretch contrast to make spots visible, tint excluded spots red, sample area green edge
    lo, hi = np.percentile(crop[m], [1, 99])
    vis = np.clip((crop - lo * 0.8) / (hi - lo * 0.8) * 255, 0, 255)
    vis[s] = 0.5 * vis[s] + np.array([127, 0, 0])
    edge = m ^ ndi.binary_erosion(m, iterations=2)
    vis[edge] = [0, 255, 0]
    Image.fromarray(vis.astype(np.uint8)).save(out)
    print(res)


def main():
    if sys.argv[1] == '--debug':
        debug_png(sys.argv[2], sys.argv[3])
        return
    d, out = sys.argv[1], sys.argv[2]
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.jpg'))
    with Pool() as p:
        rows = p.map(analyse, files, chunksize=8)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'file', k))
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'measured,', sum(r['ok'] for r in rows), 'usable')


if __name__ == '__main__':
    main()
