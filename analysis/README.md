# Sun brightness vs. elevation — pipeline

Needs Python 3 with numpy, scipy, pillow, matplotlib.

    python analysis/exif_dump.py  "Sunspot Jpegs" results/intermediate/exif.json
    python analysis/parse_svg.py  TFE_poster_files/TFE_poster-overlay-v2.svg results/intermediate/svg.json
    python analysis/clock_check.py analysis results/intermediate/exif.json results/intermediate/svg.json
    python analysis/measure.py    "Sunspot Jpegs" results/intermediate/measurements.csv   # ~12 min
    python analysis/analyze.py    analysis results/intermediate/exif.json results/intermediate/measurements.csv results

- solar.py: NOAA sun-position algorithm + Kasten–Young airmass (Union Glacier, 79°46'S 82°52'W).
- clock_check.py: fits the camera clock against the poster's 24 sun positions (EXIF ≈ UTC; "+01:00" tag is wrong).
- measure.py: finds the disc, rejects frames where it's clipped, masks sunspots, samples the central 60% of the disc.
- analyze.py: exposure correction, vignetting (flat-field) correction from consecutive-frame pairs,
  correlations, extinction fit, plots, and the per-photo CSV.

## Raw (ARW) sample

`results/raw_sample_list.txt` lists 67 cloud-free frames spread over the full elevation range (plus test shots).
They were fetched from Dave's public raw folder by file ID (IDs from the folder's
`https://drive.google.com/embeddedfolderview?id=<folder id>` page, downloaded with
`https://drive.usercontent.google.com/download?id=<file id>&export=download&confirm=t`) into `raw_sample/`.

    pip install rawpy
    python analysis/raw_analysis.py raw_sample results/sun_brightness_vs_elevation.csv results
    python analysis/clock_fit.py analysis results/intermediate/exif.json results/intermediate/svg.json \
        results/sun_brightness_vs_elevation.csv results/intermediate/measurements.csv
