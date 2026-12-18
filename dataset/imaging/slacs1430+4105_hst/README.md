# SDSS J1430+4105, Hubble

Hubble imaging of the SLACS lens SDSS J1430+4105, reduced with **PyAutoReduce** on 2026-12-17 (commit `ade5b18`, default
settings) and cut down to the region around the lens. The exposures are from the public Hubble archive.

| Folder | Data | Used by |
|---|---|---|
| `f814w` | ACS F814W mosaic of four exposures, 0.05" pixels, north up. Programme 10886. | `scripts/imaging/data_preparation/hst_acs_f814w.py` |
| `f160w` | Four WFC3/IR F160W exposures, each in its own folder, as the detector recorded them. Programme 11202. | `scripts/imaging/data_preparation/hst_wfc3_ir_f160w.py` |

- `data.fits`, `noise_map.fits`: electrons per second.
- `psf.fits`: the STScI library PSF, fitted to the telescope's focus and drizzled like the data.
- `positions.json`: two lensed images of the same part of the source, in (y, x) arcseconds.
- `info.json`: the redshifts of the lens and source.
- `f160w/manifest.json`: each exposure's pixel scales and the lens position on it. Its positions are in the frame of the
  exposures, not north up.

`dataset/imaging/slacs1430+4105` is an older reduction of the same lens, in a different orientation.
