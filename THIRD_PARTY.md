# Files not covered by the MIT licence

The MIT licence in `LICENSE` covers the HELIOS code and the models trained only
on simulated or synthetic data. The files below have their own terms.

## Made from the Stanford recordings: CC BY-NC-SA 4.0

Credit required, no commercial use, share alike:
https://creativecommons.org/licenses/by-nc-sa/4.0/

- `models/linear_real.npz`, `models/tcn_real.pt`, `models/tcn_real230.pt`, `models/tcn_real305.pt`: trained on the recordings
- `web/wave.js`, and the measured values `STRIP` and `RUNS` in `web/app.js`: reduced extracts
- `tcn/explore_outputs/`: plots of the recordings

Source: Akoush, Vignat, Finley, Chung and Ihme, Thermoacoustic Instability
Experimental Dataset, Stanford Digital Repository,
https://doi.org/10.25740/fs912pm2448

The website shows these extracts, so do not use it commercially without
replacing them.

## Libraries and fonts

| Files | Licence |
|---|---|
| `web/vendor/three-0.187.min.js` | MIT, `web/vendor/three-LICENSE.txt` |
| `web/vendor/lenis-1.3.32.min.js` | MIT, `web/vendor/lenis-LICENSE.txt` |
| `web/fonts/anybody.woff2` | SIL Open Font License, `web/fonts/anybody-OFL.txt` |
| `web/fonts/public-sans.woff2` | SIL Open Font License, `web/fonts/public-sans-OFL.txt` |
