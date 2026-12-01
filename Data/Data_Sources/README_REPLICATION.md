# Source data for the writing-sample replication package

Updated 15 October 2026. These are the raw files the build scripts in `../../USSR_Analysis/Replication_Package/build/` read. They are unmodified; each build script checks them against the SHA-256 checksums below.

| File | Source | Used for | SHA-256 |
|---|---|---|---|
| `disagg.sovieteventdata.zip` | Beissinger, Soviet demonstrations and mass violent events, 1987-1992 (mbeissinger.scholar.princeton.edu) | Domestic mobilization; republic panels | d14bf412ab5b2e96d484e98f52d51619b455bec99255277f47cc556c616b4998 |
| `PhoenixBLN-SWB_1979-2019.csv` | Cline Center Historical Phoenix Event Data v1.3.0, BBC Summary of World Broadcasts (Illinois Data Bank IDB-2796521) | Legal and bloc channels; SWB output | 2fe423eeecd3233d24fe444073d0cc68c0495ba49af95999239f46e2bae06714 |
| `PhoenixNYT_1945-2005.csv` | Same, New York Times | Second observer | 36f8abf471de066fc905f7ae6f940f59bea0e1c48a8860b172d10d02c4c842f4 |
| `PhoenixWSJ_1945-2006.csv` | Same, Wall Street Journal | Second observer | ddff0b1411f86c2745a299177401751fe468b0d03aa47909c4f994efbc136afe |
| `mmALL_073120_csv.csv` | Mass Mobilization v16 (Clark & Regan, Harvard Dataverse doi:10.7910/DVN/HTTWYL) | Cross-check only | 5906226e24c9892482b0b9133b0b36519e5f7b833b036c7c2fab8bba6e431a9d |
| `Francisco/` (12 country files + codebook) | Francisco, European Protest and Coercion Data, 1980-1995 (ronfran.ku.edu) | Bloc states and Western controls | see `Francisco/SHA256SUMS.txt` |

This folder holds only the files above; files the package did not use were removed on 15 October 2026.
