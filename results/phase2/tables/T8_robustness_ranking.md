# T8. Robustness ranking (1 = least hurt by the noise-model mismatch)

Ranks by mean and worst-case mismatch penalty (T3). A small penalty means robust to the noise SHAPE; 'PSNR MM-A' says how good the method is in absolute terms.

| method   |   mean penalty |   worst penalty |   PSNR MM-A |   PSNR MM-B |   PSNR VST |   VST gain |   rank (mean) |   rank (worst) |   rank PSNR MM-A | best pipeline   |
|:---------|---------------:|----------------:|------------:|------------:|-----------:|-----------:|--------------:|---------------:|-----------------:|:----------------|
| gaussian |          -0.02 |           -0.01 |       22.83 |       22.77 |      22.76 |      -0.08 |             1 |              1 |                2 | direct          |
| mean     |          -0.02 |           -0.01 |       22.23 |       22.11 |      22.22 |      -0.00 |             2 |              2 |                3 | direct          |
| wavelet  |           0.02 |            0.10 |       21.05 |       19.63 |      20.98 |      -0.07 |             3 |              3 |                5 | direct          |
| nlm      |           1.11 |            1.56 |       22.16 |       21.07 |      23.14 |       0.98 |             4 |              4 |                4 | VST             |
| bm3d     |           1.35 |            2.30 |       23.16 |       21.82 |      24.33 |       1.17 |             5 |              5 |                1 | VST             |
| wiener   |           1.75 |            2.32 |       20.13 |       18.75 |      22.28 |       2.14 |             6 |              6 |                6 | VST             |
| median   |           3.83 |           11.29 |       17.72 |       17.68 |      17.87 |       0.16 |             7 |              7 |                7 | VST             |
