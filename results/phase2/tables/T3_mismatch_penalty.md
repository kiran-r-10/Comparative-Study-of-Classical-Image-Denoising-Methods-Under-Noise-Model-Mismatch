# T3. Mismatch penalty PSNR(X0) - PSNR(MM-A) in dB (positive = hurt by signal-dependent noise)

Paired per image and setting. 'worst setting' = largest mean penalty over the 15 (peak, read noise) settings.

| method   |   peak 1 |   peak 2 |   peak 5 |   peak 10 |   peak 30 |   mean |   worst setting |   % images > 0 |
|:---------|---------:|---------:|---------:|----------:|----------:|-------:|----------------:|---------------:|
| mean     |    -0.03 |    -0.01 |    -0.02 |     -0.02 |     -0.03 |  -0.02 |           -0.01 |          39.36 |
| gaussian |    -0.04 |    -0.02 |    -0.02 |     -0.02 |     -0.03 |  -0.02 |           -0.01 |          40.77 |
| median   |    10.95 |     5.87 |     1.71 |      0.53 |      0.10 |   3.83 |           11.29 |          97.82 |
| wiener   |     2.31 |     2.26 |     1.85 |      1.43 |      0.88 |   1.75 |            2.32 |         100.00 |
| wavelet  |    -0.01 |    -0.01 |     0.01 |      0.04 |      0.09 |   0.02 |            0.10 |          61.35 |
| nlm      |     0.59 |     0.93 |     1.53 |      1.40 |      1.11 |   1.11 |            1.56 |          99.74 |
| bm3d     |     2.29 |     1.65 |     1.14 |      0.92 |      0.72 |   1.35 |            2.30 |          99.17 |
