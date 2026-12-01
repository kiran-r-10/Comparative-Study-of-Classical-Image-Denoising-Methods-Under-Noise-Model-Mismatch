# Parameter-policy tuning (Set12, matched AWGN, mean PSNR)

Best candidate per method and noise level:

|   sigma_255 | gaussian          | mean    | median   | nlm         | wavelet         | wiener   |
|------------:|:------------------|:--------|:---------|:------------|:----------------|:---------|
|           5 | filter_sigma=0.5  | size=3  | size=3   | h=0.8*sigma | BayesShrink,db4 | size=3   |
|          10 | filter_sigma=0.5  | size=3  | size=3   | h=0.8*sigma | BayesShrink,db4 | size=3   |
|          15 | filter_sigma=0.75 | size=3  | size=3   | h=0.8*sigma | BayesShrink,db4 | size=5   |
|          25 | filter_sigma=1.0  | size=3  | size=3   | h=0.6*sigma | BayesShrink,db4 | size=5   |
|          35 | filter_sigma=1.0  | size=3  | size=5   | h=0.6*sigma | BayesShrink,db4 | size=5   |
|          50 | filter_sigma=1.5  | size=5  | size=5   | h=0.6*sigma | BayesShrink,db4 | size=7   |
|          75 | filter_sigma=2.0  | size=7  | size=7   | h=0.6*sigma | BayesShrink,db1 | size=9   |
|         100 | filter_sigma=2.5  | size=7  | size=9   | h=0.8*sigma | BayesShrink,db1 | size=9   |
|         150 | filter_sigma=3.0  | size=11 | size=11  | h=1.2*sigma | BayesShrink,db1 | size=9   |

Its mean PSNR (dB):

|   sigma_255 |   gaussian |   mean |   median |   nlm |   wavelet |   wiener |
|------------:|-----------:|-------:|---------:|------:|----------:|---------:|
|           5 |      34.54 |  28.6  |    30.2  | 37.09 |     36.01 |    36.68 |
|          10 |      30.78 |  28.16 |    29.07 | 33.31 |     31.69 |    32.15 |
|          15 |      28.73 |  27.53 |    27.8  | 31.2  |     29.43 |    29.59 |
|          25 |      26.49 |  26.01 |    25.45 | 28.65 |     26.82 |    26.75 |
|          35 |      25.21 |  24.49 |    24    | 26.91 |     25.22 |    24.95 |
|          50 |      23.95 |  23.29 |    22.71 | 24.97 |     23.59 |    23.34 |
|          75 |      22.58 |  21.96 |    21.4  | 22.79 |     21.68 |    21.66 |
|         100 |      21.69 |  21.07 |    20.53 | 21.52 |     20.79 |    20.56 |
|         150 |      20.5  |  19.97 |    19.31 | 20.13 |     19.67 |    18.74 |
