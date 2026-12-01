# T9. Assumed sigma relative to sigma_eq: blind estimate (B) and read-noise only (C)

1 = same as the oracle equal-variance level (A). B < 1: estimate_sigma (MAD of the finest wavelet band) under-estimates the average PG noise level.

|   peak |   ratio_blind sr=0 |   ratio_blind sr=5 |   ratio_blind sr=10 |   ratio_read sr=0 |   ratio_read sr=5 |   ratio_read sr=10 |
|-------:|-------------------:|-------------------:|--------------------:|------------------:|------------------:|-------------------:|
|  1.000 |              0.861 |              0.821 |               0.822 |             0.006 |             0.030 |              0.060 |
|  2.000 |              0.886 |              0.873 |               0.874 |             0.009 |             0.043 |              0.085 |
|  5.000 |              0.900 |              0.899 |               0.903 |             0.013 |             0.067 |              0.133 |
| 10.000 |              0.908 |              0.911 |               0.917 |             0.019 |             0.095 |              0.187 |
| 30.000 |              0.929 |              0.935 |               0.948 |             0.033 |             0.163 |              0.313 |
