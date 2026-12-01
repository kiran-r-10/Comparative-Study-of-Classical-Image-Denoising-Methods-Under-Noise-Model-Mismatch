# Decision guide (generated from the benchmark)

All numbers: mean PSNR in dB over every image of Set12, Kodak24 and BSD68 and the three read-noise levels. 'direct' = method told the oracle equal-variance sigma (MM-A); 'blind' = told estimate_sigma (MM-B); 'VST' = GAT -> method -> closed-form inverse.

## photon-starved (peak 1-2)

* Best combination: **bm3d + VST** (21.75 dB).
* VST helps (> +0.3 dB): wiener (+3.32), nlm (+0.59), bm3d (+1.65).
* VST about neutral (within 0.3 dB): mean, gaussian, median, wavelet.
* Blind sigma vs oracle sigma (direct): mean -1.24 dB (range -2.45 to -0.03).
* Ranking with VST: bm3d (21.75) > gaussian (21.00) > nlm (20.74) > mean (20.61) > wiener (20.31) > wavelet (17.68) > median (11.53).

## moderate (peak 5-10)

* Best combination: **bm3d + VST** (25.05 dB).
* VST helps (> +0.3 dB): median (+0.36), wiener (+1.63), nlm (+1.32), bm3d (+0.92).
* VST about neutral (within 0.3 dB): mean, gaussian, wavelet.
* Blind sigma vs oracle sigma (direct): mean -0.59 dB (range -1.02 to -0.04).
* Ranking with VST: bm3d (25.05) > nlm (23.61) > gaussian (23.14) > wiener (22.64) > mean (22.53) > wavelet (22.03) > median (21.20).

## near-Gaussian (peak 30)

* Best combination: **bm3d + VST** (28.05 dB).
* VST helps (> +0.3 dB): wiener (+0.82), nlm (+1.09), bm3d (+0.70).
* VST about neutral (within 0.3 dB): mean, gaussian, median, wavelet.
* Blind sigma vs oracle sigma (direct): mean -0.24 dB (range -0.48 to +0.01).
* Ranking with VST: bm3d (28.05) > nlm (27.00) > gaussian (25.49) > wavelet (25.49) > wiener (25.47) > mean (24.83) > median (23.90).

## Robustness (mismatch penalty, T3/T8)

* Least hurt by the noise shape: **gaussian** (mean penalty -0.02 dB); most hurt: **median** (+3.83 dB, worst setting +11.29 dB).
* Ordering by mean penalty: gaussian (-0.02) < mean (-0.02) < wavelet (+0.02) < nlm (+1.11) < bm3d (+1.35) < wiener (+1.75) < median (+3.83).

## When to trust / not trust each method

* **gaussian**: penalty -0.02 dB mean / -0.01 dB worst; VST gain -0.08 dB; use the direct pipeline on Poisson-Gaussian data.
* **mean**: penalty -0.02 dB mean / -0.01 dB worst; VST gain -0.00 dB; use the direct pipeline on Poisson-Gaussian data.
* **wavelet**: penalty +0.02 dB mean / +0.10 dB worst; VST gain -0.07 dB; use the direct pipeline on Poisson-Gaussian data.
* **nlm**: penalty +1.11 dB mean / +1.56 dB worst; VST gain +0.98 dB; use the VST pipeline on Poisson-Gaussian data.
* **bm3d**: penalty +1.35 dB mean / +2.30 dB worst; VST gain +1.17 dB; use the VST pipeline on Poisson-Gaussian data.
* **wiener**: penalty +1.75 dB mean / +2.32 dB worst; VST gain +2.14 dB; use the VST pipeline on Poisson-Gaussian data.
* **median**: penalty +3.83 dB mean / +11.29 dB worst; VST gain +0.16 dB; use the VST pipeline on Poisson-Gaussian data.
