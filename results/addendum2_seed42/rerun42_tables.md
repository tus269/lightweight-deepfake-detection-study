# Addendum 2 — seed 42 with the current code (exploratory)

| model         |   FFpp_test |   CelebDFv2 |   DFDC |   DFDCP |   ood3 |
|:--------------|------------:|------------:|-------:|--------:|-------:|
| E0@best       |       97.4  |       84.04 |  73.59 |   77.99 |  78.54 |
| E0-old@best   |       97.4  |       84.04 |  73.59 |   78    |  78.54 |
| E0-cur@best   |       97.97 |       80.9  |  72.01 |   71.64 |  74.85 |
| KD@best       |       97.77 |       82    |  74.88 |   78.11 |  78.33 |
| KD-old@best   |       97.77 |       82    |  74.88 |   78.11 |  78.33 |
| KD-cur@best   |       97.66 |       84.83 |  74.65 |   75.91 |  78.46 |
| E0@final      |       97.48 |       83.32 |  73.24 |   76.82 |  77.79 |
| E0-old@final  |       97.48 |       83.32 |  73.24 |   76.82 |  77.79 |
| E0-cur@final  |       97.53 |       82.27 |  73.07 |   75.58 |  76.97 |
| KD@final      |       97.77 |       82    |  74.88 |   78.11 |  78.33 |
| KD-old@final  |       97.77 |       82    |  74.88 |   78.11 |  78.33 |
| KD-cur@final  |       97.66 |       84.83 |  74.65 |   75.91 |  78.46 |
| E0#s123@best  |       98.13 |       77.33 |  72.12 |   76.51 |  75.32 |
| E0#s456@best  |       97.43 |       74.87 |  71.08 |   78.41 |  74.79 |
| E0#s789@best  |       97.64 |       77.09 |  72.28 |   77.08 |  75.48 |
| E0#s2026@best |       97.76 |       80.3  |  73.29 |   74.05 |  75.88 |
| KD#s123@best  |       98.12 |       84.33 |  74.56 |   78.05 |  78.98 |
| KD#s456@best  |       97.8  |       84.65 |  75.44 |   76.69 |  78.93 |
| KD#s789@best  |       97.69 |       82.62 |  73.52 |   77.06 |  77.73 |
| KD#s2026@best |       97.77 |       85.05 |  74.93 |   78.45 |  79.47 |

- scoring E0-old - E0 (legacy): {'diff': 0.0013730268868812345, 'reproduced': True}
- scoring KD-old - KD (legacy): {'diff': -0.00037678915620631415, 'reproduced': True}
- code effect E0-cur - E0-old: -3.7
- code effect KD-cur - KD-old: 0.13
- code-effect reading: code-version effect (earlier code favoured seed-42 E0)
- KD − E0 seed 42: current code 3.617327484229847, earlier code -0.21120502002209207
- confirmatory KD − E0 per seed: {123: 3.660485937365479, 456: 4.13959602385475, 789: 2.249196860973143, 2026: 3.5973149638132327}
- five-seed KD − E0: +3.45 [2.78, 4.13] (above margin)
