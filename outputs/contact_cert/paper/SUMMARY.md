# Contact-Ready + Honest Certificates — experiment summary
## Synthetic GT
| object | ap | best_f1 | visual_chamfer | all_support_ang | cert_support_ang | uncert_support_ang | collision_support_ang | certified_frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 0.9964 | 0.9865 | 0.0075 | 15.7112 | 14.7553 | 20.5504 | 8.8393 | 0.9385 |
| box | 0.9961 | 0.9685 | 0.0151 | 22.0995 | 23.4171 | 15.7693 | 18.0999 | 0.8732 |
| cylinder | 0.9985 | 0.9924 | 0.0094 | 15.5287 | 15.2838 | 18.7652 | 8.9181 | 0.9476 |
| cone | 0.9988 | 0.9988 | 0.0138 | 68.1971 | 68.1262 | 77.2274 | 67.8851 | 0.9952 |
| torus | 0.9932 | 0.9789 | 0.0052 | 14.0316 | 13.2882 | 15.4158 | 10.6491 | 0.9166 |
| icosahedron | 0.9973 | 0.9863 | 0.0065 | 15.9133 | 15.4420 | 17.9663 | 9.1373 | 0.8977 |

## ScanNet scene0000_00
- certificate AP: 0.9159
- best F1: 0.8925
- certified frac: 0.7660

## Buddha (real COLMAP+MVS+Poisson)
- cameras: 61
- certified frac: 0.9434
- cloud points: 867966
