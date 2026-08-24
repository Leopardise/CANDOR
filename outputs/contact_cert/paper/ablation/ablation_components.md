# Certificate component ablation (synthetic GT, mean over 6 shapes)

Component arrays computed once per shape from cached `pred_mesh.ply` / `visible_cloud.ply` / `cameras.json` (no GPU, no retraining); only the linear combination weights change.

| Ablation | mean AP | mean best-F1 | mean thr* |
|---|---:|---:|---:|
| support_only | 0.997 | 0.971 | 0.30 |
| density_only | 0.969 | 0.982 | 0.37 |
| normal_only | 0.964 | 0.980 | 0.30 |
| freespace_only | 0.935 | 0.001 | 0.30 |
| no_freespace | 0.997 | 0.986 | 0.48 |
| full | 0.997 | 0.985 | 0.33 |

## Per-shape detail

| shape | support_only (AP) | density_only (AP) | normal_only (AP) | freespace_only (AP) | no_freespace (AP) | full (AP) |
|---|---:|---:|---:|---:|---:|---:|
| sphere | 0.997 | 0.966 | 0.982 | 0.931 | 0.997 | 0.996 |
| box | 0.996 | 0.930 | 0.934 | 0.859 | 0.996 | 0.996 |
| cylinder | 0.999 | 0.984 | 0.991 | 0.975 | 0.999 | 0.999 |
| cone | 0.999 | 0.998 | 0.997 | 0.998 | 0.999 | 0.999 |
| torus | 0.994 | 0.970 | 0.900 | 0.913 | 0.995 | 0.993 |
| icosahedron | 0.997 | 0.964 | 0.983 | 0.937 | 0.997 | 0.997 |
