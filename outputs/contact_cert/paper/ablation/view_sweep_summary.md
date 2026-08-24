# Certificate robustness to view count (synthetic GT, mean over 6 shapes)

Fewer orbit cameras -> less multi-view support evidence; certificate AP degrades gracefully rather than collapsing, and the certified fraction shrinks (more of the surface is honestly flagged uncertified) as views drop, which is the intended honest-abstention behavior.

| n_cameras | mean AP | mean best-F1 | mean certified frac |
|---:|---:|---:|---:|
| 6 | 0.995 | 0.989 | 0.852 |
| 10 | 0.997 | 0.990 | 0.902 |
| 14 | 0.997 | 0.984 | 0.915 |
| 18 | 0.997 | 0.985 | 0.928 |
| 24 | 0.996 | 0.986 | 0.950 |
