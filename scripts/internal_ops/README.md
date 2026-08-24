# Internal ops scripts

These scripts are specific to the authors' own compute cluster (host mounting,
GPU-host selection across a private multi-node setup, remote-mount refresh,
one-off environment bootstrap on a particular GH200 node). They are **not**
needed to reproduce any result in the paper and will not work outside that
private environment (they reference internal hostnames and mount paths).

They're kept here only for the authors' own reference/transparency. If you're
trying to reproduce CANDOR's results, start from the top-level `README.md`
and `scripts/01_extract_frames.sh` .. `scripts/20_contact_sheet.py` /
`scripts/baselines/` instead.
