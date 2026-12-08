# Benchmark logs

Raw output of `scripts/evaluate.py` behind the numbers in the main README. Data: OpenStreetView-5M
test split, shard `test/0000.tar` (1,000 photos) from huggingface.co/datasets/osv5m/osv5m-wds. CPU only.

- `tuning_300_ablation.txt`: 300 photos (seed 0) used to pick defaults. `mv_*` = multi-view embedding,
  `*_center` = weighted region centre, `*_refined` = continuous pin search, `sc{w}` = StreetCLIP prior weight w.
  (Older estimator names: `mv_refined` was then the app default.)
- `heldout_700.txt`: the other 700 photos, final configuration, no tuning on them.
- `nature_crops_120.txt`: 120 photos cropped to the top 45% of the frame (vegetation, hills, sky; road removed).
