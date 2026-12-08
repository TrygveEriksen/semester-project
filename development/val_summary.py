"""Print headline + per-class val metrics from a NuRec metrics.yaml."""
import sys, yaml
m = yaml.safe_load(open(sys.argv[1]))["aggregated_metrics"]
keys = ["test/psnr", "test/ssim", "test/lpips"] + [f"test/cpsnr/{c}" for c in
        ("road", "sidewalk", "building", "vegetation", "terrain", "sky", "car", "person")]
for k in keys:
    v = m.get(k)
    if isinstance(v, dict):
        v = v.get("value", v.get("mean", v))
    print(f"{k:28s} {v}")
