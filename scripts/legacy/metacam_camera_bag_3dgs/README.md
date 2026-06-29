# Legacy MetaCam Camera.bag 3DGS Pipeline

This folder keeps the old FastLIO `camera.bag` / fisheye split / FastGS /
DN-Splatter / blur-ablation scripts for reference only.

The active path is now:

```bash
scripts/run_arcore_colmap.sh <ARCoreCapture_dir>
scripts/run_arcore_splatfacto.sh <ARCoreCapture_dir>
```

Do not add new main-flow commands here.
