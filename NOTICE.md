# Source and asset provenance

This release reorganizes the SEAM implementation into a clean, self-contained open-source package following the structure of [GeoManip-release](https://github.com/CUHKWilliam/GeoManip-release).

| Material | Origin | Notice |
| --- | --- | --- |
| SEAM compositional vocabulary, `NextGoalSolver`, RAG retrieval, and VLM prompts | SEAM (CVPR 2026), refactored from the authors' internal robotics workspace | Cleaned of hardcoded credentials, debug breakpoints, and unrelated pipelines. |
| Geometric-constraint solver lineage and workbench architecture | [GeoManip-release](https://github.com/CUHKWilliam/GeoManip-release) ([project page](https://geoconstraintmanip.github.io/)) | SEAM extends GeoManip's geometric-constraint optimization with a compositional intermediate representation and retrieval-augmented part segmentation. |
| Interactive SEAM Studio web assets | [SEAM project page](https://cuhkwilliam.github.io/seam/) | Hosted via `CUHKWilliam/seam` and bundled in `demo/` for local inspection. |
| MuJoCo / RoboSuite UR5e tabletop scenes | [RoboSuite](https://github.com/ARISE-Initiative/robosuite) & [MuJoCo](https://github.com/google-deepmind/mujoco) | Installed separately via `pip install -e ".[sim]"`. Procedural MuJoCo vessels and basket XMLs are generated locally at runtime. |
| Three.js (r170) in `demo/` | [Three.js](https://github.com/mrdoob/three.js) | MIT License. |
