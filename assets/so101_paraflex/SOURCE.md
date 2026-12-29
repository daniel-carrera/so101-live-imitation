# Source of the SO-101 + Paraflex model files

Copied from https://github.com/FrederikHasecke/paraflex-gripper at commit 81a2b55 (2026-12-26),
directory `simulation/`: `so101_paraflex.urdf` and the meshes it references under `assets/`.
The SO-101 meshes in it come from TheRobotStudio/SO-ARM100 at a758567 (see NOTICE.paraflex).
Licence: Apache-2.0 (LICENSE.paraflex, NOTICE.paraflex, copied from the repository root).

Nothing from that repository is executed; the files are unmodified.

The meshes (`assets/**/*.stl`, about 14 MB) are kept on disk only, not in git. To restore them:

    git clone https://github.com/FrederikHasecke/paraflex-gripper /tmp/paraflex-gripper
    git -C /tmp/paraflex-gripper checkout 81a2b55
    cp -R /tmp/paraflex-gripper/simulation/assets/so101 /tmp/paraflex-gripper/simulation/assets/paraflex assets/so101_paraflex/assets/

Used by `live_imitation/arm_model.py` (geometry) and `live_imitation/push_view.py` (drawing).
