# Environment report 20261116

Status: `INSTALL_BLOCKED`

LIBERO-plus commit: `ce59d7eb5b5d5ac20b922f4c11769b0da870113d`
Python: `/srv/wam/user/LIBERO-plus/.venv/bin/python`
PyTorch: `2.5.1+cpu`
MuJoCo: `2.3.7`
robosuite: `1.4.0`
BDDL: `1.0.1`

The existing ImageMagick sysroot was used through `MAGICK_HOME` and `LD_LIBRARY_PATH`. The rendering smoke passed on GPU 3. The current environment has CPU PyTorch and does not provide a verified frozen Cosmos inference runtime. Official Spatial demonstration acquisition is blocked by the Box URL returning HTTP 404 and Hugging Face API timeout. No collection started.
