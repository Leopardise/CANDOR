"""SuGaR's own train.py, continued after its coarse stage (runs in the SuGaR environment, from the SuGaR folder).

Usage: sugar_resume.py COARSE_CHECKPOINT COARSE_MESH [train.py arguments]
The two finished steps return their saved files; refinement and mesh export run unchanged.
"""

import runpy
import sys

import sugar_extractors.coarse_mesh as mesh
import sugar_trainers.coarse_density as coarse

checkpoint, ply = sys.argv[1:3]
coarse.coarse_training_with_density_regularization = lambda args: checkpoint
mesh.extract_mesh_from_coarse_sugar = lambda args: [ply]
sys.argv = ["train.py", *sys.argv[3:]]
runpy.run_path("train.py", run_name="__main__")
