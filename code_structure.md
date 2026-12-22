# Server structure

- `main.py` wires configuration, adapters and the API. `.env.example` lists deployment inputs.
- `api.py` handles authentication, HTTP validation, job polling and the serial worker.
- `contracts.py` defines abstract model capabilities, coordinate conventions and request records.
- `pipeline.py` handles view preparation, job state, artifact references and reconstruction stages.
- `assembly.py` matches masks across views, aligns meshes, fits an open support plane and selects a spawn location.
- `models.py` keeps one injected adapter resident and implements the VGGT, SAM 3 and SAM 3D Objects bindings. `sam3d.py` pages inactive weights to CPU and enforces the CUDA budget. `object_worker.py` runs that adapter in an isolated environment. `physics.py` validates estimates against client-defined component schemas.
- `requirements.txt` lists service dependencies. `MODEL_SETUP.md`, `deploy/models.txt` and `deploy/setup_models.sh` and `deploy/setup_worker.sh` cover the GPU environment.
- `deploy/colab.ipynb` starts `deploy/launch.py`, the optional tunnel launcher.
- `test_flow.py` covers the API lifecycle, adapter substitution and invalid inputs with fixtures. `test_geometry.py` checks projection and physical values. `.github/workflows/contract.yml` runs tests against a pinned client schema.
