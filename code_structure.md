# Server structure

- `main.py` wires configuration, adapters and the API. `.env.example` lists deployment inputs.
- `api.py` handles authentication, HTTP validation, job polling and the serial worker.
- `contracts.py` defines model call signatures and request records.
- `pipeline.py` handles view preparation, job state, artifact references and reconstruction stages.
- `assembly.py` matches masks across views, aligns meshes, fits an open support plane and selects a spawn location.
- `models.py` keeps one injected callable resident and provides independent loaders for VGGT, SAM 3 and SAM 3D Objects. `physics.py` calls the configured LLM and validates physical properties.
- `requirements.txt` lists service dependencies. `MODEL_SETUP.md`, `deploy/models.txt` and `deploy/setup_models.sh` cover the GPU environment.
- `deploy/colab.ipynb` starts `deploy/launch.py`, the optional tunnel launcher.
- `test_flow.py` covers the API lifecycle, adapter substitution and invalid inputs with fixtures. `test_geometry.py` checks projection and physical values. `.github/workflows/contract.yml` runs tests against a pinned client schema.
