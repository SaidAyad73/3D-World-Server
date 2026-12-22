# Scene reconstruction server

Implements the [client-owned OpenAPI contract](https://github.com/SaidAyad73/3D-World-Client/blob/main/openapi.yaml). A single worker executes GPU stages sequentially. The browser runs gameplay after downloading a scene.

## Run the contract tests

Use a Python 3.12 virtual environment for CPU tests. Install `python -m pip install -r requirements.txt pytest`. Set `CLIENT_CONTRACT` to the client checkout's openapi.yaml and run `python -m pytest`. The pipeline tests use generated images, a short clip and injected models. No checkpoints or API keys are needed. CI pins the client revision in the workflow.

## Run reconstruction

1. Prepare the [GPU model environment](MODEL_SETUP.md). Full object reconstruction needs a compatible NVIDIA GPU, access to SAM 3D Objects and its trusted pipeline configuration. Install `requirements.txt` inside the prepared environment. Check dependencies with `python -m pip check`.
2. Copy .env.example to a private .env or export variables. Configure HOST, PORT, the browser's exact CLIENT_ORIGIN, a fresh random SESSION_TOKEN, a private DATA_DIR, UPLOAD_BYTES and MAX_FRAMES. The frame limit controls video sampling and bounds photo batches. Set MODEL_REVISION to identify the selected checkpoint set and CLIENT_CONTRACT to the deployed client's versioned OpenAPI document.
3. Configure the model settings described in MODEL_SETUP.md. Supply OPENAI_BASE_URL including the API prefix, OPENAI_API_KEY, OPENAI_MODEL and LLM_TIMEOUT_SECONDS for physical estimates. A loopback address reaches the machine running Python. A remote runtime needs its own reachable endpoint. Never expose a private LLM proxy without access controls.
4. Start `python main.py` for direct serving. Use a single process. Connect the client with the same session token and server URL. All endpoints require bearer authorization. Keep model and LLM credentials on the server.
5. For a temporary public URL on a permitted host, install cloudflared, bind HOST to IPv4 loopback, set LAUNCH_TIMEOUT_SECONDS and run `python deploy/launch.py`. The launcher waits for authenticated local and remote health checks. Stop it after use. [deploy/colab.ipynb](deploy/colab.ipynb) wraps that command for an already prepared runtime. It reads credentials from notebook secrets. Do not publish notebook outputs.

**Session scope.** One token grants access to the entire session. This is a single-user demo. Stop the service and remove the private working directory when no longer needed. Job records live in memory. Source videos, frames and artifacts stay on disk until cleaned up. Save the ZIP in the browser before shutting down.

## Request flow

POST /scenes accepts multipart images or one video. Poll GET /scenes/{id}. At awaiting_selection, review candidates and PUT the selected objects to /scenes/{id}/selection. When ready, GET the manifest and assets. Inspect stage and error on failures.

POST /geometry, /segmentations, /objects and /physics-estimates run separately. Poll GET /jobs/{id}. A reference of the form jobID/name maps to GET /jobs/{jobID}/artifacts/{name}. Camera maps are float32 NumPy H by W by 3 arrays in OpenCV coordinates. Object meshes have their camera transform baked in. A mask is a binary PNG. Encode click prompts as JSON arrays of [x,y,sign] with sign 0 or 1 and a box as [left,top,right,bottom]. Use a prior mask reference from the same frame. Reuse frame IDs to preserve alignment.

## Limitations

A flat support surface spans the observed footprint, cameras and objects, with a margin for movement. Its elevation comes from the lower percentile of visible points. This gameplay approximation can misplace the ground when terrain slopes or is hidden. The server adds no enclosing walls. Camera scale is relative. Dynamic bodies use simple box colliders. SAM 3 proposes regions without names, so label objects during review for better physics estimates. Single-view placements cannot be checked from another angle.

See [code_structure.md](code_structure.md) for code ownership.
