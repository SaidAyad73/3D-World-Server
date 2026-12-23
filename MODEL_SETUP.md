# Model setup

The GPU worker runs one stage at a time. It releases cached model weights when changing stages. Geometry and segmentation can be installed independently with compatible PyTorch and torchvision followed by `python -m pip install --no-build-isolation -r deploy/models.txt`.

For the full pipeline, follow the [SAM 3D Objects prerequisites](https://github.com/facebookresearch/sam-3d-objects/blob/f91db411c50efee93d8db7aeb323885650f6f722/doc/setup.md). Meta specifies Linux x86-64 and an NVIDIA GPU with at least 32 GB of VRAM. Budget additional memory and time for texture baking. The T4 and L4 fall below this requirement. Request access to [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) separately from SAM 3 segmentation. Check the upstream code and weight licenses for your use.

## Full installation

Set absolute paths in the shell for `SAM3D_SOURCE` (a new checkout outside the server repository) and `OBJECT_MODEL_DIR` (private storage). Supply `HF_TOKEN` via the server secret store. Use a read token authorized for the gated model. Never put credentials into notebook source or outputs.

From the server root in a GPU-enabled Linux shell with Git and Mamba, run the following. The installer follows the upstream CUDA 12.1 and Torch 2.5.1 build steps. Install the server's base dependencies in this same environment.

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git "$SAM3D_SOURCE"
git -C "$SAM3D_SOURCE" checkout f91db411c50efee93d8db7aeb323885650f6f722
mamba env create -f "$SAM3D_SOURCE/environments/default.yml"
mamba activate sam3d-objects
export OBJECT_MODEL_ID=facebook/sam-3d-objects
bash deploy/setup_models.sh
```

## Worker environment

Export these in the activated environment before starting the server. These examples select the initial providers. Use trusted checkpoints only. The object configuration can instantiate arbitrary Python classes and must never be taken from an API request.

```bash
export MODEL_DEVICE=cuda
export GEOMETRY_MODEL=facebook/VGGT-1B
export SEGMENTATION_MODEL=facebook/sam3
export MASK_GRID_SIDE=5
export MASK_MIN_SCORE=0.65
export MASK_DUPLICATE_IOU=0.8
export OBJECT_MODEL_CONFIG="$OBJECT_MODEL_DIR/checkpoints/pipeline.yaml"
export LIDRA_SKIP_INIT=true
export CUDA_HOME="$CONDA_PREFIX"
```

The [VGGT](https://github.com/facebookresearch/vggt) adapter resamples depth onto the original pixel grid and unprojects it into OpenCV camera and shared world coordinates. The [SAM 3 tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker) receives a square grid of positive clicks for automatic proposals. Each click yields the best predicted mask. The adapter filters low scores and removes overlapping duplicates. Larger grids increase memory use quadratically. User clicks, boxes and prior masks bypass automatic filtering. Replace the segmentation factory in `main.py` for another family. The object adapter converts XYZ into PyTorch3D coordinates and returns a textured camera-space GLB with its learned pose applied. Apply the camera-to-world transform once during assembly.

The L4 validation exercised the VGGT and SAM 3 adapters with Python 3.13, PyTorch 2.14.1+cu130 and Transformers 5.24.1. The runtime supplied NumPy and VGGT was installed without its pinned dependencies. This run does not certify the combined SAM 3D environment above.

If the active environment changes, restart the worker. Installations, gated downloads, GPU inference and memory consumption require verification on the target host.

## Object adapter memory policy

Set `OBJECT_VRAM_MIB` to a positive integer within the device's physical memory. Leave space for driver and non-PyTorch allocations. The limit covers the PyTorch CUDA allocator during checkpoint loading and reconstruction. It cannot cap allocations made directly by external CUDA libraries. Run one serial worker per process. PyTorch 2.5 has no allocator fraction getter, so this adapter assumes sole ownership and restores the unrestricted allocator when idle. Newer versions restore the previous limit.

The adapter requires an aligned camera XYZ map. It bypasses the unused internal depth model and loads weights into CPU RAM. Allow enough host memory for the model, checkpoint reads and transfers. Forward hooks move each active network to the GPU and return it to the host after use, including on errors. This conservatively leaves space for activations and texture baking at the cost of transfer time.

Sparse structure sampling uses native BF16 autocast and BF16 linear and convolution weights. Structured latent sampling stays in FP32. The adapter disables the nested checkpoint's FP16 flags and defaults to spconv's native algorithm because the implicit GEMM path failed to select a kernel on the L4. Normalization, geometric transforms, pose conversion and custom decoders retain FP32 for precision and compatibility outside autocast. The adapter disables the released sparse decoders' internal FP16 conversion. Memory exhaustion stops the job with the stage, configured limit, available VRAM and measured PyTorch peak. There is no automatic retry or quality reduction. Validate on target hardware with the original texture settings.


## Separate object worker

The orchestrator may use a recent Torch and Transformers for VGGT and SAM 3 with a separate upstream Python 3.11 and CUDA 12.1 environment for SAM 3D. In the latter environment, set `SAM3D_SOURCE`, `CUDA_HOME`, `MAX_JOBS` and `TORCH_CUDA_ARCH_LIST`. Run `bash deploy/setup_worker.sh` from the server checkout. For an L4, the CUDA architecture is 8.9. PyTorch3D builds from source and can take several minutes.

Set `OBJECT_PYTHON` to the absolute path of that environment's interpreter before starting the server. A separate process loads the object adapter per reconstruction and releases all resources when it exits. Each request pays the checkpoint loading cost. The main process retains ownership of the HTTP and LLM clients.

A deployment with different model families can import `build` and pass a factory for its own `Models` instance and a factory for its physics estimator. The bundled model environment variables are read only by the default factories. Provider adapters implement the base classes in `contracts.py`. Include capability declarations on the classes and bind constructor settings with `functools.partial`.

To reuse a built PyTorch3D wheel, export `PYTORCH3D_WHEEL` with its absolute path and `PYTORCH3D_WHEEL_SHA256` with its recorded SHA-256 before running `deploy/setup_worker.sh`. Use a wheel built for the pinned PyTorch3D revision, Python 3.11, Torch 2.5.1 with CUDA 12.1, Linux x86-64 and the target GPU architecture. The installer verifies the hash and checks that the CUDA extension imports. Keep locally compiled wheels outside the source repository.


The SAM 3D adapter requires a full-frame camera-space point map on the source RGB pixel grid. Reuse it for every mask from that view. Convert OpenCV right-down-forward axes to left-up-forward, and keep depth and all dimensions in the original units. SAM 3D adjusts the predicted pose using the point-map normalization scale and shift. Do not normalize each object independently or claim metric scale for VGGT's relative output.

The adapter bakes the learned object transform into its camera-space GLB. Assembly applies the view's camera-to-world transform and one common up direction and floor offset. It keeps the predicted pose and logs poor mask-point coverage for diagnosis. It neither rescales objects to fit the observed bounding box nor moves individual objects onto the floor.
