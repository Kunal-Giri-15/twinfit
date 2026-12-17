"""
TwinFit - First FASHN VTON v1.5 Inference

Purpose:
    Run the first complete FASHN VTON inference on Apple Silicon MPS.

Important:
    - Uses MPS for the main FASHN model.
    - Keeps inference in float32.
    - Applies a TEMPORARY runtime patch for the known float64 RoPE issue.
    - Does NOT modify the FASHN source code.
"""

from pathlib import Path
import time
import resource

import numpy as np
import torch
from PIL import Image
from einops import rearrange

from fashn_vton import TryOnPipeline
import fashn_vton.tryon_mmdit as tryon_mmdit


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

PERSON_IMAGE_PATH = SCRIPT_DIR / "model_rishu_3.jpg"
GARMENT_IMAGE_PATH = SCRIPT_DIR / "garment_test3.png"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "tryon_result3.png"

# FASHN weights directory (repo root / weights)
WEIGHTS_DIR = SCRIPT_DIR.parent.parent / "weights"
if not WEIGHTS_DIR.exists():
    WEIGHTS_DIR = SCRIPT_DIR.parent / "weights"


# ============================================================
# TEMPORARY MPS COMPATIBILITY PATCH
# ============================================================
#
# FASHN currently creates the RoPE scale tensor as float64:
#
# torch.arange(..., dtype=torch.float64, device=pos.device)
#
# Apple MPS does not support float64 tensors.
#
# Our previous compatibility test confirmed that changing only
# this tensor to float32 allows the complete MMDiT forward pass
# to execute successfully on MPS.
#
# This patch exists ONLY at runtime.
# No FASHN source file is modified.
# ============================================================

def mps_safe_rope(pos, dim, theta):
    """MPS-compatible version of FASHN's RoPE function."""

    assert dim % 2 == 0

    scale = (
        torch.arange(
            0,
            dim,
            2,
            dtype=torch.float32,
            device=pos.device,
        )
        / dim
    )

    omega = 1.0 / (theta ** scale)

    out = torch.einsum(
        "...n,d->...nd",
        pos,
        omega,
    )

    out = torch.stack(
        [
            torch.cos(out),
            -torch.sin(out),
            torch.sin(out),
            torch.cos(out),
        ],
        dim=-1,
    )

    out = rearrange(
        out,
        "b n d (i j) -> b n d i j",
        i=2,
        j=2,
    )

    return out.float()


# Apply runtime patch
tryon_mmdit.rope = mps_safe_rope


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def get_mps_memory():
    """Return current MPS allocated memory in MB if available."""

    if not hasattr(torch, "mps"):
        return None

    if not hasattr(torch.mps, "current_allocated_memory"):
        return None

    try:
        return torch.mps.current_allocated_memory() / (1024 ** 2)
    except Exception:
        return None


def synchronize_mps():
    """Synchronize MPS if available."""

    if hasattr(torch, "mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def print_image_info(name, path):
    """Print basic image information."""

    image = Image.open(path)

    print(f"\n{name}")
    print("-" * 50)
    print(f"Path      : {path}")
    print(f"Format    : {image.format}")
    print(f"Mode      : {image.mode}")
    print(f"Size      : {image.size}")

    return image


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("TwinFit — First FASHN VTON v1.5 Inference")
    print("=" * 70)

    # --------------------------------------------------------
    # Environment check
    # --------------------------------------------------------

    print("\n[1/7] Checking environment...")

    print(f"Python/PyTorch version : {torch.__version__}")
    print(f"MPS built              : {torch.backends.mps.is_built()}")
    print(f"MPS available          : {torch.backends.mps.is_available()}")

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is not available. "
            "This inference is intended to run on Apple Silicon MPS."
        )

    device = "mps"

    print(f"Selected device        : {device}")
    print("Inference dtype        : float32")
    print("RoPE compatibility     : temporary float32 runtime patch")

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    print("\n[2/7] Checking input files...")

    if not PERSON_IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Person image not found:\n{PERSON_IMAGE_PATH}"
        )

    if not GARMENT_IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Garment image not found:\n{GARMENT_IMAGE_PATH}"
        )

    if not WEIGHTS_DIR.exists():
        raise FileNotFoundError(
            f"FASHN weights directory not found:\n{WEIGHTS_DIR}"
        )

    person_image = print_image_info(
        "PERSON IMAGE",
        PERSON_IMAGE_PATH,
    )

    garment_image = print_image_info(
        "GARMENT IMAGE",
        GARMENT_IMAGE_PATH,
    )

    # Make sure both images are RGB
    person_image = person_image.convert("RGB")
    garment_image = garment_image.convert("RGB")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load FASHN pipeline
    # --------------------------------------------------------

    print("\n[3/7] Loading FASHN VTON pipeline...")
    print("This loads the ~1.85 GB main model and supporting models.")

    load_start = time.perf_counter()

    pipeline = TryOnPipeline(
        weights_dir=str(WEIGHTS_DIR),
        device=device,
    )

    synchronize_mps()

    load_time = time.perf_counter() - load_start

    print(f"\nPipeline loaded successfully.")
    print(f"Model loading time : {load_time:.2f} seconds")

    mps_memory = get_mps_memory()

    if mps_memory is not None:
        print(f"MPS memory allocated: {mps_memory:.2f} MB")

    # --------------------------------------------------------
    # Verify model device and dtype
    # --------------------------------------------------------

    print("\n[4/7] Verifying model placement...")

    first_parameter = next(pipeline.tryon_model.parameters())

    print(f"Main model device : {first_parameter.device}")
    print(f"Main model dtype  : {first_parameter.dtype}")

    if first_parameter.device.type != "mps":
        raise RuntimeError(
            f"Main model is not running on MPS. "
            f"Detected: {first_parameter.device}"
        )

    if first_parameter.dtype != torch.float32:
        raise RuntimeError(
            f"Expected float32 inference. "
            f"Detected: {first_parameter.dtype}"
        )

    print("Main FASHN model: MPS + float32 confirmed.")

    print("DWPose: CPU")
    print("Human Parser: CPU")

    # --------------------------------------------------------
    # Run complete inference
    # --------------------------------------------------------

    print("\n[5/7] Running COMPLETE virtual try-on inference...")
    print("-" * 70)

    print("Configuration:")
    print("  Category              : tops")
    print("  Garment photo type    : flat-lay")
    print("  Segmentation-free     : True")
    print("  Samples               : 1")
    print("  Timesteps             : 20")
    print("  Guidance scale        : 1.5")
    print("  Seed                  : 42")
    print("  Device                : MPS")
    print("  Dtype                 : float32")
    print("-" * 70)

    print("\nIMPORTANT:")
    print("The M2 may take a significant amount of time.")
    print("Do not terminate the process while 'Sampling' is running.\n")

    synchronize_mps()

    inference_start = time.perf_counter()

    result = pipeline(
        person_image=person_image,
        garment_image=garment_image,
        category="tops",
        garment_photo_type="flat-lay",
        num_samples=1,
        num_timesteps=20,
        guidance_scale=1.5,
        seed=42,
        segmentation_free=True,
    )

    synchronize_mps()

    inference_time = time.perf_counter() - inference_start

    # --------------------------------------------------------
    # Validate output
    # --------------------------------------------------------

    print("\n[6/7] Validating generated output...")

    if not result.images:
        raise RuntimeError(
            "FASHN completed but returned no images."
        )

    output_image = result.images[0]

    if not isinstance(output_image, Image.Image):
        raise RuntimeError(
            f"Unexpected output type: {type(output_image)}"
        )

    output_image = output_image.convert("RGB")

    # Save
    output_image.save(
        OUTPUT_PATH,
        format="PNG",
    )

    # Basic numerical validation
    output_array = np.asarray(output_image)

    has_nan = np.isnan(output_array.astype(np.float32)).any()
    has_inf = np.isinf(output_array.astype(np.float32)).any()

    print(f"Output type        : {type(output_image).__name__}")
    print(f"Output size        : {output_image.size}")
    print(f"Output mode        : {output_image.mode}")
    print(f"Output path        : {OUTPUT_PATH}")
    print(f"NaN detected       : {has_nan}")
    print(f"Inf detected       : {has_inf}")

    if has_nan or has_inf:
        raise RuntimeError(
            "Output contains NaN or Inf values."
        )

    if output_image.width == 0 or output_image.height == 0:
        raise RuntimeError(
            "Generated image has invalid dimensions."
        )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    total_time = load_time + inference_time

    print("\n[7/7] FINAL RESULT")
    print("=" * 70)

    print("FASHN INFERENCE: SUCCESS")
    print()
    print(f"Model loading time : {load_time:.2f} seconds")
    print(f"Inference time     : {inference_time:.2f} seconds")
    print(f"Total runtime      : {total_time:.2f} seconds")
    print(f"Output resolution  : {output_image.width} x {output_image.height}")
    print(f"Output file        : {OUTPUT_PATH}")

    final_mps_memory = get_mps_memory()

    if final_mps_memory is not None:
        print(f"MPS memory allocated: {final_mps_memory:.2f} MB")

    print()
    print("Configuration used:")
    print("  FASHN VTON v1.5")
    print("  Apple M2 MPS")
    print("  float32")
    print("  tops")
    print("  flat-lay garment")
    print("  segmentation_free=True")
    print("  20 diffusion timesteps")
    print("  seed=42")

    print("\n" + "=" * 70)
    print("TwinFit FIRST INFERENCE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()