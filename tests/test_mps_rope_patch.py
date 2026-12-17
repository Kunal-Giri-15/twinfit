"""
Diagnostic test to evaluate whether replacing float64 with float32 in rope()
resolves the MPS forward-pass blocker for FASHN VTON v1.5 TryOnModel.

Checkpoint 3.4 continuation.
Does NOT modify any files in src/fashn_vton. Uses runtime monkey-patching.
"""

import os
import sys
import time
import traceback
from typing import Any, Dict

import torch
from einops import rearrange

import fashn_vton.tryon_mmdit as mmdit
from fashn_vton import TryOnPipeline


def patched_rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    """Patched rope using torch.float32 for scale to support Apple Silicon MPS."""
    assert dim % 2 == 0
    # Original: scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def run_test():
    print("=" * 80)
    print("TWINFIT CHECKPOINT 3.4: MPS ROPE FLOAT32 COMPATIBILITY TEST")
    print("=" * 80)

    # 1. Verify original rope uses float64
    import inspect
    orig_source = inspect.getsource(mmdit.rope)
    print("\n[1] Original rope() source in memory:")
    print("-" * 60)
    print(orig_source.strip())
    print("-" * 60)
    has_float64 = "dtype=torch.float64" in orig_source
    print(f"Contains 'dtype=torch.float64': {has_float64}")

    # 2. Apply runtime monkey-patch
    print("\n[2] Applying runtime monkey-patch to fashn_vton.tryon_mmdit.rope...")
    mmdit.rope = patched_rope
    patched_source = inspect.getsource(mmdit.rope)
    print("Patched rope() in place:")
    print("-" * 60)
    print(patched_source.strip())
    print("-" * 60)

    # 3. Load pipeline on MPS
    print("\n[3] Initializing TryOnPipeline(weights_dir='./weights', device='mps')...")
    load_start = time.perf_counter()
    pipeline = TryOnPipeline(weights_dir="./weights", device="mps")
    load_elapsed = time.perf_counter() - load_start
    print(f"Pipeline loaded in {load_elapsed:.2f}s on device: {pipeline.device}")

    # 4. Prepare minimal dummy inputs for TryOnModel forward pass
    print("\n[4] Preparing minimal dummy inputs on MPS...")
    batch_size = 1
    h, w = pipeline.tryon_model.input_shape
    dtype = pipeline.inference_dtype
    device = pipeline.device

    dummy_x = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
    dummy_times = torch.tensor([0.5], dtype=dtype, device=device)
    dummy_ca = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
    dummy_garment = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
    dummy_person_pose = torch.randn(batch_size, 1, h, w, dtype=dtype, device=device)
    dummy_garment_pose = torch.randn(batch_size, 1, h, w, dtype=dtype, device=device)
    dummy_category = torch.tensor([1], dtype=torch.long, device=device)

    # 5. Execute minimal TryOnModel forward pass
    print("\n[5] Executing single forward pass through TryOnModel on MPS...")
    torch.mps.synchronize()
    fwd_start = time.perf_counter()

    forward_success = False
    next_error = None
    out_tensor = None

    try:
        with torch.inference_mode():
            out = pipeline.tryon_model(
                x=dummy_x,
                times=dummy_times,
                ca_images=dummy_ca,
                garment_images=dummy_garment,
                person_poses=dummy_person_pose,
                garment_poses=dummy_garment_pose,
                garment_categories=dummy_category,
            )
            torch.mps.synchronize()

        fwd_elapsed = time.perf_counter() - fwd_start
        forward_success = True
        out_tensor = out["x"]
        print(f"\n[SUCCESS] Minimal forward pass completed in {fwd_elapsed:.3f} seconds!")
        print(f"  - Output shape: {out_tensor.shape}")
        print(f"  - Output device: {out_tensor.device}")
        print(f"  - Output dtype: {out_tensor.dtype}")
        print(f"  - Has NaN: {bool(torch.isnan(out_tensor).any().item())}")
        print(f"  - Has Inf: {bool(torch.isinf(out_tensor).any().item())}")
        print(f"  - Output min/max/mean: {out_tensor.min().item():.4f} / {out_tensor.max().item():.4f} / {out_tensor.mean().item():.4f}")

    except Exception as e:
        fwd_elapsed = time.perf_counter() - fwd_start
        err_type = type(e).__name__
        err_msg = str(e)
        next_error = f"{err_type}: {err_msg}"
        print(f"\n[FAIL] Forward pass failed after {fwd_elapsed:.3f}s:")
        print(f"  Error: {next_error}")
        print("Traceback:")
        traceback.print_exc()

    # 6. Also test forward_for_cfg (the exact function called during sampling)
    cfg_success = False
    cfg_elapsed = 0.0
    if forward_success:
        print("\n[6] Testing TryOnModel.forward_for_cfg (Euler sampling step)...")
        try:
            torch.mps.synchronize()
            cfg_start = time.perf_counter()
            with torch.inference_mode():
                pred = pipeline.tryon_model.forward_for_cfg(
                    dummy_x,
                    dummy_times,
                    ca_images=dummy_ca,
                    garment_images=dummy_garment,
                    person_poses=dummy_person_pose,
                    garment_poses=dummy_garment_pose,
                    garment_categories=dummy_category,
                )
                torch.mps.synchronize()
            cfg_elapsed = time.perf_counter() - cfg_start
            cfg_success = True
            v_c = pred["v_c"]
            v_u = pred["v_u"]
            print(f"[SUCCESS] forward_for_cfg completed in {cfg_elapsed:.3f}s!")
            print(f"  - v_c shape: {v_c.shape}, device: {v_c.device}, dtype: {v_c.dtype}")
            print(f"  - v_u shape: {v_u.shape}, device: {v_u.device}, dtype: {v_u.dtype}")
        except Exception as e:
            print(f"[FAIL] forward_for_cfg failed: {type(e).__name__}: {e}")
            traceback.print_exc()

    # 7. Summary
    print("\n" + "=" * 80)
    print("SUMMARY OF TEST RESULTS")
    print("=" * 80)
    print(f"Previous float64 blocker eliminated: {'YES' if 'float64' not in str(next_error) else 'NO'}")
    print(f"Minimal model forward pass: {'PASS' if forward_success else 'FAIL'}")
    if forward_success:
        print(f"Forward execution time: {fwd_elapsed:.3f}s")
        if cfg_success:
            print(f"forward_for_cfg execution time: {cfg_elapsed:.3f}s")
    print(f"TryOnModel device: {pipeline.device}")
    print(f"TryOnModel dtype: {pipeline.inference_dtype}")
    print(f"Next error: {next_error if next_error else 'None'}")
    print("=" * 80)


if __name__ == "__main__":
    run_test()
