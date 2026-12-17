"""
Non-destructive diagnostic test for FASHN VTON v1.5 Model Loading & MPS Compatibility.
Checkpoint 3.4 of the TwinFit project.

Verifies:
1. PyTorch MPS availability on Apple Silicon.
2. Model weight presence and integrity.
3. TryOnPipeline initialization with device="mps".
4. True device residence for TryOnModel (MPS), DWPose (CPU), and Human Parser (CPU).
5. Controlled MPS tensor operation.
6. Minimal TryOnModel single forward pass on MPS.
7. Resource / memory observation.
"""

import os
import platform
import resource
import sys
import time
import traceback
from typing import Any, Dict

import torch


def get_rss_mb() -> float:
    """Return process RSS memory in MB."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    # On macOS ru_maxrss is in bytes
    if platform.system() == "Darwin":
        return rusage.ru_maxrss / (1024 * 1024)
    return rusage.ru_maxrss / 1024


def get_mps_mem_mb() -> Dict[str, float]:
    """Return MPS allocated memory in MB if available."""
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        return {
            "current_allocated_mb": torch.mps.current_allocated_memory() / (1024 * 1024),
            "driver_allocated_mb": torch.mps.driver_allocated_mb() if hasattr(torch.mps, "driver_allocated_mb") else torch.mps.driver_allocated_memory() / (1024 * 1024),
            "recommended_max_mb": torch.mps.recommended_max_memory() / (1024 * 1024),
        }
    return {}


def run_mps_compatibility_test(weights_dir: str = "./weights") -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "environment": {},
        "weights": {},
        "pipeline_loading": {},
        "device_placement": {},
        "controlled_mps_op": {},
        "model_forward_op": {},
        "resources": {},
        "phase_e_checklist": {},
        "overall_status": "FAIL",
    }

    print("=" * 80)
    print("TWINFIT CHECKPOINT 3.4: FASHN VTON v1.5 MODEL LOADING & MPS COMPATIBILITY")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. Environment Inspection
    # -------------------------------------------------------------------------
    print("\n[1/7] Inspecting Environment...")
    env_info = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }
    report["environment"] = env_info
    print(f"  - Python: {env_info['python_version']}")
    print(f"  - PyTorch: {env_info['torch_version']}")
    print(f"  - Platform: {env_info['platform']} ({env_info['processor']})")
    print(f"  - torch.backends.mps.is_built(): {env_info['mps_built']}")
    print(f"  - torch.backends.mps.is_available(): {env_info['mps_available']}")

    if not env_info["mps_available"]:
        print("  [ERROR] MPS is not available in this PyTorch environment!")
        report["overall_status"] = "FAIL"
        return report

    # -------------------------------------------------------------------------
    # 2. Weights Verification
    # -------------------------------------------------------------------------
    print("\n[2/7] Verifying Weight Files...")
    abs_weights_dir = os.path.abspath(weights_dir)
    weight_files = {
        "tryon_model": os.path.join(abs_weights_dir, "model.safetensors"),
        "dwpose_yolox": os.path.join(abs_weights_dir, "dwpose", "yolox_l.onnx"),
        "dwpose_pose": os.path.join(abs_weights_dir, "dwpose", "dw-ll_ucoco_384.onnx"),
    }

    weights_ok = True
    for name, path in weight_files.items():
        exists = os.path.isfile(path)
        size_mb = os.path.getsize(path) / (1024 * 1024) if exists else 0.0
        report["weights"][name] = {"path": path, "exists": exists, "size_mb": round(size_mb, 2)}
        print(f"  - {name}: exists={exists}, size={size_mb:.2f} MB ({path})")
        if not exists:
            weights_ok = False

    if not weights_ok:
        print("  [ERROR] Missing required weight files!")
        report["overall_status"] = "FAIL"
        return report

    # -------------------------------------------------------------------------
    # 3. Baseline Resource Usage
    # -------------------------------------------------------------------------
    rss_before_load = get_rss_mb()
    mps_before_load = get_mps_mem_mb()
    report["resources"]["before_load"] = {
        "rss_mb": round(rss_before_load, 2),
        "mps_allocated_mb": round(mps_before_load.get("current_allocated_mb", 0.0), 2),
    }
    print(f"\n[3/7] Baseline Memory Usage: RSS = {rss_before_load:.2f} MB")

    # -------------------------------------------------------------------------
    # 4. Pipeline Initialization with device="mps"
    # -------------------------------------------------------------------------
    print("\n[4/7] Initializing TryOnPipeline(weights_dir='...', device='mps')...")
    from fashn_vton import TryOnPipeline

    pipeline = None
    load_start = time.perf_counter()
    try:
        pipeline = TryOnPipeline(weights_dir=abs_weights_dir, device="mps")
        load_time = time.perf_counter() - load_start
        report["pipeline_loading"] = {
            "success": True,
            "load_time_seconds": round(load_time, 2),
            "pipeline_device": str(pipeline.device),
            "inference_dtype": str(pipeline.inference_dtype),
        }
        print(f"  [SUCCESS] Pipeline initialized in {load_time:.2f} seconds.")
        print(f"  - pipeline.device: {pipeline.device}")
        print(f"  - pipeline.inference_dtype: {pipeline.inference_dtype}")
    except Exception as e:
        load_time = time.perf_counter() - load_start
        err_type = type(e).__name__
        err_msg = str(e)
        tb_str = traceback.format_exc()
        report["pipeline_loading"] = {
            "success": False,
            "load_time_seconds": round(load_time, 2),
            "error_type": err_type,
            "error_message": err_msg,
            "traceback": tb_str,
        }
        print(f"  [FAIL] Pipeline initialization failed after {load_time:.2f}s:")
        print(f"  Error: {err_type}: {err_msg}")
        print("Traceback:")
        print(tb_str)
        report["overall_status"] = "FAIL"
        return report

    rss_after_load = get_rss_mb()
    mps_after_load = get_mps_mem_mb()
    report["resources"]["after_load"] = {
        "rss_mb": round(rss_after_load, 2),
        "rss_delta_mb": round(rss_after_load - rss_before_load, 2),
        "mps_allocated_mb": round(mps_after_load.get("current_allocated_mb", 0.0), 2),
        "mps_driver_mb": round(mps_after_load.get("driver_allocated_mb", 0.0), 2),
    }
    print(f"  Memory after loading: RSS = {rss_after_load:.2f} MB (Delta: +{rss_after_load - rss_before_load:.2f} MB)")
    print(f"  MPS Current Allocated: {mps_after_load.get('current_allocated_mb', 0.0):.2f} MB, Driver: {mps_after_load.get('driver_allocated_mb', 0.0):.2f} MB")

    # -------------------------------------------------------------------------
    # 5. Device Placement Verification
    # -------------------------------------------------------------------------
    print("\n[5/7] Verifying Device Placement across Pipeline Components...")
    # TryOnModel device & dtype inspection
    total_params = 0
    params_on_mps = 0
    params_on_cpu = 0
    param_dtypes = set()

    for p in pipeline.tryon_model.parameters():
        total_params += p.numel()
        param_dtypes.add(str(p.dtype))
        if p.device.type == "mps":
            params_on_mps += p.numel()
        elif p.device.type == "cpu":
            params_on_cpu += p.numel()

    # Buffers inspection
    buffer_devices = {str(b.device) for b in pipeline.tryon_model.buffers()}

    # DWPose providers inspection
    det_providers = pipeline.pose_model.pose_estimation.session_det.get_providers()
    pose_providers = pipeline.pose_model.pose_estimation.session_pose.get_providers()

    # Human Parser device inspection
    hp_device = getattr(pipeline.hp_model, "device", None)

    report["device_placement"] = {
        "tryon_total_parameters": total_params,
        "tryon_params_on_mps": params_on_mps,
        "tryon_params_on_cpu": params_on_cpu,
        "tryon_param_dtypes": list(param_dtypes),
        "tryon_buffer_devices": list(buffer_devices),
        "dwpose_det_providers": det_providers,
        "dwpose_pose_providers": pose_providers,
        "human_parser_device": str(hp_device),
    }

    tryon_is_mps = (total_params > 0 and params_on_mps == total_params)
    dwpose_is_cpu = ("CPUExecutionProvider" in det_providers and "CPUExecutionProvider" in pose_providers and "CUDAExecutionProvider" not in det_providers)
    hp_is_cpu = (str(hp_device) == "cpu")

    print(f"  - TryOnModel Parameters: {total_params:,} total")
    print(f"    * On MPS: {params_on_mps:,} ({params_on_mps / total_params * 100:.1f}%)")
    print(f"    * On CPU: {params_on_cpu:,}")
    print(f"    * Parameter dtypes: {list(param_dtypes)}")
    print(f"    * Buffer devices: {list(buffer_devices)}")
    print(f"    * Genuinely on MPS: {tryon_is_mps}")
    print(f"  - DWPose Execution Providers: det={det_providers}, pose={pose_providers}")
    print(f"    * Genuinely on CPU: {dwpose_is_cpu}")
    print(f"  - Human Parser Device: {hp_device}")
    print(f"    * Genuinely on CPU: {hp_is_cpu}")

    # -------------------------------------------------------------------------
    # 6. Controlled MPS Tensor Operation
    # -------------------------------------------------------------------------
    print("\n[6/7] Running Controlled MPS Tensor Operations...")
    try:
        t_start = time.perf_counter()
        a = torch.randn(64, 64, dtype=pipeline.inference_dtype, device="mps")
        b = torch.randn(64, 64, dtype=pipeline.inference_dtype, device="mps")
        c = torch.matmul(a, b)
        # Test SDPA if supported
        q = torch.randn(2, 4, 16, 32, dtype=pipeline.inference_dtype, device="mps")
        k = torch.randn(2, 4, 16, 32, dtype=pipeline.inference_dtype, device="mps")
        v = torch.randn(2, 4, 16, 32, dtype=pipeline.inference_dtype, device="mps")
        attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.mps.synchronize()
        t_elapsed = time.perf_counter() - t_start

        report["controlled_mps_op"] = {
            "success": True,
            "matmul_shape": list(c.shape),
            "sdpa_shape": list(attn_out.shape),
            "device": str(c.device),
            "dtype": str(c.dtype),
            "elapsed_seconds": round(t_elapsed, 4),
        }
        print(f"  [SUCCESS] MatMul and SDPA executed on MPS in {t_elapsed:.4f}s.")
        print(f"  - Output device: {c.device}, dtype: {c.dtype}")
    except Exception as e:
        err_msg = str(e)
        report["controlled_mps_op"] = {
            "success": False,
            "error": err_msg,
            "traceback": traceback.format_exc(),
        }
        print(f"  [FAIL] Controlled MPS operation failed: {err_msg}")

    # -------------------------------------------------------------------------
    # 7. Minimal Forward Pass on TryOnModel (WITHOUT Full Pipeline Inference)
    # -------------------------------------------------------------------------
    print("\n[7/7] Running Minimal Single Forward Pass through TryOnModel on MPS...")
    print("  (Single MMDiT step with synthetic dummy inputs, no full diffusion loop)")
    try:
        batch_size = 1
        h, w = pipeline.tryon_model.input_shape
        dtype = pipeline.inference_dtype
        device = pipeline.device

        # Create dummy tensors strictly on MPS with model inference dtype
        dummy_x = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
        dummy_times = torch.tensor([0.5], dtype=dtype, device=device)
        dummy_ca = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
        dummy_garment = torch.randn(batch_size, 3, h, w, dtype=dtype, device=device)
        dummy_person_pose = torch.randn(batch_size, 1, h, w, dtype=dtype, device=device)
        dummy_garment_pose = torch.randn(batch_size, 1, h, w, dtype=dtype, device=device)
        dummy_category = torch.tensor([1], dtype=torch.long, device=device)

        torch.mps.synchronize()
        fwd_start = time.perf_counter()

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
        out_tensor = out["x"]
        has_nan = bool(torch.isnan(out_tensor).any().item())
        has_inf = bool(torch.isinf(out_tensor).any().item())

        report["model_forward_op"] = {
            "success": True,
            "elapsed_seconds": round(fwd_elapsed, 3),
            "output_shape": list(out_tensor.shape),
            "output_device": str(out_tensor.device),
            "output_dtype": str(out_tensor.dtype),
            "has_nan": has_nan,
            "has_inf": has_inf,
        }
        print(f"  [SUCCESS] Minimal TryOnModel forward pass completed on MPS in {fwd_elapsed:.3f}s.")
        print(f"  - Output shape: {out_tensor.shape}")
        print(f"  - Output device: {out_tensor.device}")
        print(f"  - Output dtype: {out_tensor.dtype}")
        print(f"  - Output has NaN: {has_nan}, has Inf: {has_inf}")

    except Exception as e:
        err_type = type(e).__name__
        err_msg = str(e)
        tb_str = traceback.format_exc()
        report["model_forward_op"] = {
            "success": False,
            "error_type": err_type,
            "error_message": err_msg,
            "traceback": tb_str,
        }
        print(f"  [FAIL] Minimal TryOnModel forward pass failed:")
        print(f"  Error: {err_type}: {err_msg}")
        print("Traceback:")
        print(tb_str)

    # -------------------------------------------------------------------------
    # Final Memory Readings
    # -------------------------------------------------------------------------
    rss_end = get_rss_mb()
    mps_end = get_mps_mem_mb()
    report["resources"]["end"] = {
        "rss_mb": round(rss_end, 2),
        "mps_allocated_mb": round(mps_end.get("current_allocated_mb", 0.0), 2),
        "mps_driver_mb": round(mps_end.get("driver_allocated_mb", 0.0), 2),
    }

    # -------------------------------------------------------------------------
    # Phase E Checklist Evaluation
    # -------------------------------------------------------------------------
    checklist = {
        "1_mps_available_pytorch": bool(env_info["mps_available"]),
        "2_pipeline_initialized_mps": bool(report["pipeline_loading"].get("success", False)),
        "3_tryon_model_resident_on_mps": bool(tryon_is_mps),
        "4_dwpose_on_cpu": bool(dwpose_is_cpu),
        "5_human_parser_on_cpu": bool(hp_is_cpu),
        "6_model_computation_executed_on_mps": bool(report["model_forward_op"].get("success", False)),
    }
    report["phase_e_checklist"] = checklist

    print("\n" + "=" * 80)
    print("PHASE E VERIFICATION SUMMARY:")
    print("=" * 80)
    for k, v in checklist.items():
        status_str = "PASS" if v else "FAIL"
        print(f"  [{status_str}] {k}: {v}")

    all_passed = all(checklist.values())
    if all_passed:
        report["overall_status"] = "PASS"
    elif checklist["2_pipeline_initialized_mps"] and checklist["3_tryon_model_resident_on_mps"]:
        report["overall_status"] = "PARTIAL PASS"
    else:
        report["overall_status"] = "FAIL"

    print(f"\nOVERALL RESULT: {report['overall_status']}")
    print("=" * 80)
    return report


if __name__ == "__main__":
    import json
    results = run_mps_compatibility_test()
    # Save a clean JSON summary artifact for inspection
    json_path = os.path.join(os.path.dirname(__file__), "mps_test_results.json")
    try:
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed JSON report saved to: {json_path}")
    except Exception as e:
        print(f"Warning: Could not save JSON report: {e}")
