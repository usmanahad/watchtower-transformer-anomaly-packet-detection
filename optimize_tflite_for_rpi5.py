"""
TVM Optimization for TensorFlow Lite Model on Raspberry Pi 5
Converts quantized TFLite model to optimized TVM format
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import numpy as np
import tvm
from tvm import relay, autotvm, transform
from tvm.relay import quantize as quantize_relay
from tvm.contrib import graph_executor
import timeit
import json

print("="*70)
print("TVM OPTIMIZATION FOR RASPBERRY PI 5")
print("="*70)

# =========================================================================
# CONFIGURATION
# =========================================================================

CONFIG = {
    # Model paths
    "tflite_model_path": "./tflite_models_quantized/attack_detector_int8_dynamic.tflite",

    # Target specifications
    "target_device": "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a76",
    "opt_level": 3,

    # Input specifications
    "input_name": "input_1",
    "input_shape": (1, 300, 28),
    "input_dtype": "float32",

    # Tuning parameters
    "n_trials": 1000,           # Number of tuning trials
    "n_early_stopping": 300,    # Early stopping trials
    "timeout": 30,              # Timeout per task in seconds
    "number": 4,                # Number of measurements per trial
    "repeat": 3,                # Number of repeats

    # Output
    "output_dir": "./tvm_rpi5_optimized",
    "tuning_records": "./rpi5_autotuning.json",
}

print("\n[CONFIGURATION]")
print(f"  Target: {CONFIG['target_device']}")
print(f"  Model: {CONFIG['tflite_model_path']}")
print(f"  Tuning trials: {CONFIG['n_trials']}")
print(f"  Early stopping: {CONFIG['n_early_stopping']}")

# =========================================================================
# STEP 1: LOAD TFLITE MODEL
# =========================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TFLITE MODEL")
print("="*70)

print(f"\n  Loading: {CONFIG['tflite_model_path']}")

try:
    with open(CONFIG['tflite_model_path'], 'rb') as f:
        tflite_model = f.read()

    model_size_mb = len(tflite_model) / (1024 * 1024)
    print(f"✓ Model loaded: {model_size_mb:.2f} MB")

except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)

# =========================================================================
# STEP 2: CONVERT TFLITE TO TVM RELAY
# =========================================================================

print("\n" + "="*70)
print("STEP 2: CONVERTING TFLITE TO TVM RELAY IR")
print("="*70)

print("\n  Converting TFLite to Relay...")

try:
    # Load TFLite interpreter to get input/output info
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Output shape: {output_details[0]['shape']}")

    # Convert TFLite to Relay
    mod, params = relay.frontend.tflite.from_tflite(
        tflite_model,
        shape_dict={input_details[0]['name']: CONFIG['input_shape']},
        dtype_dict={input_details[0]['name']: CONFIG['input_dtype']}
    )

    print(f"✓ Successfully converted to Relay IR")

except Exception as e:
    print(f"✗ Conversion error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# =========================================================================
# STEP 3: BUILD UNOPTIMIZED BASELINE
# =========================================================================

print("\n" + "="*70)
print("STEP 3: BUILDING UNOPTIMIZED BASELINE")
print("="*70)

print("\n  Building baseline (opt_level=1)...")

try:
    with transform.PassContext(opt_level=1):
        lib_baseline = relay.build(mod, target=CONFIG['target_device'], params=params)

    print(f"✓ Baseline model built")

except Exception as e:
    print(f"✗ Build error: {e}")
    exit(1)

# =========================================================================
# STEP 4: BENCHMARK UNOPTIMIZED MODEL
# =========================================================================

print("\n" + "="*70)
print("STEP 4: BENCHMARKING UNOPTIMIZED MODEL")
print("="*70)

print("\n  Creating test input...")
test_input = np.random.randn(1, 300, 28).astype(np.float32)

print("  Benchmarking on CPU (this may take a moment)...")

try:
    dev = tvm.device("cpu", 0)
    module = graph_executor.GraphModule(lib_baseline["default"](dev))

    # Set input
    module.set_input(CONFIG['input_name'], test_input)

    # Warmup
    for _ in range(3):
        module.run()

    # Benchmark
    timing_number = 10
    timing_repeat = 5
    unoptimized_times = np.array(
        timeit.Timer(lambda: module.run()).repeat(repeat=timing_repeat, number=timing_number)
    ) * 1000 / timing_number

    unoptimized_stats = {
        "mean_ms": float(np.mean(unoptimized_times)),
        "median_ms": float(np.median(unoptimized_times)),
        "std_ms": float(np.std(unoptimized_times)),
        "min_ms": float(np.min(unoptimized_times)),
        "max_ms": float(np.max(unoptimized_times)),
    }

    print(f"\n✓ Unoptimized Performance:")
    print(f"  Mean:   {unoptimized_stats['mean_ms']:.4f} ms")
    print(f"  Median: {unoptimized_stats['median_ms']:.4f} ms")
    print(f"  Std:    {unoptimized_stats['std_ms']:.4f} ms")

except Exception as e:
    print(f"✗ Benchmark error: {e}")
    unoptimized_stats = None

# =========================================================================
# STEP 5: EXTRACT AND TUNE TASKS
# =========================================================================

print("\n" + "="*70)
print("STEP 5: AUTO-TUNING FOR RPi5")
print("="*70)

print(f"\n  Extracting tuning tasks...")

try:
    tasks = autotvm.task.extract_from_program(
        mod["main"],
        target=CONFIG['target_device'],
        params=params
    )

    print(f"✓ Extracted {len(tasks)} tuning tasks")

except Exception as e:
    print(f"✗ Task extraction error: {e}")
    tasks = []

# =========================================================================
# STEP 6: RUN AUTOTUNER
# =========================================================================

print("\n" + "="*70)
print("STEP 6: RUNNING AUTOTUNER")
print("="*70)

if tasks:
    print(f"\n  Starting auto-tuning (this will take a while)...\n")

    # Create tuning records file
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # Configure runner
    runner = autotvm.LocalRunner(
        number=CONFIG['number'],
        repeat=CONFIG['repeat'],
        timeout=CONFIG['timeout'],
        min_repeat_ms=0,
        enable_cpu_cache_flush=True,
    )

    # Tune each task
    for i, task in enumerate(tasks):
        prefix = f"[Task {i+1}/{len(tasks)}] "

        print(f"\n  Task {i+1}/{len(tasks)}: {task.name}")
        print(f"    Config space: {len(task.config_space)}")

        # Use random tuner (more stable than XGBoost)
        from tvm.autotvm.tuner import RandomTuner
        tuner_obj = RandomTuner(task)

        # Tune
        tuner_obj.tune(
            n_trial=min(CONFIG['n_trials'], len(task.config_space)),
            early_stopping=CONFIG['n_early_stopping'],
            measure_option=autotvm.measure_option(
                builder=autotvm.LocalBuilder(build_func="default"),
                runner=runner,
            ),
            callbacks=[
                autotvm.callback.progress_bar(
                    min(CONFIG['n_trials'], len(task.config_space)),
                    prefix=prefix
                ),
                autotvm.callback.log_to_file(CONFIG['tuning_records']),
            ],
        )

    print(f"\n✓ Tuning completed!")
    print(f"  Records saved: {CONFIG['tuning_records']}")

else:
    print("⚠ No tasks to tune")

# =========================================================================
# STEP 7: BUILD OPTIMIZED MODEL
# =========================================================================

print("\n" + "="*70)
print("STEP 7: BUILDING OPTIMIZED MODEL")
print("="*70)

print("\n  Building optimized model with tuning records...")

try:
    with autotvm.apply_history_best(CONFIG['tuning_records']):
        with transform.PassContext(opt_level=CONFIG['opt_level']):
            lib_optimized = relay.build(mod, target=CONFIG['target_device'], params=params)

    print(f"✓ Optimized model built")

except Exception as e:
    print(f"✗ Build error: {e}")
    print("  Using unoptimized model as fallback")
    lib_optimized = lib_baseline

# =========================================================================
# STEP 8: BENCHMARK OPTIMIZED MODEL
# =========================================================================

print("\n" + "="*70)
print("STEP 8: BENCHMARKING OPTIMIZED MODEL")
print("="*70)

print("\n  Benchmarking optimized model...")

try:
    dev = tvm.device("cpu", 0)
    module = graph_executor.GraphModule(lib_optimized["default"](dev))

    module.set_input(CONFIG['input_name'], test_input)

    # Warmup
    for _ in range(3):
        module.run()

    # Benchmark
    timing_number = 10
    timing_repeat = 5
    optimized_times = np.array(
        timeit.Timer(lambda: module.run()).repeat(repeat=timing_repeat, number=timing_number)
    ) * 1000 / timing_number

    optimized_stats = {
        "mean_ms": float(np.mean(optimized_times)),
        "median_ms": float(np.median(optimized_times)),
        "std_ms": float(np.std(optimized_times)),
        "min_ms": float(np.min(optimized_times)),
        "max_ms": float(np.max(optimized_times)),
    }

    print(f"\n✓ Optimized Performance:")
    print(f"  Mean:   {optimized_stats['mean_ms']:.4f} ms")
    print(f"  Median: {optimized_stats['median_ms']:.4f} ms")
    print(f"  Std:    {optimized_stats['std_ms']:.4f} ms")

except Exception as e:
    print(f"✗ Benchmark error: {e}")
    optimized_stats = None

# =========================================================================
# STEP 9: PERFORMANCE COMPARISON
# =========================================================================

print("\n" + "="*70)
print("STEP 9: PERFORMANCE COMPARISON")
print("="*70)

if unoptimized_stats and optimized_stats:
    speedup = unoptimized_stats['mean_ms'] / optimized_stats['mean_ms']
    improvement = (1 - optimized_stats['mean_ms'] / unoptimized_stats['mean_ms']) * 100

    print(f"\n✓ OPTIMIZATION RESULTS:")
    print(f"\n  {'Metric':<20} {'Unoptimized':<20} {'Optimized':<20}")
    print(f"  {'-'*60}")
    print(f"  {'Mean (ms)':<20} {unoptimized_stats['mean_ms']:<20.4f} {optimized_stats['mean_ms']:<20.4f}")
    print(f"  {'Median (ms)':<20} {unoptimized_stats['median_ms']:<20.4f} {optimized_stats['median_ms']:<20.4f}")
    print(f"  {'Std (ms)':<20} {unoptimized_stats['std_ms']:<20.4f} {optimized_stats['std_ms']:<20.4f}")

    print(f"\n  Speedup: {speedup:.2f}x faster")
    print(f"  Improvement: {improvement:.1f}%")
    print(f"  Throughput: {1000/optimized_stats['mean_ms']:.1f} inferences/sec")

# =========================================================================
# STEP 10: SAVE OPTIMIZED MODEL
# =========================================================================

print("\n" + "="*70)
print("STEP 10: SAVING OPTIMIZED MODEL")
print("="*70)

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# Export optimized model
model_path = os.path.join(CONFIG['output_dir'], "model.so")
param_path = os.path.join(CONFIG['output_dir'], "model.params")

print(f"\n  Exporting model...")

try:
    lib_optimized.export_library(model_path)
    print(f"✓ Model library: {model_path}")

    # Save parameters
    with open(param_path, 'wb') as f:
        f.write(relay.save_param_dict(params))
    print(f"✓ Model parameters: {param_path}")

except Exception as e:
    print(f"⚠ Export error: {e}")

# =========================================================================
# STEP 11: SAVE RESULTS
# =========================================================================

print("\n" + "="*70)
print("STEP 11: SAVING RESULTS")
print("="*70)

results = {
    "model": "attack_detector_int8_quantized",
    "target": CONFIG['target_device'],
    "input_shape": CONFIG['input_shape'],
    "tflite_model_size_mb": model_size_mb,
    "unoptimized": unoptimized_stats,
    "optimized": optimized_stats,
    "speedup": speedup if unoptimized_stats and optimized_stats else None,
    "improvement_percent": improvement if unoptimized_stats and optimized_stats else None,
    "files": {
        "model": model_path,
        "params": param_path,
        "tuning_records": CONFIG['tuning_records'],
    }
}

results_file = os.path.join(CONFIG['output_dir'], "optimization_results.json")
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved: {results_file}")

# =========================================================================
# STEP 12: DEPLOYMENT GUIDE
# =========================================================================

print("\n" + "="*70)
print("STEP 12: DEPLOYMENT GUIDE")
print("="*70)

deployment_guide = f"""
================================================================================
TVM OPTIMIZED MODEL - RASPBERRY PI 5 DEPLOYMENT GUIDE
================================================================================

MODEL INFORMATION:
  Original TFLite: {model_size_mb:.2f} MB
  Target: Raspberry Pi 5 (ARM Cortex-A76)

OPTIMIZATION RESULTS:
  Speedup: {speedup:.2f}x faster (if optimized)
  Unoptimized: {unoptimized_stats['mean_ms'] if unoptimized_stats else 'N/A':.4f} ms
  Optimized: {optimized_stats['mean_ms'] if optimized_stats else 'N/A':.4f} ms
  Throughput: {1000/optimized_stats['mean_ms'] if optimized_stats else 'N/A':.1f} inferences/sec

GENERATED FILES:
  Model: {model_path}
  Params: {param_path}
  Tuning: {CONFIG['tuning_records']}

DEPLOYMENT ON RASPBERRY PI 5:
============================

1. Install TVM Runtime:
   $ pip install tvm

2. Transfer files to RPi:
   $ scp -r {CONFIG['output_dir']}/* pi@raspberrypi:/home/pi/tvm_model/

3. Python inference script:

   import tvm
   import numpy as np
   from tvm.contrib import graph_executor

   # Load model and params
   lib = tvm.runtime.load_module("model.so")
   with open("model.params", "rb") as f:
       params = tvm.runtime.load_param_dict(f.read())

   # Create executor
   dev = tvm.device("cpu", 0)
   module = graph_executor.GraphModule(lib["default"](dev))

   # Run inference
   input_data = np.random.randn(1, 300, 28).astype("float32")
   module.set_input("input_1", input_data)
   module.run()

   # Get output
   output = module.get_output(0).numpy()
   print(output)

PERFORMANCE ON RPi5:
  Expected latency: ~{optimized_stats['mean_ms'] if optimized_stats else 'N/A':.2f} ms
  Expected throughput: ~{1000/optimized_stats['mean_ms'] if optimized_stats else 'N/A':.1f} inferences/sec

================================================================================
"""

guide_file = os.path.join(CONFIG['output_dir'], "DEPLOYMENT_GUIDE.txt")
with open(guide_file, 'w') as f:
    f.write(deployment_guide)

print(deployment_guide)

# =========================================================================
# FINAL SUMMARY
# =========================================================================

print("\n" + "="*70)
print("✓ TVM OPTIMIZATION COMPLETE!")
print("="*70)

print(f"\n[FILES GENERATED]")
print(f"  Model: {model_path}")
print(f"  Params: {param_path}")
print(f"  Tuning: {CONFIG['tuning_records']}")
print(f"  Results: {results_file}")
print(f"  Guide: {guide_file}")

if optimized_stats:
    print(f"\n[READY FOR RPi5]")
    print(f"  ✅ Optimized latency: {optimized_stats['mean_ms']:.4f} ms")
    print(f"  ✅ Speedup: {speedup:.2f}x")
    print(f"  ✅ Throughput: {1000/optimized_stats['mean_ms']:.1f} inferences/sec")

print("\n" + "="*70)