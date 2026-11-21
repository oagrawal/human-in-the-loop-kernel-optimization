set -x
for k in "$@"; do
  /nfs/oagrawal/kernel_gen/envs/kb/bin/python scripts/run_and_check.py ref_origin=local ref_arch_src_path=/nfs/oagrawal/kernel_gen/KernelBench/KernelBench/level1/23_Softmax.py kernel_src_path=/nfs/oagrawal/kernel_gen/experiments/04_autocomp_strict_checks/runs/checktest/k_$k.py level=1 problem_id=23 timeout=10 build_dir_prefix=/nfs/oagrawal/kernel_gen/experiments/04_autocomp_strict_checks/runs/checktest/build_$k "gpu_arch=[\"Ampere\"]" timing_method=${KB_TIMING_METHOD} > /nfs/oagrawal/kernel_gen/experiments/04_autocomp_strict_checks/runs/checktest/out_$k.txt 2>&1
done
