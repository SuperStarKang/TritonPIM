"""Silent-PIM 예측 점검: kernel을 따로 잰 시간(compile_model의 E)과 모델 안에서 실행한 시간을 비교한다.

끝난 run 폴더 하나의 kernel class마다, 그 run이 고른 config로 같은 kernel을 compile_model.measure_kernel과 같은
방식(kernel 하나짜리 module을 session.run_model로 호출)으로 따로 잰다. 조건은 세 가지다.
  compile       measure_kernel과 같다: warm-up 1번, 호출 3번, wall이 중앙값인 호출
  long          warm-up 10번, 호출 30번의 열마다 중앙값
  cpu_before    long과 같고, 매 호출 직전에 torch CPU 연산(FP32 32 x 512 x 512 softmax)을 한다
  fresh_inputs  long과 같고, 매 호출 직전에 kernel 입력을 torch 연산으로 다시 쓴다(mul_(1)). 모델에서는 입력을 바로
                앞의 CPU 연산이 새로 만들어 쓰고, 측정은 같은 입력을 다시 쓰지 않고 재사용한다
옆에 그 run의 모델 안 호출당 값(gemm.csv, attention.csv)을 둔다. wall은 run_model 호출 전체(E의 범위,
모델 쪽은 partition_wall_ms), stub은 그 안의 stub 호출, 단계 칸은 stub의 native 시간을 FPGA thread 수로 나눈
값이다(모델 run의 CSV와 같은 단위).

  decode   <run 폴더>/compile_report.json의 decode phase
  prefill  <run 폴더>/report.json의 config_report prefill phase
run 폴더는 partition_wall_ms를 기록한 run(2026-12-03 이후 코드)이어야 한다. 결과: <run 폴더>/isolation.csv

usage: diagnose_silent_isolation.py <prefill|decode> <FPGA 개수> <run 폴더>
"""

import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pim_backend"))

import torch
from triton.backends.pim.residency import KEY
from triton.backends.pim.runtime import PIMSession

from torch_backend._autotuner import PIMConfig, target_model, target_spec
from torch_backend.config import PIMTorchConfig
from torch_backend.model_compile import KernelModule, kernel_inputs, random_tensor
from torch_backend.model_policy import KernelKey

PHASE = sys.argv[1]
FPGAS = int(sys.argv[2])
RUN = Path(sys.argv[3])
STAGES = ("alloc", "build", "desc_h2d", "layout_in", "h2d", "h2d_const", "invoke", "d2h", "layout_out")
# 조건 -> (warm-up 수, 호출 수, 매 호출 앞에 하는 일: None, "cpu" CPU 연산, "fresh" 입력 다시 쓰기)
CONDITIONS = {"compile": (1, 3, None), "long": (10, 30, None), "cpu_before": (10, 30, "cpu"),
              "fresh_inputs": (10, 30, "fresh")}


def kernel_key(kernel_class, cache):
    """KernelKey of a reported class. The report has no cache mask and dtypes; the cache entry of the
    class (same M, N, K, weight mask and instances, with a cache mask exactly when the class reads the
    cache) has them in its key."""
    m, n, k = kernel_class["mnk"]
    mask = "".join(str(int(flag)) for flag in kernel_class["weight_mask"])
    reads_cache = kernel_class["label"].startswith("kv ")
    keys = [key for key, entry in cache.items()
            if (entry["problem"]["M"], entry["problem"]["N"], entry["problem"]["K"]) in {(m, n, k), (n, m, k)}
            and f"|w{mask}|x{kernel_class['instances']}|" in key and ("|kv" in key) == reads_cache]
    fields = keys[0].split("|")
    kv = next((field[2:] for field in fields if field.startswith("kv")), "00")
    return KernelKey(mnk=(m, n, k), input_dtype=fields[2], output_dtype=fields[3], op=kernel_class["op"],
                     weight_mask=tuple(kernel_class["weight_mask"]), instances=kernel_class["instances"],
                     kv_mask=(kv[0] == "1", kv[1] == "1"), kv_transposed=kv.endswith("t"))


def measure(key, config, spec):
    """{condition: [one dict per call]} and the FPGAs of the kernel."""
    m, n, k = key.mnk
    weights = tuple(random_tensor(key.input_dtype, shape) if flag else None
                    for flag, shape in zip(key.weight_mask, ((m, k), (k, n))))
    module = KernelModule(key, weights).eval()
    inputs = kernel_inputs(key)

    def configure(gemms, spec):
        return {gemm.node: PIMTorchConfig(spec=spec, config=config, pack=key.has_kv) for gemm in gemms}

    cpu_input = torch.randn(32, 512, 512)
    results = {}
    torch._dynamo.reset()
    with PIMSession(spec) as session, torch.no_grad():
        plan, = session.prepare(
            {"kernel": ([module], inputs, configure)},
            kv_inputs={"kernel": lambda index, inputs: {KEY: inputs[0]}} if key.has_kv else None,
        )["kernel"]
        kernel, = plan.kernels
        session.enter_layer(plan)
        record = "run:" + kernel.name
        for condition, (warmup, calls, before_call) in CONDITIONS.items():
            for _ in range(warmup):
                session.run_model("kernel", *inputs)
            samples = []
            for _ in range(calls):
                if before_call == "cpu":
                    torch.softmax(cpu_input, dim=-1)
                if before_call == "fresh":
                    for tensor in inputs:
                        tensor.mul_(1)
                before = session.stats(native=False)["breakdown"][record]
                start = time.perf_counter_ns()
                session.run_model("kernel", *inputs)
                wall = (time.perf_counter_ns() - start) / 1e6
                after = session.stats(native=False)["breakdown"][record]
                samples.append({"wall": wall, "stub": after["wall_ms"] - before["wall_ms"],
                                **{stage: after[stage] - before[stage] for stage in STAGES}})
            results[condition] = samples
        fpgas = list(kernel.fpgas)
        session.release()
    return results, fpgas


def summary(condition, samples):
    if condition == "compile":
        # measure_kernel처럼 wall이 중앙값인 호출 하나의 값
        return sorted(samples, key=lambda sample: sample["wall"])[len(samples) // 2]
    return {name: statistics.median(sample[name] for sample in samples) for name in samples[0]}


if PHASE == "decode":
    classes = json.load(open(RUN / "compile_report.json"))["phases"]["decode"]["kernel_classes"]
else:
    classes = json.load(open(RUN / "report.json"))["config_report"]["phases"]["prefill"]["kernel_classes"]
cache = json.load(open(RUN / "autotune_cache.json"))
model_rows = {}
for name in ("gemm.csv", "attention.csv"):
    for row in csv.DictReader(open(RUN / name)):
        model_rows[(int(row["m"]), int(row["n"]), int(row["k"]), int(row["instances"]))] = row
spec = target_spec("aimx", num_units=FPGAS, base_fpga=0)

table = []
header = f"  {'condition':11s} {'wall':>7s} {'stub':>7s} " + " ".join(f"{stage:>10s}" for stage in STAGES)
for kernel_class in classes:
    key = kernel_key(kernel_class, cache)
    config = PIMConfig(**kernel_class["selected"]["config"])
    results, fpgas = measure(key, config, target_model(spec).kernel_target(key.problem, key.kv_transposed))
    print(f"{kernel_class['label']}  FPGA {fpgas}  E(report) {kernel_class['selected']['execution_ms']:.3f} ms",
          flush=True)
    print(header, flush=True)
    rows = {condition: summary(condition, samples) for condition, samples in results.items()}
    model = model_rows[(*key.mnk, key.instances)]
    calls = float(model["calls"])
    # 모델 쪽 wall은 kernel 호출 전체(partition wall), stub은 stub 호출이다
    rows["model run"] = {"wall": float(model["partition_wall_ms"]) / calls, "stub": float(model["wall_ms"]) / calls,
                         **{stage: float(model[stage]) / calls for stage in STAGES}}
    for condition, values in rows.items():
        print(f"  {condition:11s} {values['wall']:7.3f} {values['stub']:7.3f} "
              + " ".join(f"{values[stage]:10.3f}" for stage in STAGES), flush=True)
        table.append({"class": kernel_class["label"], "condition": condition,
                      "e_report_ms": kernel_class["selected"]["execution_ms"],
                      "wall_ms": values["wall"], "stub_ms": values["stub"],
                      **{stage: values[stage] for stage in STAGES}})

with open(RUN / "isolation.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
print(f"isolation.csv={RUN / 'isolation.csv'}", flush=True)
