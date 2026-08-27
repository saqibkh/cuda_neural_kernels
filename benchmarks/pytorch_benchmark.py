import torch


WARMUP_ITERS = 10
SIZES = [128, 256, 512, 1024, 2048]


def measured_iterations(size: int) -> int:
    if size <= 256:
        return 200
    if size <= 512:
        return 100
    if size <= 1024:
        return 50
    return 20


def make_inputs(size: int):
    a = (((torch.arange(size * size, device="cuda") % 100) - 50) / 100.0).float()
    b = (((torch.arange(size * size, device="cuda") % 80) - 40) / 80.0).float()
    bias = (((torch.arange(size, device="cuda") % 20) - 10) / 20.0).float()
    return a.view(size, size), b.view(size, size), bias


def benchmark(fn, iterations: int) -> float:
    for _ in range(WARMUP_ITERS):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iterations):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch is required.")

    print("size,pytorch_gemm_ms,pytorch_full_op_ms")
    for size in SIZES:
        iterations = measured_iterations(size)
        a, b, bias = make_inputs(size)

        gemm_ms = benchmark(lambda: a @ b, iterations)
        full_ms = benchmark(lambda: torch.relu((a @ b) + bias), iterations)
        print(f"{size},{gemm_ms:.6f},{full_ms:.6f}")


if __name__ == "__main__":
    main()
