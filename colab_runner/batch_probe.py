import gc

import torch


def largest_batch(detector, length, fp16, sample_count):
    """Measure full-length forward, backward and AdamW steps on the training GPU."""
    initial = {k: v.detach().cpu().clone() for k, v in detector.state_dict().items()}

    def trial(size):
        ids = torch.ones((size, length), device="cuda", dtype=torch.long)
        encoding = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        labels = torch.zeros(size, device="cuda", dtype=torch.long)
        optimizer = torch.optim.AdamW(detector.parameters(), lr=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=fp16, init_scale=1.0)
        # The second backward pass runs with Adam's two moment tensors allocated.
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = torch.nn.functional.cross_entropy(detector(encoding), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if not optimizer.state:
                raise RuntimeError("Non-finite gradients during batch probing.")
        torch.cuda.synchronize()

    def fits(size):
        try:
            trial(size)
            ok = True
        except torch.cuda.OutOfMemoryError:
            ok = False
        detector.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Batch probe at {length} tokens: {size} -> {'fits' if ok else 'OOM'}", flush=True)
        return ok

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        low, high = 0, min(32, sample_count)
        while fits(high):
            low = high
            if high == sample_count:
                break
            high = min(2 * high, sample_count)
        while high - low > 1:
            mid = (low + high) // 2
            if fits(mid):
                low = mid
            else:
                high = mid
    detector.load_state_dict(initial)
    if low == 0:
        raise RuntimeError("A batch of one full-length document exceeds this GPU's memory.")
    return low
