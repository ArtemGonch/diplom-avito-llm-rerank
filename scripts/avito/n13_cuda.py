"""Batch lookup of salted numerical model phrase keys on one H100."""

from pathlib import Path
import numpy as np
import torch
import json
from hashlib import sha256
import time


def run():
    assert "H100" in torch.cuda.get_device_name()
    data = np.load("keys.npz")
    q, c = [torch.as_tensor(data[k], device="cuda") for k in ["phrases", "catalog"]]
    start = time.monotonic()
    keys, idx = c.sort()
    lo = torch.searchsorted(keys, q)
    hi = torch.searchsorted(keys, q, right=True)
    matches = torch.where(hi - lo == 1, idx[lo.clamp(max=len(c) - 1)], -1)
    torch.cuda.synchronize()
    stats = dict(
        device=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        queries=len(q),
        catalog=len(c),
        unique_hits=int((matches >= 0).sum()),
        input_sha=sha256(Path("keys.npz").read_bytes()).hexdigest(),
    )
    np.save("matches.npy", matches.cpu().numpy())
    Path("cuda.json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    run()
