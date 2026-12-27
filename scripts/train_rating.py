"""Trains the reader for blurred labels: python scripts/train_rating.py --output models/rating.pt

Add real labels to samples/labels first (see scripts/rating_pictures.py). `--hold-back 2.50_phone_b` keeps one out, to
test on it. About 0.5 to 1 s a step on a MacBook Air M5. 6,000 steps are a full training, 2,500 with `--weights`."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "backend"), str(Path(__file__).resolve().parent)]
from capqc.rating_net import SMALL, networks, normal  # noqa: E402
from rating_pictures import CUT, HEIGHT, WIDTH, Pictures  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Stream(IterableDataset):
    def __init__(self, held_back) -> None:
        self.held_back = tuple(held_back)

    def __iter__(self):
        cv2.setNumThreads(1)
        rng = np.random.default_rng([time.time_ns(), get_worker_info().id])
        maker = Pictures(self.held_back)
        while True:
            seen, where, digits, upright = maker.picture(rng)
            corners = (where @ np.array([[0, CUT[0], 0], [0, 0, CUT[1]], [1, 1, 1]], float)).T / [WIDTH, HEIGHT]
            # the finder is never exact, so the reader learns with cuts that are a little off
            turn, size = math.radians(rng.normal(0, 1.6)), np.exp(rng.normal(0, 0.045))
            c, s, (mx, my) = math.cos(turn) * size, math.sin(turn) * size, np.array(CUT) / 2
            off = np.array([[c, -s, mx - c * mx + s * my + rng.normal(0, 3.2)],
                            [s, c, my - s * mx - c * my + rng.normal(0, 2.4)], [0, 0, 1]])
            cut = cv2.warpAffine(seen, (np.vstack([where, [0, 0, 1]]) @ off)[:2], CUT,
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            small = cv2.resize(seen, SMALL, interpolation=cv2.INTER_AREA)
            yield (small[None], corners.reshape(-1).astype(np.float32), np.float32(upright), cut[None],
                   np.array(digits))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="go on from these")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hold-back", nargs="*", default=[], help="labels that are not used, for a fair test")
    args = parser.parse_args()

    _, finder, reader = networks()
    parts = {"f.": finder, "r.": reader}
    if args.weights:
        old = torch.load(args.weights, map_location="cpu", weights_only=True)
        for name, part in parts.items():
            part.load_state_dict({k[2:]: v.float() if v.is_floating_point() else v
                                  for k, v in old.items() if k.startswith(name)})
    for part in parts.values():
        part.to(DEVICE, memory_format=torch.channels_last).train()
    weights = [*finder.parameters(), *reader.parameters()]
    optimizer = torch.optim.AdamW(weights, 1e-3, weight_decay=0.02)
    rate = torch.optim.lr_scheduler.OneCycleLR(optimizer, 7e-4 if args.weights else 2e-3, total_steps=args.steps,
                                               pct_start=0.06)
    scaler = torch.amp.GradScaler(DEVICE, init_scale=1024.0, enabled=DEVICE != "cpu")
    mean = {n + k: v.detach().clone() for n, part in parts.items() for k, v in part.state_dict().items()}
    data = iter(DataLoader(Stream(args.hold_back), args.batch, num_workers=args.workers, prefetch_factor=4))
    begun, seen = time.time(), np.zeros(4)
    for step in range(1, args.steps + 1):
        small, corners, upright, cut, digits = (x.to(DEVICE) for x in next(data))
        small, cut = (normal(x.float()).to(memory_format=torch.channels_last) for x in (small, cut))
        with torch.autocast(DEVICE, torch.float16, enabled=DEVICE != "cpu"):
            place, answer = finder(small), reader(cut)
        place, answer, up = place.float(), answer.float(), upright > 0.5
        where = functional.smooth_l1_loss(place[up, :6], corners[up], beta=0.01) * 20
        way = functional.binary_cross_entropy_with_logits(place[:, 6], upright)
        read = functional.cross_entropy(answer[up].reshape(-1, 11), digits[up].reshape(-1))
        loss = where + way + read
        if (~up).any():
            loss = loss + 0.2 * functional.cross_entropy(answer[~up].reshape(-1, 11), digits[~up].reshape(-1))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(weights, 5.0)
        scaler.step(optimizer)
        scaler.update()
        rate.step()
        if step % 10 == 0:  # the mean of the last weights is steadier than the last ones
            keep = min(0.98, step / (step + 100))
            for name, part in parts.items():
                for key, value in part.state_dict().items():
                    old = mean[name + key]
                    mean[name + key] = old.mul(keep).add(value, alpha=1 - keep) if value.is_floating_point() else value
        if step % 25 == 0:
            right = (answer[up].argmax(-1) == digits[up]).all(-1).float().mean()
            seen += [where.item(), read.item(), right.item(), 1]
        if step % 500 == 0 or step == args.steps:
            print(f"{step} place {seen[0] / seen[3]:.3f} digits {seen[1] / seen[3]:.3f} all three right "
                  f"{seen[2] / seen[3]:.3f} {(time.time() - begun) / 60:.1f} min", flush=True)
            seen[:] = 0
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in mean.items()}, args.output)


if __name__ == "__main__":
    main()
