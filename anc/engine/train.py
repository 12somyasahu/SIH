"""Training loop, sized for a 6 GB laptop GPU.

Concessions the hardware forces, all of them deliberate:

* **AMP (fp16) with fp32 STFT.** FFTs are unreliable in half precision, so
  analysis/synthesis and the loss stay fp32 and only the network body is
  autocast. This is the difference between a batch that fits and one that does
  not, and it costs nothing measurable in quality.
* **Gradient accumulation** so effective batch size is decoupled from VRAM.
* **Time-limited epochs.** A laptop 3050 thermally throttles; runs are budgeted
  in wall-clock minutes rather than epochs so an overnight run has a predictable
  end.
* **Append-only JSONL ledger.** Every validation writes one line with the step,
  the metrics and the config hash. Over four weeks of iteration this is the only
  reliable way to answer "was that change actually an improvement?", and it
  takes ten lines to build.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from hashlib import sha1
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..audio import to_ri
from ..losses import EnhancementLoss, LossWeights, si_snr

__all__ = ["TrainConfig", "Trainer"]


@dataclass
class TrainConfig:
    steps: int = 60_000
    batch_size: int = 8
    accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 1e-5
    warmup: int = 1_000
    grad_clip: float = 5.0
    amp: bool = True
    num_workers: int = 4
    val_every: int = 2_000
    log_every: int = 50
    ckpt_every: int = 2_000
    max_minutes: float | None = None      # wall-clock budget; None = unlimited
    out_dir: str = "artifacts/runs/dev"
    loss: LossWeights = field(default_factory=LossWeights)
    seed: int = 0

    def fingerprint(self) -> str:
        return sha1(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:10]


class Trainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds=None,
        cfg: TrainConfig | None = None,
        device: str | None = None,
    ):
        self.cfg = cfg or TrainConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.train_ds = train_ds
        self.val_ds = val_ds

        self.out = Path(self.cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ledger = self.out / "ledger.jsonl"

        self.opt = torch.optim.AdamW(
            model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.amp and self.device.type == "cuda")
        self.criterion = EnhancementLoss(
            n_fft=model.cfg.n_fft, hop=model.cfg.hop_length, weights=self.cfg.loss
        ).to(self.device)
        self.step = 0
        self.want_ref = model.cfg.n_mics == 2

    # ------------------------------------------------------------------ #
    def _loader(self, ds, shuffle: bool, bs: int | None = None) -> DataLoader:
        from ..data.dataset import collate

        return DataLoader(
            ds,
            batch_size=bs or self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            collate_fn=collate,
            pin_memory=self.device.type == "cuda",
            drop_last=shuffle,
            persistent_workers=self.cfg.num_workers > 0,
        )

    def _lr_at(self, step: int) -> float:
        if step < self.cfg.warmup:
            return self.cfg.lr * (step + 1) / self.cfg.warmup
        p = (step - self.cfg.warmup) / max(1, self.cfg.steps - self.cfg.warmup)
        return self.cfg.lr * 0.5 * (1 + torch.cos(torch.tensor(p * 3.14159265)).item())

    # ------------------------------------------------------------------ #
    def _forward(self, batch) -> tuple[torch.Tensor, dict]:
        m = self.model
        noisy = batch["noisy"].to(self.device, non_blocking=True)
        clean = batch["clean"].to(self.device, non_blocking=True)
        noise = batch["noise"].to(self.device, non_blocking=True)
        ref = batch["ref"].to(self.device, non_blocking=True) if self.want_ref else None

        # fp32 analysis -- FFT in fp16 is not worth the debugging
        spec_ri = to_ri(m.stft(noisy))
        ref_ri = to_ri(m.stft(ref)) if ref is not None else None
        clean_ri = to_ri(m.stft(clean))

        amp_on = self.cfg.amp and self.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=amp_on):
            est_ri, _ = m(spec_ri, ref_ri)
        est_ri = est_ri.float()

        est_wav = m.stft.inverse(torch.complex(est_ri[:, 0], est_ri[:, 1]), length=clean.shape[-1])
        return self.criterion(est_ri, clean_ri, est_wav, clean, noise)

    # ------------------------------------------------------------------ #
    def train(self) -> dict:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        loader = self._loader(self.train_ds, shuffle=False)
        t_start = time.perf_counter()
        run_loss, n_acc = 0.0, 0
        epoch = 0

        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        done = False

        while not done:
            if hasattr(self.train_ds, "set_epoch"):
                self.train_ds.set_epoch(epoch)
            for batch in loader:
                lr = self._lr_at(self.step)
                for g in self.opt.param_groups:
                    g["lr"] = lr

                loss, parts = self._forward(batch)
                self.scaler.scale(loss / cfg.accum).backward()
                run_loss += parts["total"]
                n_acc += 1

                if n_acc % cfg.accum == 0:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                    self.opt.zero_grad(set_to_none=True)
                    self.step += 1

                    if self.step % cfg.log_every == 0:
                        el = (time.perf_counter() - t_start) / 60
                        print(
                            f"step {self.step:6d} | loss {run_loss / n_acc:.4f} | "
                            f"lr {lr:.2e} | {el:.1f} min",
                            flush=True,
                        )
                        run_loss, n_acc = 0.0, 0

                    if self.val_ds is not None and self.step % cfg.val_every == 0:
                        self._validate()
                    if self.step % cfg.ckpt_every == 0:
                        self.save("last.pt")

                    if self.step >= cfg.steps:
                        done = True
                        break
                    if cfg.max_minutes and (time.perf_counter() - t_start) / 60 > cfg.max_minutes:
                        print(f"wall-clock budget of {cfg.max_minutes} min reached", flush=True)
                        done = True
                        break
            epoch += 1

        self.save("last.pt")
        if self.val_ds is not None:
            self._validate()
        return {"steps": self.step, "minutes": (time.perf_counter() - t_start) / 60}

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _validate(self) -> dict:
        self.model.eval()
        loader = self._loader(self.val_ds, shuffle=False, bs=max(1, self.cfg.batch_size // 2))
        tot, n, sis = 0.0, 0, []
        for batch in loader:
            loss, _ = self._forward(batch)
            tot += float(loss)
            n += 1
            clean = batch["clean"].to(self.device)
            noisy = batch["noisy"].to(self.device)
            est = self.model.enhance_waveform(noisy, batch["ref"].to(self.device) if self.want_ref else None)
            sis.append(si_snr(est, clean).mean().item())
        rec = {
            "step": self.step,
            "val_loss": tot / max(1, n),
            "val_si_snr": sum(sis) / max(1, len(sis)),
            "cfg": self.cfg.fingerprint(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  [val] loss {rec['val_loss']:.4f}  SI-SNR {rec['val_si_snr']:.2f} dB", flush=True)
        self.model.train()
        return rec

    # ------------------------------------------------------------------ #
    def save(self, name: str = "last.pt") -> Path:
        p = self.out / name
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "model_cfg": asdict(self.model.cfg),
                "opt": self.opt.state_dict(),
                "train_cfg": asdict(self.cfg),
            },
            p,
        )
        return p

    def load(self, path: str | Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
        self.step = ck.get("step", 0)
