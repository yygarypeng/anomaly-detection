#!/usr/bin/env python3
"""
Background training script for FullRecoTeacherModelV3 (ParT-style, 128 particles).
No plots are generated here; training metrics are saved to JSON every epoch.

Examples:
  1) Clean training from scratch (recommended with safer LR=8e-4):
     nohup python3 -u train_teacher_v3.py --gpu 0 \
       > /root/anomaly-detection/outputs/trlog/train_v3.log 2>&1 &

  2) Resume from the saved Epoch 14 best checkpoint (fine-tune with lower LR):
     nohup python3 -u train_teacher_v3.py --gpu 0 \
       --resume /root/anomaly-detection/outputs/models/sig_33to37_44_49_50_teacher_v3.pt \
       --epochs 25 --lr 5e-4 --warmup_epochs 1 \
       > /root/anomaly-detection/outputs/trlog/train_v3_resume.log 2>&1 &
"""

import os
import sys
import json
import math
import time
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Train FullRecoTeacherModelV3 in the background.")

    # Hardware & paths
    parser.add_argument("--gpu", type=str, default="0", help="Which GPU id to use (e.g. '0' or '1').")
    parser.add_argument(
        "--script_dir",
        type=str,
        default="/root/anomaly-detection/scripts/sig_33to37_44_49_50",
        help="Folder that contains teacher_model_v3.py.",
    )
    parser.add_argument("--h5_path", type=str, default="/data/AD/sig_33to37_44_49_50/train_val.h5")
    parser.add_argument(
        "--model_out",
        type=str,
        default="/root/anomaly-detection/outputs/models/sig_33to37_44_49_50_teacher_v3.pt",
    )
    parser.add_argument(
        "--history_out",
        type=str,
        default="/root/anomaly-detection/outputs/trlog/sig_33to37_44_49_50_teacher_v3_history.json",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="/root/anomaly-detection/runs/sig_33to37_44_49_50_teacher_v3",
    )

    # Resume option (loads best model weights & config from a previous .pt file)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a saved .pt checkpoint to continue training from.",
    )

    # Training hyperparameters (safer defaults to avoid mid-training loss spikes)
    parser.add_argument("--seed", type=int, default=2330)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=8e-4, help="Peak learning rate (lowered from 1.5e-3 for stability).")
    parser.add_argument("--eta_min", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--grad_clip", type=float, default=0.5, help="Tighter grad clip to catch sudden spikes.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--chunks_per_buffer", type=int, default=1024)
    parser.add_argument("--max_particles", type=int, default=128)

    # VCReg weights
    parser.add_argument("--alpha_var", type=float, default=1.0)
    parser.add_argument("--beta_cov", type=float, default=0.1)
    parser.add_argument("--apply_on_hidden", action="store_true")

    # Model size defaults (matches your 1,788,520-parameter v3 setup)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num_part_layers", type=int, default=4)
    parser.add_argument("--num_cls_layers", type=int, default=1)
    parser.add_argument("--dim_feedforward", type=int, default=384)
    parser.add_argument("--pair_hidden", type=int, default=16)
    parser.add_argument("--group_dim", type=int, default=128)
    parser.add_argument("--pid_emb_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--latent_dim", type=int, default=32)

    # Logging control for background runs
    parser.add_argument("--log_every", type=int, default=500, help="Print progress every N batches when nohup is used.")
    return parser.parse_args()


# Parse args first so we can lock CUDA_VISIBLE_DEVICES BEFORE importing torch
ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu

import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

# Add both the script's own folder and --script_dir so teacher_model_v3.py is always found
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (THIS_DIR, ARGS.script_dir):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from teacher_model_v3 import FullRecoTeacherModelV3, CEVCRegLoss


PART_CONT_FEATURES = [
    "log1p_PT", "Eta", "sin_Phi", "cos_Phi", "log1p_Mass",
    "Charge", "signed_log1p_D0", "signed_log1p_DZ", "log1p_ErrorD0", "log1p_ErrorDZ",
]
MET_CONT_FEATURES = ["log1p_MET", "sin_Phi", "cos_Phi"]  # no MET_Eta


class H5FullRecoRawChunkDataset(IterableDataset):
    """
    Fast HDF5 loader aligned with 512-row chunks.
    Returns RAW (un-standardized) HDF5 values for the top `max_particles` particles,
    because Teacher v3 computes pairwise kinematics from raw units and normalizes inside.
    """

    def __init__(
        self,
        h5_path: str,
        split: str,
        proc_to_id: dict,
        met_obj: str,
        max_particles: int = 128,
        batch_size: int = 1024,
        chunk_rows: int = 512,
        chunks_per_buffer: int = 1024,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 2330,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.split = split
        self.proc_to_id = proc_to_id
        self.max_particles = max_particles
        self.batch_size = batch_size
        self.chunk_rows = chunk_rows
        self.chunks_per_buffer = chunks_per_buffer
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        self.part_keys = [f"FullReco_PUPPIPart_{f}" for f in PART_CONT_FEATURES]
        self.met_keys = [f"FullReco_{met_obj}_{f}" for f in MET_CONT_FEATURES]

        with h5py.File(self.h5_path, "r") as hf:
            self.n_rows = hf[f"{self.split}/process"].shape[0]

        self.chunks = [(s, min(s + chunk_rows, self.n_rows)) for s in range(0, self.n_rows, chunk_rows)]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n_rows // self.batch_size if self.drop_last else math.ceil(self.n_rows / self.batch_size)

    def _read_slice(self, grp, s: int, e: int):
        mp = self.max_particles
        part_raw = np.stack([grp[k][s:e, :mp] for k in self.part_keys], axis=-1).astype(np.float32, copy=False)
        part_pid = grp["FullReco_PUPPIPart_PID"][s:e, :mp].astype(np.int8, copy=False)
        part_mask = grp["FullReco_PUPPIPart_Mask"][s:e, :mp].astype(np.bool_, copy=False)
        met_raw = np.stack([grp[k][s:e] for k in self.met_keys], axis=-1).astype(np.float32, copy=False)

        ds_proc = grp["process"]
        raw_procs = ds_proc.asstr()[s:e] if hasattr(ds_proc, "asstr") else ds_proc[s:e]
        if len(raw_procs) > 0 and isinstance(raw_procs[0], (bytes, np.bytes_)):
            raw_procs = [p.decode("utf-8") for p in raw_procs]
        targets = np.fromiter((self.proc_to_id[p] for p in raw_procs), dtype=np.int16, count=e - s)

        # Keep padded slots strictly 0.0
        part_raw *= part_mask[..., None]
        return part_raw, part_pid, part_mask, met_raw, targets

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        rng = np.random.default_rng(self.seed + self.epoch * 1009 + worker_id)
        chunks = list(self.chunks)
        if self.shuffle:
            # All workers shuffle the chunk list the same way, then each takes its own slice
            global_rng = np.random.default_rng(self.seed + self.epoch * 1009)
            global_rng.shuffle(chunks)

        my_chunks = chunks[worker_id::num_workers]

        # Open HDF5 inside each worker so multiprocessing stays safe
        with h5py.File(self.h5_path, "r") as hf:
            grp = hf[self.split]

            for b_start in range(0, len(my_chunks), self.chunks_per_buffer):
                buf_chunks = my_chunks[b_start : b_start + self.chunks_per_buffer]

                px_list, pid_list, mask_list, mx_list, y_list = [], [], [], [], []
                for s, e in buf_chunks:
                    px, pid, mask, mx, y = self._read_slice(grp, s, e)
                    px_list.append(px)
                    pid_list.append(pid)
                    mask_list.append(mask)
                    mx_list.append(mx)
                    y_list.append(y)

                buf_px = np.concatenate(px_list, axis=0)
                buf_pid = np.concatenate(pid_list, axis=0)
                buf_mask = np.concatenate(mask_list, axis=0)
                buf_mx = np.concatenate(mx_list, axis=0)
                buf_y = np.concatenate(y_list, axis=0)

                n_buf = len(buf_y)
                if self.shuffle:
                    perm = rng.permutation(n_buf)
                    buf_px = buf_px[perm]
                    buf_pid = buf_pid[perm]
                    buf_mask = buf_mask[perm]
                    buf_mx = buf_mx[perm]
                    buf_y = buf_y[perm]

                for i in range(0, n_buf, self.batch_size):
                    j = i + self.batch_size
                    if j > n_buf:
                        if self.drop_last or (n_buf - i) < 2:
                            continue
                        j = n_buf

                    yield (
                        torch.from_numpy(buf_px[i:j]),
                        torch.from_numpy(buf_pid[i:j]).long(),
                        torch.from_numpy(buf_mask[i:j]),
                        torch.from_numpy(buf_mx[i:j]),
                        torch.from_numpy(buf_y[i:j]).long(),
                    )


def run_one_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    grad_clip: float = 0.5,
    apply_on_hidden: bool = False,
    log_every: int = 500,
    tag: str = "",
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_samples = 0
    total_correct = 0
    sum_loss = sum_ce = sum_var = sum_cov = 0.0
    skipped_batches = 0
    total_steps = len(loader.dataset)

    context = torch.enable_grad() if is_train else torch.no_grad()
    t_start = time.time()

    with context:
        for step, (part_raw, part_pid, part_mask, met_raw, targets) in enumerate(loader, start=1):
            part_raw = part_raw.to(device, non_blocking=True)
            part_pid = part_pid.to(device, non_blocking=True)
            part_mask = part_mask.to(device, non_blocking=True)
            met_raw = met_raw.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if apply_on_hidden:
                    logits, z_t, hidden_states = model(part_raw, part_pid, part_mask, met_raw, return_hidden=True)
                else:
                    logits, z_t = model(part_raw, part_pid, part_mask, met_raw, return_hidden=False)
                    hidden_states = None

            # Always compute CE + VCReg in float32 for numerical accuracy
            with torch.amp.autocast("cuda", enabled=False):
                h_fp32 = [h.float() for h in hidden_states] if hidden_states is not None else None
                loss, metrics = criterion(logits.float(), targets, z_t.float(), hidden_states=h_fp32)

            if is_train:
                # Skip any bad batch with NaN/Inf loss before it ruins model weights
                if not torch.isfinite(loss):
                    skipped_batches += 1
                    print(f"  [WARN] {tag} step {step}: non-finite loss, skipping batch.", flush=True)
                    continue

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if not torch.isfinite(grad_norm):
                    skipped_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    print(f"  [WARN] {tag} step {step}: non-finite grad norm, skipping step.", flush=True)
                    continue
                optimizer.step()

            bs = targets.size(0)
            preds = logits.argmax(dim=-1)
            correct = (preds == targets).sum().item()

            total_samples += bs
            total_correct += correct
            sum_loss += metrics["loss"] * bs
            sum_ce += metrics["ce"] * bs
            sum_var += metrics["var"] * bs
            sum_cov += metrics["cov"] * bs

            if log_every > 0 and (step % log_every == 0):
                dt = time.time() - t_start
                print(
                    f"  {tag} step {step:5d}/{total_steps} ({dt:5.1f}s) | "
                    f"loss={sum_loss/total_samples:.4f} (ce={sum_ce/total_samples:.4f}, "
                    f"cov={sum_cov/total_samples:.4f}, acc={total_correct/total_samples*100:.2f}%)",
                    flush=True,
                )

    return {
        "loss": sum_loss / max(total_samples, 1),
        "ce": sum_ce / max(total_samples, 1),
        "var": sum_var / max(total_samples, 1),
        "cov": sum_cov / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
        "skipped_batches": skipped_batches,
    }


def main():
    args = ARGS

    # Make sure all output folders exist (including outputs/trlog/)
    os.makedirs(os.path.dirname(os.path.abspath(args.model_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.history_out)), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Fix random seeds and turn on TF32 on A6000
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Read HDF5 metadata
    with h5py.File(args.h5_path, "r") as hf:
        n_train = hf["train/process"].shape[0]
        n_val = hf["val/process"].shape[0]

        raw_met = hf.attrs.get("met_object", "PUPPIMET")
        met_obj = raw_met.decode("utf-8") if isinstance(raw_met, bytes) else str(raw_met)

        seen_procs_attr = hf.attrs["seen_processes"]
        if isinstance(seen_procs_attr, bytes):
            seen_procs_attr = seen_procs_attr.decode("utf-8")
        seen_processes = json.loads(seen_procs_attr)

        stats_attr = hf.attrs["train_stats"]
        if isinstance(stats_attr, bytes):
            stats_attr = stats_attr.decode("utf-8")
        train_stats = json.loads(stats_attr)

    proc_to_id = {p: i for i, p in enumerate(seen_processes)}
    id_to_proc = {i: p for i, p in enumerate(seen_processes)}
    num_classes = len(seen_processes)

    # 2. Build model config (or reuse the exact config from --resume checkpoint)
    resume_ckpt = None
    start_epoch = 1
    best_val_loss = float("inf")
    history = []

    if args.resume is not None:
        print(f"Resuming from checkpoint: {args.resume}", flush=True)
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_config = dict(resume_ckpt["model_config"])
        max_particles = model_config.get("max_particles", args.max_particles)
        best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))
        prev_epoch = int(resume_ckpt.get("epoch", 0))
        start_epoch = prev_epoch + 1

        # Keep clean history up to the best saved epoch (drops post-spike epochs if any)
        prev_hist = resume_ckpt.get("history", [])
        history = [h for h in prev_hist if h.get("epoch", 0) <= prev_epoch]
        print(
            f"Loaded best epoch {prev_epoch} | best_val_loss={best_val_loss:.4f} | "
            f"will train epochs {start_epoch} -> {prev_epoch + args.epochs}",
            flush=True,
        )
    else:
        max_particles = args.max_particles
        model_config = dict(
            max_particles=max_particles,
            num_part_cont=len(PART_CONT_FEATURES),
            num_pid_classes=6,
            pid_emb_dim=args.pid_emb_dim,
            num_met_feats=len(MET_CONT_FEATURES),
            d_model=args.d_model,
            nhead=args.nhead,
            num_part_layers=args.num_part_layers,
            num_cls_layers=args.num_cls_layers,
            dim_feedforward=args.dim_feedforward,
            pair_hidden=args.pair_hidden,
            group_dim=args.group_dim,
            dropout=args.dropout,
            latent_dim=args.latent_dim,
            num_classes=num_classes,
        )

    print("=" * 80, flush=True)
    print(f"Device: {device} (GPU {args.gpu}) | Seed: {args.seed}", flush=True)
    print(f"Train: {n_train:,} | Val: {n_val:,} | Classes: {num_classes} | MET: {met_obj}", flush=True)
    print(f"Batch size: {args.batch_size} | Buffer chunks: {args.chunks_per_buffer} | Max particles: {max_particles}", flush=True)
    print(f"LR: {args.lr:.2e} -> {args.eta_min:.2e} | Warmup: {args.warmup_epochs} | Grad clip: {args.grad_clip}", flush=True)
    print(f"Model out  : {args.model_out}", flush=True)
    print(f"History out: {args.history_out}", flush=True)
    print(f"Model config: {model_config}", flush=True)
    print("=" * 80, flush=True)

    # 3. Datasets & DataLoaders
    train_dataset = H5FullRecoRawChunkDataset(
        args.h5_path, "train", proc_to_id, met_obj,
        max_particles=max_particles, batch_size=args.batch_size,
        chunks_per_buffer=args.chunks_per_buffer, shuffle=True, drop_last=True, seed=args.seed,
    )
    # Fixed-seed shuffled val so Val VCReg stats match Train stats fairly across all epochs
    val_dataset = H5FullRecoRawChunkDataset(
        args.h5_path, "val", proc_to_id, met_obj,
        max_particles=max_particles, batch_size=args.batch_size,
        chunks_per_buffer=args.chunks_per_buffer, shuffle=True, drop_last=True, seed=args.seed,
    )

    # Keep persistent_workers=False so train_dataset.set_epoch(epoch) really reshuffles every epoch
    train_loader = DataLoader(
        train_dataset, batch_size=None, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=None, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=False,
    )

    # 4. Build model & load normalization stats
    model = FullRecoTeacherModelV3(**model_config).to(device)

    part_keys = [f"FullReco_PUPPIPart_{f}" for f in PART_CONT_FEATURES]
    met_keys = [f"FullReco_{met_obj}_{f}" for f in MET_CONT_FEATURES]
    part_mean = [train_stats[k]["mean"] for k in part_keys]
    part_std = [max(train_stats[k]["std"], 1e-6) for k in part_keys]
    met_mean = [train_stats[k]["mean"] for k in met_keys]
    met_std = [max(train_stats[k]["std"], 1e-6) for k in met_keys]
    model.set_norm_stats(part_mean, part_std, met_mean, met_std)

    if resume_ckpt is not None:
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in resume_ckpt["model_state_dict"].items()}
        model.load_state_dict(state_dict)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FullRecoTeacherModelV3 trainable parameters: {n_params:,}", flush=True)

    # 5. Loss, Optimizer & LR Scheduler (Warmup + Cosine over `args.epochs` epochs)
    criterion = CEVCRegLoss(
        alpha_var=args.alpha_var,
        beta_cov=args.beta_cov,
        gamma=1.0,
        class_weights=None,
        apply_on_hidden=args.apply_on_hidden,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_run_epochs = args.epochs
    end_epoch = start_epoch + total_run_epochs - 1

    def lr_lambda(step_idx: int) -> float:
        # step_idx goes from 0 to total_run_epochs - 1
        if args.warmup_epochs > 0 and step_idx < args.warmup_epochs:
            return 0.1 + 0.9 * (step_idx / args.warmup_epochs)
        progress = (step_idx - args.warmup_epochs) / max(1, total_run_epochs - 1 - args.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        min_ratio = args.eta_min / args.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    writer = SummaryWriter(log_dir=args.log_dir)

    # 6. Training Loop
    for run_idx in range(total_run_epochs):
        epoch = start_epoch + run_idx
        t0 = time.time()
        train_dataset.set_epoch(epoch)  # reshuffle train chunks; do NOT call on val_dataset
        cur_lr = optimizer.param_groups[0]["lr"]

        tr = run_one_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, grad_clip=args.grad_clip,
            apply_on_hidden=args.apply_on_hidden,
            log_every=args.log_every,
            tag=f"[Ep {epoch:02d}/{end_epoch} Train]",
        )
        va = run_one_epoch(
            model, val_loader, criterion, device,
            optimizer=None, apply_on_hidden=args.apply_on_hidden,
            log_every=0,
            tag=f"[Ep {epoch:02d}/{end_epoch} Val]",
        )

        scheduler.step()
        elapsed = time.time() - t0

        for k in ["loss", "ce", "var", "cov", "acc"]:
            writer.add_scalar(f"train/{k}", tr[k], epoch)
            writer.add_scalar(f"val/{k}", va[k], epoch)
        writer.add_scalar("lr", cur_lr, epoch)

        tr_clean = {k: tr[k] for k in ("loss", "ce", "var", "cov", "acc")}
        va_clean = {k: va[k] for k in ("loss", "ce", "var", "cov", "acc")}
        history.append({"epoch": epoch, "lr": cur_lr, "train": tr_clean, "val": va_clean})

        # Save JSON log every epoch atomically so a sudden crash never corrupts the file
        tmp_hist = args.history_out + ".tmp"
        with open(tmp_hist, "w") as f:
            json.dump(history, f, indent=2)
        os.replace(tmp_hist, args.history_out)

        saved_flag = ""
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            checkpoint = {
                "epoch": epoch,
                "seed": args.seed,
                "model_version": "v3_part_style",
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "vcreg_config": {
                    "alpha_var": args.alpha_var,
                    "beta_cov": args.beta_cov,
                    "apply_on_hidden": args.apply_on_hidden,
                },
                "part_features": PART_CONT_FEATURES,
                "met_features": MET_CONT_FEATURES,
                "met_object": met_obj,
                "process_to_id": proc_to_id,
                "id_to_process": id_to_proc,
                "train_stats": train_stats,
                "best_val_loss": best_val_loss,
                "best_val_acc": va["acc"],
                "history": history,
            }
            tmp_ckpt = args.model_out + ".tmp"
            torch.save(checkpoint, tmp_ckpt)
            os.replace(tmp_ckpt, args.model_out)
            saved_flag = "  <-- saved best"

        skip_note = f" | skipped={tr['skipped_batches']}" if tr["skipped_batches"] > 0 else ""
        print(
            f"Epoch {epoch:02d}/{end_epoch} ({elapsed:6.1f}s) | lr={cur_lr:.2e} | "
            f"Train loss={tr['loss']:.4f} (ce={tr['ce']:.4f}, var={tr['var']:.4f}, cov={tr['cov']:.4f}, acc={tr['acc']*100:.2f}%) | "
            f"Val loss={va['loss']:.4f} (ce={va['ce']:.4f}, var={va['var']:.4f}, cov={va['cov']:.4f}, acc={va['acc']*100:.2f}%)"
            f"{skip_note}{saved_flag}",
            flush=True,
        )

    writer.close()
    print(f"\nTraining finished! Best model saved to: {args.model_out} (best_val_loss={best_val_loss:.4f})", flush=True)


if __name__ == "__main__":
    main()
