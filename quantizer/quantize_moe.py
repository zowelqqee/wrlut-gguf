#!/usr/bin/env python3
"""
Fast, resumable, low-VRAM streaming 4D Vector Quantization (WR-LUT2 / WR-LUT3 / WR-LUT4)
quantizer for 3D MoE expert tensors in GGUF (Q8_0 / F16 / BF16 / F32) models.
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def safe_name(tname: str) -> str:
    return tname.replace("/", "_").replace(".", "_")


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def skip_val(f, vtype: int) -> None:
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_VAL_SIZES:
            f.seek(GGUF_VAL_SIZES[et] * cnt, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        f.seek(GGUF_VAL_SIZES[vtype], 1)


def parse_gguf_tensors(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == GGUF_MAGIC, f"Not a GGUF file: {path}"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vtype)
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
        data_start = align_up(f.tell(), alignment)
    return data_start, tensors


def dequant_q8_0_to_f32(raw_u8: np.ndarray, nelems: int) -> np.ndarray:
    n_blocks = nelems // 32
    assert raw_u8.size == n_blocks * 34
    blocks = raw_u8.reshape(n_blocks, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(nelems)


def load_tensor_f32(src_path: str, data_start: int, t: dict) -> np.ndarray:
    dims = t["dims"]
    nelems = 1
    for d in dims:
        nelems *= d
    ttype = t["type"]
    if ttype == GGML_TYPE_Q8_0:
        nbytes = (nelems // 32) * 34
    elif ttype == GGML_TYPE_F32:
        nbytes = nelems * 4
    elif ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        nbytes = nelems * 2
    else:
        raise ValueError(f"Unsupported source GGML type {ttype} for {t['name']} (use Q8_0, F16, BF16, or F32)")

    raw = np.empty(nbytes, dtype=np.uint8)
    with open(src_path, "rb") as f:
        f.seek(data_start + t["offset"])
        assert f.readinto(raw) == nbytes

    if ttype == GGML_TYPE_Q8_0:
        arr = dequant_q8_0_to_f32(raw, nelems)
    elif ttype == GGML_TYPE_F32:
        arr = raw.view(np.float32).copy()
    elif ttype == GGML_TYPE_F16:
        arr = raw.view(np.float16).astype(np.float32)
    else:  # BF16
        u32 = raw.view(np.uint16).astype(np.uint32) << 16
        arr = u32.view(np.float32)
    return arr.reshape(tuple(reversed(dims)))


def fast_nearest_chunked(tgt: torch.Tensor, C: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    G, N, _ = tgt.shape
    c_norm2 = 0.5 * (C * C).sum(dim=-1).unsqueeze(1)
    CT = C.transpose(1, 2)
    if N <= chunk:
        return (torch.bmm(tgt, CT) - c_norm2).argmax(dim=-1)
    out = torch.empty((G, N), device=tgt.device, dtype=torch.int64)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        out[:, i:j] = (torch.bmm(tgt[:, i:j, :], CT) - c_norm2).argmax(dim=-1)
    return out


@torch.no_grad()
def fit_codebook_wrlut(U_sample: torch.Tensor, M: int = 3, km_iters: int = 14, refine_passes: int = 8, seed: int = 42):
    G, N_s, g = U_sample.shape
    K = 16
    gen = torch.Generator(device=U_sample.device).manual_seed(seed)
    C_list = []
    code_list = []

    def gather_q(C, codes):
        return torch.gather(C, 1, codes.long().unsqueeze(-1).expand(G, N_s, g))

    def run_stage(tgt, C_init, iters):
        C = C_init
        ones_chunk = torch.ones((G, 4096, 1), device=tgt.device, dtype=tgt.dtype)
        for _ in range(iters):
            codes = fast_nearest_chunked(tgt, C, chunk=4096)
            new_C = torch.zeros_like(C)
            cnt = torch.zeros((G, K, 1), device=tgt.device, dtype=tgt.dtype)
            for i in range(0, N_s, 4096):
                j = min(N_s, i + 4096)
                c_ij = codes[:, i:j].unsqueeze(-1)
                new_C.scatter_add_(1, c_ij.expand(G, j - i, g), tgt[:, i:j, :])
                cnt.scatter_add_(1, c_ij, ones_chunk[:, : j - i, :])
            C = torch.where(cnt > 0.5, new_C / cnt.clamp(min=1.0), C)
        codes = fast_nearest_chunked(tgt, C, chunk=4096).to(torch.uint8)
        return C, codes

    R = U_sample.clone()
    for _ in range(M):
        idx0 = torch.randint(0, N_s, (G, K), generator=gen, device=U_sample.device)
        C0 = torch.gather(R, 1, idx0.unsqueeze(-1).expand(G, K, g)).clone()
        C, codes = run_stage(R, C0, km_iters)
        C_list.append(C)
        code_list.append(codes)
        R -= gather_q(C, codes)
    del R

    for _ in range(refine_passes):
        tot = torch.zeros_like(U_sample)
        for st in range(M):
            tot += gather_q(C_list[st], code_list[st])
        for st in range(M):
            q_old = gather_q(C_list[st], code_list[st])
            tot -= q_old
            del q_old
            tgt = U_sample - tot
            C_new, codes_new = run_stage(tgt, C_list[st], 2)
            del tgt
            C_list[st] = C_new
            code_list[st] = codes_new
            tot += gather_q(C_new, codes_new)
        del tot

    C_all = torch.stack(C_list, dim=0)  # [M, G, 16, 4]
    C_f16_np = C_all.to(torch.float16).cpu().numpy()
    C_f32_rt = C_all.to(torch.float16).to(torch.float32)
    return C_f16_np, C_f32_rt


@torch.no_grad()
def encode_and_pack_expert(W_e: torch.Tensor, C_fp16: torch.Tensor, encode_passes: int = 6):
    m, n = W_e.shape
    M, G, K, g = C_fp16.shape
    P = M * G
    alpha = torch.sqrt((W_e * W_e).mean(dim=1, keepdim=True)).clamp(min=1e-6)
    Ug = (W_e / alpha).view(m, G, g).permute(1, 0, 2).contiguous()  # [G, m, 4]

    R = Ug.clone()
    code_list, q_list = [], []
    for st in range(M):
        C = C_fp16[st]
        codes = fast_nearest_chunked(R, C, chunk=4096)
        q = torch.gather(C, 1, codes.unsqueeze(-1).expand(G, m, g))
        code_list.append(codes)
        q_list.append(q)
        R = R - q
    del R

    tot = sum(q_list)
    for _ in range(encode_passes):
        for st in range(M):
            tgt = Ug - (tot - q_list[st])
            C = C_fp16[st]
            codes = fast_nearest_chunked(tgt, C, chunk=4096)
            q_new = torch.gather(C, 1, codes.unsqueeze(-1).expand(G, m, g))
            tot = tot - q_list[st] + q_new
            code_list[st] = codes
            q_list[st] = q_new

    U_hat = tot
    num = (U_hat * Ug).sum(dim=(0, 2))
    den = (U_hat * U_hat).sum(dim=(0, 2)).clamp(min=1e-12)
    scale_corr = (num / den).clamp(min=0.5, max=1.5)
    alpha_opt = alpha.squeeze(1) * scale_corr

    W_hat = (U_hat.permute(1, 0, 2).contiguous().view(m, n)) * alpha_opt.unsqueeze(1)
    diff = W_hat - W_e
    err2 = (diff * diff).sum().item()
    ref2 = (W_e * W_e).sum().item()
    hat2 = (W_hat * W_hat).sum().item()
    dot = (W_hat * W_e).sum().item()

    codes_all = torch.cat(code_list, dim=0).to(torch.int32)
    codes_8 = codes_all.view(P // 8, 8, m)
    packed = torch.zeros((P // 8, m), device=W_e.device, dtype=torch.int32)
    for sub in range(8):
        packed |= codes_8[:, sub, :] << (sub * 4)

    return (
        packed.cpu().numpy().view(np.uint32),
        alpha_opt.cpu().numpy().astype(np.float32),
        err2,
        ref2,
        hat2,
        dot,
    )


def wait_for_vram(device: torch.device, min_free_gib: float) -> None:
    if min_free_gib <= 0:
        return
    while True:
        free_b, _ = torch.cuda.mem_get_info(device)
        if free_b >= min_free_gib * (1024 ** 3):
            return
        print(f"  [VRAM guard] only {free_b / 1024**3:.2f} GiB free, waiting 5s...", flush=True)
        time.sleep(5)


def ckpt_complete(ckpt_dir: str, t: dict, M: int) -> bool:
    base = os.path.join(ckpt_dir, safe_name(t["name"]))
    if not os.path.exists(base + ".done.json"):
        return False
    n_in, m_out, E = t["dims"]
    P = (n_in // 4) * M
    exp_codes = E * (P // 8) * m_out * 4
    exp_cb = P * 16 * 4 * 2
    exp_alpha = E * m_out * 4
    return (
        os.path.exists(base + ".codes")
        and os.path.getsize(base + ".codes") == exp_codes
        and os.path.exists(base + ".cb")
        and os.path.getsize(base + ".cb") == exp_cb
        and os.path.exists(base + ".alpha")
        and os.path.getsize(base + ".alpha") == exp_alpha
    )


def quantize_one_tensor(
    src_path: str,
    data_start: int,
    t: dict,
    M: int,
    ckpt_dir: str,
    worker_tag: str,
    device: torch.device,
    min_free_gib: float,
    km_iters: int,
    refine_passes: int,
    encode_passes: int,
) -> None:
    t0 = time.time()
    wait_for_vram(device, min_free_gib)
    W_cpu = load_tensor_f32(src_path, data_start, t)  # [E, m_out, n_in]
    E, m, n = W_cpu.shape
    assert n % 32 == 0, f"n_in={n} must be divisible by 32 for WR-LUT ({t['name']})"
    G = n // 4
    P = M * G
    P8 = P // 8
    rng = np.random.default_rng(42 + abs(hash(t["name"])) % 100000)

    sample_cap = 16384
    per_exp = max(1, min(m, sample_cap // E))
    chunks = []
    for e in range(E):
        if per_exp == m:
            We = torch.from_numpy(W_cpu[e]).to(device)
        else:
            idx = rng.choice(m, size=per_exp, replace=False)
            We = torch.from_numpy(W_cpu[e, idx]).to(device)
        alp = torch.sqrt((We * We).mean(dim=1, keepdim=True)).clamp(min=1e-6)
        chunks.append((We / alp).view(-1, G, 4))
        del We, alp
    U_s = torch.cat(chunks, dim=0).permute(1, 0, 2).contiguous()  # [G, N_s, 4]
    del chunks
    c_f16, c_rt = fit_codebook_wrlut(U_s, M=M, km_iters=km_iters, refine_passes=refine_passes, seed=42)
    cb_f16 = c_f16.reshape(P, 16, 4)
    del U_s
    torch.cuda.empty_cache()

    codes_all = np.empty((E, P8, m), dtype=np.uint32)
    alpha_all = np.empty((E, m), dtype=np.float32)

    tot_err2 = 0.0
    tot_ref2 = 0.0
    tot_hat2 = 0.0
    tot_dot = 0.0
    exp_rmses = []

    for e in range(E):
        We = torch.from_numpy(W_cpu[e]).to(device)
        pk, a_opt, e2, r2, h2, dt = encode_and_pack_expert(We, c_rt, encode_passes=encode_passes)
        codes_all[e] = pk
        alpha_all[e] = a_opt
        tot_err2 += e2
        tot_ref2 += r2
        tot_hat2 += h2
        tot_dot += dt
        exp_rmses.append(math.sqrt(e2 / max(r2, 1e-12)))
        del We

    del c_rt, W_cpu
    torch.cuda.empty_cache()

    base = os.path.join(ckpt_dir, safe_name(t["name"]))

    def atomic_write_arr(path, arr):
        tmp = path + f".tmp.{os.getpid()}"
        arr.tofile(tmp)
        os.replace(tmp, path)

    atomic_write_arr(base + ".codes", codes_all)
    atomic_write_arr(base + ".cb", cb_f16)
    atomic_write_arr(base + ".alpha", alpha_all)

    w_rmse = math.sqrt(tot_err2 / max(tot_ref2, 1e-12))
    w_cos = tot_dot / math.sqrt(max(tot_ref2 * tot_hat2, 1e-12))
    elapsed = time.time() - t0
    meta = {
        "name": t["name"],
        "orig_type": t["type"],
        "dims": t["dims"],
        "M": M,
        "K_cb": 1,
        "w_rel_rmse": round(w_rmse, 6),
        "w_nmse": round(w_rmse ** 2, 6),
        "w_cos": round(w_cos, 6),
        "p95_exp_rmse": round(float(np.percentile(exp_rmses, 95)), 6),
        "max_exp_rmse": round(float(np.max(exp_rmses)), 6),
        "elapsed_s": round(elapsed, 2),
        "worker": worker_tag,
    }
    tmp_j = base + f".done.json.tmp.{os.getpid()}"
    with open(tmp_j, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_j, base + ".done.json")
    print(
        f"[{worker_tag}] DONE {t['name']:32s} (M={M}) rmse={w_rmse:.5f} cos={w_cos:.6f} "
        f"max_e={meta['max_exp_rmse']:.5f} {elapsed:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Streaming GPU WR-LUT2/3/4 quantizer for 3D MoE GGUF tensors.")
    ap.add_argument("--src-gguf", required=True, help="Source GGUF file (or shard 1 of split GGUF) in Q8_0/F16/BF16/F32")
    ap.add_argument("--M", type=int, required=True, choices=[2, 3, 4], help="Number of 4D residual VQ stages (2/3/4 bpw)")
    ap.add_argument("--ckpt-dir", required=True, help="Directory for resumable quantized tensor checkpoints")
    ap.add_argument("--tensor-filter", default="exps.weight", help="Substring filter for 3D MoE tensors (default: exps.weight)")
    ap.add_argument(
        "--middle-deltanet-gate-up",
        action="store_true",
        help="Quantize only ffn_gate_exps & ffn_up_exps of middle DeltaNet layers (blk.4..35 with .ssm_) — ideal for WR-LUT2.5-256K (M=2)",
    )
    ap.add_argument("--worker-tag", default="w0", help="Worker label for multi-GPU parallel runs")
    ap.add_argument("--vram-fraction", type=float, default=0.75, help="Optional PyTorch CUDA memory fraction cap (0..1)")
    ap.add_argument("--min-free-gib", type=float, default=1.5, help="Wait if free VRAM drops below this GiB threshold")
    ap.add_argument("--km-iters", type=int, default=14)
    ap.add_argument("--refine-passes", type=int, default=8)
    ap.add_argument("--encode-passes", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    if 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    lock_dir = os.path.join(args.ckpt_dir, "locks")
    os.makedirs(lock_dir, exist_ok=True)

    data_start, all_tensors = parse_gguf_tensors(args.src_gguf)
    if args.middle_deltanet_gate_up:
        all_names = {t["name"] for t in all_tensors}
        mid_dn = {
            int(n.split(".")[1])
            for n in all_names
            if n.startswith("blk.") and ".ssm_" in n and 4 <= int(n.split(".")[1]) <= 35
        }
        targets = [
            t
            for t in all_tensors
            if len(t["dims"]) == 3
            and t["name"].startswith("blk.")
            and int(t["name"].split(".")[1]) in mid_dn
            and (t["name"].endswith(".ffn_gate_exps.weight") or t["name"].endswith(".ffn_up_exps.weight"))
        ]
    else:
        targets = [t for t in all_tensors if args.tensor_filter in t["name"] and len(t["dims"]) == 3]
    print(
        f"[{args.worker_tag}] Started: M={args.M} targets={len(targets)} GPU={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    done_cnt = 0
    for t in targets:
        if ckpt_complete(args.ckpt_dir, t, args.M):
            done_cnt += 1
            continue
        lock_path = os.path.join(lock_dir, safe_name(t["name"]) + ".lock")
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{args.worker_tag}:{os.getpid()}\n".encode())
            os.close(fd)
        except FileExistsError:
            continue
        try:
            if not ckpt_complete(args.ckpt_dir, t, args.M):
                quantize_one_tensor(
                    args.src_gguf,
                    data_start,
                    t,
                    args.M,
                    args.ckpt_dir,
                    args.worker_tag,
                    device,
                    args.min_free_gib,
                    args.km_iters,
                    args.refine_passes,
                    args.encode_passes,
                )
            done_cnt += 1
        finally:
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass

    print(f"[{args.worker_tag}] FINISHED queue! (seen/done={done_cnt}/{len(targets)})", flush=True)


if __name__ == "__main__":
    main()
