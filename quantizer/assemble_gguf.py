#!/usr/bin/env python3
"""
Streaming GGUF assembler for WR-LUT2 / WR-LUT3 / WR-LUT3+4 / WR-LUT4 MoE models.
Supports both single-file GGUFs and multi-shard split GGUFs (*-00001-of-NNNNN.gguf).
Keeps all non-MoE tensors and untouched shards byte-for-byte identical, updating
split.tensors.count automatically when multi-shard splits are present.
"""
import argparse
import os
import re
import struct
import time

GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_WRLUT2 = 44
GGML_TYPE_WRLUT3 = 45
GGML_TYPE_WRLUT4 = 46

GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
WRLUT_TYPES = {2: GGML_TYPE_WRLUT2, 3: GGML_TYPE_WRLUT3, 4: GGML_TYPE_WRLUT4}


def safe_name(tname: str) -> str:
    return tname.replace("/", "_").replace(".", "_")


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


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


def discover_shards(src_gguf: str):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", src_gguf)
    if not m:
        return [src_gguf]
    stem, _, total_s = m.groups()
    total = int(total_s)
    shards = [f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    for p in shards:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected split shard not found: {p}")
    return shards


def parse_shard_for_rewrite(path: str) -> dict:
    with open(path, "rb") as f:
        assert f.read(4) == GGUF_MAGIC, f"Not a GGUF file: {path}"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == 3, f"Unsupported GGUF version {version}"
        kv_start = f.tell()
        alignment = 32
        split_tc_off = None
        split_tc_vtype = None
        for _ in range(n_kv):
            key = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            elif key == "split.tensors.count":
                split_tc_off = f.tell() - kv_start
                split_tc_vtype = vtype
                skip_val(f, vtype)
            else:
                skip_val(f, vtype)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = bytearray(f.read(kv_end - kv_start))

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})

        data_start = align_up(f.tell(), alignment)
        file_size = os.path.getsize(path)

    idx = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for p, i in enumerate(idx):
        cur = tensors[i]["offset"]
        nxt = tensors[idx[p + 1]]["offset"] if p + 1 < len(idx) else (file_size - data_start)
        tensors[i]["nbytes_span"] = nxt - cur
    return {
        "version": version,
        "n_kv": n_kv,
        "alignment": alignment,
        "kv_raw": kv_raw,
        "split_tc_off": split_tc_off,
        "split_tc_vtype": split_tc_vtype,
        "tensors": tensors,
        "data_start": data_start,
        "file_size": file_size,
    }


def patch_split_tensor_count(kv_raw: bytearray, off, vtype, new_total: int) -> None:
    if off is None:
        return
    fmt = {5: "<i", 4: "<I", 10: "<Q", 11: "<q"}[vtype]
    packed = struct.pack(fmt, new_total)
    kv_raw[off : off + len(packed)] = packed


def copy_range(src_f, dst_f, src_offset: int, nbytes: int, buf_size: int = 64 * 1024 * 1024) -> None:
    src_f.seek(src_offset)
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(rem, buf_size))
        if not chunk:
            raise EOFError("Unexpected EOF while copying tensor data")
        dst_f.write(chunk)
        rem -= len(chunk)


def copy_file_exact(src_path: str, dst_f, expected_bytes: int, buf_size: int = 64 * 1024 * 1024) -> None:
    sz = os.path.getsize(src_path)
    assert sz == expected_bytes, f"{src_path}: size {sz} != expected {expected_bytes}"
    with open(src_path, "rb") as sf:
        rem = sz
        while rem > 0:
            chunk = sf.read(min(rem, buf_size))
            dst_f.write(chunk)
            rem -= len(chunk)


def main():
    ap = argparse.ArgumentParser(description="Assemble WR-LUT2/3/3+4/4 GGUF from quantized checkpoints.")
    ap.add_argument("--src-gguf", required=True, help="Source GGUF file (or shard 1 of split GGUF)")
    ap.add_argument("--mode", required=True, choices=["wrlut2", "wrlut25", "wrlut3", "wrlut34", "wrlut4"])
    ap.add_argument("--ckpt-m2", default="", help="Checkpoint dir for M=2 (required for wrlut2/wrlut25)")
    ap.add_argument("--ckpt-m3", default="", help="Checkpoint dir for M=3 (required for wrlut25/wrlut3/wrlut34)")
    ap.add_argument("--ckpt-m4", default="", help="Checkpoint dir for M=4 (required for wrlut4/wrlut34)")
    ap.add_argument("--tensor-filter", default="exps.weight", help="Substring filter for quantized MoE tensors")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--prefix", required=True, help="Output GGUF filename prefix")
    args = ap.parse_args()

    src_shards = discover_shards(args.src_gguf)
    os.makedirs(args.out_dir, exist_ok=True)
    shards_meta = [parse_shard_for_rewrite(p) for p in src_shards]
    n_shards = len(src_shards)

    def choose_ckpt(tname: str, ndims: int):
        if args.tensor_filter not in tname or ndims != 3:
            return None, None
        if args.mode == "wrlut2":
            assert args.ckpt_m2, "--ckpt-m2 is required for wrlut2"
            return 2, args.ckpt_m2
        if args.mode == "wrlut25":
            assert args.ckpt_m2 and args.ckpt_m3, "--ckpt-m2 and --ckpt-m3 are required for wrlut25"
            base2 = os.path.join(args.ckpt_m2, safe_name(tname))
            if os.path.exists(base2 + ".done.json"):
                return 2, args.ckpt_m2
            return 3, args.ckpt_m3
        if args.mode == "wrlut3":
            assert args.ckpt_m3, "--ckpt-m3 is required for wrlut3"
            return 3, args.ckpt_m3
        if args.mode == "wrlut4":
            assert args.ckpt_m4, "--ckpt-m4 is required for wrlut4"
            return 4, args.ckpt_m4
        # wrlut34: gate/up in M=3, down in M=4
        assert args.ckpt_m3 and args.ckpt_m4, "--ckpt-m3 and --ckpt-m4 are required for wrlut34"
        if "ffn_down_exps" in tname:
            return 4, args.ckpt_m4
        return 3, args.ckpt_m3

    shard_plans = []
    total_out_tensors = 0
    for si, sm in enumerate(shards_meta):
        align = sm["alignment"]
        entries = []
        cur_off = 0
        counts = {2: 0, 3: 0, 4: 0}
        for t in sm["tensors"]:
            name = t["name"]
            M, ckpt_dir = choose_ckpt(name, len(t["dims"]))
            if M is not None:
                counts[M] += 1
                n_in, m_out, E = t["dims"]
                P = (n_in // 4) * M
                base = os.path.join(ckpt_dir, safe_name(name))
                prefix = name[: -len(".weight")] if name.endswith(".weight") else name

                nb_codes = E * (P // 8) * m_out * 4
                cur_off = align_up(cur_off, align)
                entries.append(
                    {
                        "name": name,
                        "dims": [n_in, m_out, E],
                        "type": WRLUT_TYPES[M],
                        "offset": cur_off,
                        "nbytes": nb_codes,
                        "src": ("file", base + ".codes"),
                    }
                )
                cur_off += nb_codes

                nb_cb = P * 16 * 4 * 2
                cur_off = align_up(cur_off, align)
                entries.append(
                    {
                        "name": prefix + ".wrlut_cb",
                        "dims": [4, 16, P],
                        "type": GGML_TYPE_F16,
                        "offset": cur_off,
                        "nbytes": nb_cb,
                        "src": ("file", base + ".cb"),
                    }
                )
                cur_off += nb_cb

                nb_al = E * m_out * 4
                cur_off = align_up(cur_off, align)
                entries.append(
                    {
                        "name": prefix + ".wrlut_alpha",
                        "dims": [m_out, E],
                        "type": GGML_TYPE_F32,
                        "offset": cur_off,
                        "nbytes": nb_al,
                        "src": ("file", base + ".alpha"),
                    }
                )
                cur_off += nb_al
            else:
                nb = t["nbytes_span"]
                cur_off = align_up(cur_off, align)
                entries.append(
                    {
                        "name": name,
                        "dims": t["dims"],
                        "type": t["type"],
                        "offset": cur_off,
                        "nbytes": nb,
                        "src": ("orig", sm["data_start"] + t["offset"]),
                    }
                )
                cur_off += nb

        shard_plans.append(entries)
        total_out_tensors += len(entries)
        print(
            f"  Shard {si + 1}/{n_shards}: {len(sm['tensors'])} -> {len(entries)} tensors "
            f"(M2={counts[2]}, M3={counts[3]}, M4={counts[4]})",
            flush=True,
        )

    if n_shards == 1:
        out_paths = [os.path.join(args.out_dir, f"{args.prefix}.gguf")]
    else:
        out_paths = [
            os.path.join(args.out_dir, f"{args.prefix}-{i:05d}-of-{n_shards:05d}.gguf")
            for i in range(1, n_shards + 1)
        ]

    t_start = time.time()
    for si in range(n_shards):
        sm = shards_meta[si]
        entries = shard_plans[si]
        align = sm["alignment"]
        patch_split_tensor_count(sm["kv_raw"], sm["split_tc_off"], sm["split_tc_vtype"], total_out_tensors)

        for e in entries:
            if e["src"][0] == "file":
                p = e["src"][1]
                assert os.path.exists(p), f"Missing checkpoint file: {p}"
                assert os.path.getsize(p) == e["nbytes"], f"Size mismatch {p}: {os.path.getsize(p)} != {e['nbytes']}"

        tmp_out = out_paths[si] + ".tmp"
        t_s = time.time()
        with open(src_shards[si], "rb") as src_f, open(tmp_out, "wb") as dst_f:
            dst_f.write(GGUF_MAGIC)
            dst_f.write(struct.pack("<IQQ", sm["version"], len(entries), sm["n_kv"]))
            dst_f.write(sm["kv_raw"])
            for e in entries:
                dst_f.write(pack_str(e["name"]))
                dst_f.write(struct.pack("<I", len(e["dims"])))
                dst_f.write(struct.pack(f"<{len(e['dims'])}Q", *e["dims"]))
                dst_f.write(struct.pack("<IQ", e["type"], e["offset"]))
            pos = dst_f.tell()
            pad = align_up(pos, align) - pos
            if pad > 0:
                dst_f.write(b"\x00" * pad)
            data_start = dst_f.tell()

            for e in entries:
                target_pos = data_start + e["offset"]
                cur_pos = dst_f.tell()
                assert target_pos >= cur_pos
                if target_pos > cur_pos:
                    dst_f.write(b"\x00" * (target_pos - cur_pos))
                if e["src"][0] == "orig":
                    copy_range(src_f, dst_f, e["src"][1], e["nbytes"])
                else:
                    copy_file_exact(e["src"][1], dst_f, e["nbytes"])

        os.replace(tmp_out, out_paths[si])
        print(
            f"Shard {si + 1}/{n_shards} COMPLETE: {out_paths[si]} "
            f"({os.path.getsize(out_paths[si]) / 1024**3:.4f} GiB in {time.time() - t_s:.1f}s)",
            flush=True,
        )

    print(f"=== ASSEMBLY COMPLETE ({args.mode}) in {time.time() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
