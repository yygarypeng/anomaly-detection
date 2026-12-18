import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CONT_FEATURES = ["PT", "Eta", "Phi", "Mass", "Charge", "D0", "DZ", "ErrorD0", "ErrorDZ"]
MET_FEATURES  = ["MET", "Phi", "Eta"]

### PID category, 0: zero padding

def map_pf_pid(pid_arr: np.ndarray) -> np.ndarray:
    cat = np.full(pid_arr.shape, 2, dtype=np.int8)      # 2: charged hadron
    cat[pid_arr == 0] = 1                               # 1: neutral hadron
    cat[pid_arr == 22] = 3                              # 3: photon
    cat[(pid_arr == 11) | (pid_arr == -11)] = 4         # 4: electron
    cat[(pid_arr == 13) | (pid_arr == -13)] = 5         # 5: muon
    return cat


### Extract particle features

def _extract_view_from_batch(rb, prefix: str, top_k: int, has_puppiw: bool):
    pt_col = rb.column(f"{prefix}_PT")
    pid_col = rb.column(f"{prefix}_PID")
    w_col = rb.column(f"{prefix}_PuppiW") if has_puppiw else None
    feat_cols = {f: rb.column(f"{prefix}_{f}") for f in CONT_FEATURES}

    n_events = rb.num_rows
    out_feats = {f"{prefix}_{f}": np.zeros((n_events, top_k), dtype=np.float32) for f in CONT_FEATURES}
    out_pid = np.zeros((n_events, top_k), dtype=np.int8)
    out_mask = np.zeros((n_events, top_k), dtype=bool)

    offsets = pt_col.offsets.to_numpy(zero_copy_only=False)
    pt_vals = pt_col.values.to_numpy(zero_copy_only=False)
    pid_vals = pid_col.values.to_numpy(zero_copy_only=False)
    w_pos = (w_col.values.to_numpy(zero_copy_only=False) > 0.0) if has_puppiw else None
    feat_vals = {f: c.values.to_numpy(zero_copy_only=False) for f, c in feat_cols.items()}

    for i in range(n_events):
        s, e = offsets[i], offsets[i + 1]
        if s == e:
            continue

        if has_puppiw:
            rel_idx = np.flatnonzero(w_pos[s:e])
            if rel_idx.size == 0:
                continue
            abs_idx = s + rel_idx
            pt_valid = pt_vals[abs_idx]
        else:
            abs_idx = np.arange(s, e)
            pt_valid = pt_vals[s:e]

        n_valid = pt_valid.size
        if n_valid <= top_k:
            order = np.argsort(pt_valid)[::-1]
            sel = abs_idx[order]
            k = n_valid
        else:
            part = np.argpartition(pt_valid, -top_k)[-top_k:]
            order = part[np.argsort(pt_valid[part])[::-1]]
            sel = abs_idx[order]
            k = top_k

        for f in CONT_FEATURES:
            out_feats[f"{prefix}_{f}"][i, :k] = feat_vals[f][sel]

        out_pid[i, :k] = map_pf_pid(pid_vals[sel])
        out_mask[i, :k] = True

    for arr in out_feats.values():
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    out_feats[f"{prefix}_PID"] = out_pid
    out_feats[f"{prefix}_Mask"] = out_mask
    return out_feats


### Extract MET features

def _extract_met_from_batch(rb, prefix: str):
    n_events = rb.num_rows
    out_met = {}
    for f in MET_FEATURES:
        key = f"{prefix}_{f}"
        col = rb.column(key)
        if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            offsets = col.offsets.to_numpy(zero_copy_only=False)
            vals = col.values.to_numpy(zero_copy_only=False)
            arr = np.zeros(n_events, dtype=np.float32)
            non_empty = (offsets[1:] - offsets[:-1]) > 0
            arr[non_empty] = vals[offsets[:-1][non_empty]]
        else:
            arr = col.to_numpy(zero_copy_only=False).astype(np.float32, copy=True)

        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out_met[key] = arr
    return out_met


def process_single_file(task):
    """單一子程序任務：讀取並轉換一個 parquet 檔"""
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    cat_name, proc_name, fpath, fullreco_k, l1t_k, met_obj = task
    schema_cols = set(pq.read_schema(fpath).names)
    has_fr_w = "FullReco_PUPPIPart_PuppiW" in schema_cols
    has_l1_w = "L1T_PUPPIPart_PuppiW" in schema_cols

    fr_met_prefix = f"FullReco_{met_obj}"
    l1_met_prefix = f"L1T_{met_obj}"

    cols_to_read = (
        [f"FullReco_PUPPIPart_{c}" for c in CONT_FEATURES + ["PID"]]
        + (["FullReco_PUPPIPart_PuppiW"] if has_fr_w else [])
        + [f"L1T_PUPPIPart_{c}" for c in CONT_FEATURES + ["PID"]]
        + (["L1T_PUPPIPart_PuppiW"] if has_l1_w else [])
        + [f"{fr_met_prefix}_{c}" for c in MET_FEATURES]
        + [f"{l1_met_prefix}_{c}" for c in MET_FEATURES]
    )

    table = pq.read_table(fpath, columns=cols_to_read, use_threads=False)

    batch_outputs = []
    for rb in table.to_batches():
        d = {}
        d.update(_extract_view_from_batch(rb, "FullReco_PUPPIPart", fullreco_k, has_fr_w))
        d.update(_extract_view_from_batch(rb, "L1T_PUPPIPart", l1t_k, has_l1_w))
        d.update(_extract_met_from_batch(rb, fr_met_prefix))
        d.update(_extract_met_from_batch(rb, l1_met_prefix))
        batch_outputs.append(d)

    # 將該檔案內所有 RecordBatch 合併成完整的陣列字典
    keys = batch_outputs[0].keys()
    merged = {k: np.concatenate([b[k] for b in batch_outputs], axis=0) for k in keys}
    return (cat_name, proc_name, os.path.basename(fpath), merged)
