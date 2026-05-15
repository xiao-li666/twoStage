#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train Stage2 Classifier: 熵特征 + SRM 特征 (PCA降维) -> RF/EC
使用向量化 np.bincount + joblib 并行提取 SRM 特征
"""

import os, cv2, argparse, joblib
import numpy as np
from glob import glob
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from numpy.lib.stride_tricks import sliding_window_view

# ==================== 工具函数 ====================

def bit_reduce(img, b):
    if b >= 8:
        return img.copy()
    shift = 8 - b
    reduced = np.right_shift(img, shift)
    expanded = (reduced.astype(np.uint8) * (255 // ((1 << b) - 1))).astype(np.uint8)
    return expanded

def shannon_entropy(img):
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def block_entropies(img, block_size=128):
    h, w = img.shape
    nh, nw = h // block_size, w // block_size
    ents = []
    for i in range(nh):
        for j in range(nw):
            patch = img[i*block_size:(i+1)*block_size,
                        j*block_size:(j+1)*block_size]
            ents.append(shannon_entropy(patch))
    return np.array(ents, dtype=np.float32)

def extract_entropy_features_new(img, bit_depths=[7], block_size=128):
    feats = []
    H_orig = shannon_entropy(img)
    feats.append(H_orig)

    block_ent_orig = block_entropies(img, block_size=block_size)
    feats.extend([block_ent_orig.mean(),
                  block_ent_orig.max(),
                  block_ent_orig.min(),
                  block_ent_orig.std()])

    for b in bit_depths:
        img_b = bit_reduce(img, b)
        H_b = shannon_entropy(img_b)
        feats.append(H_b)
        feats.append(abs(H_orig - H_b))
        block_ent_b = block_entropies(img_b, block_size=block_size)
        feats.extend([block_ent_b.mean(),
                      block_ent_b.max(),
                      block_ent_b.min(),
                      block_ent_b.std()])
        diff_blocks = np.abs(block_ent_orig - block_ent_b)
        feats.append(diff_blocks.mean())
        feats.append(diff_blocks.std())

    return np.array(feats, dtype=np.float32)

# ==================== SRM 特征 (向量化 np.bincount) ====================

def cooc_4d_bincount(arr, size):
    idx = ((arr[:,0]*size + arr[:,1])*size + arr[:,2])*size + arr[:,3]
    cnt = np.bincount(idx, minlength=size**4)
    return cnt.astype(np.int64)

def extract_srm_features(img, kernels, T=2, Q=1):
    feats = []
    img = img.astype(np.float32)
    vals = np.arange(-T, T+1)
    val2idx = {v:i for i,v in enumerate(vals)}
    size = len(vals)

    for k in kernels:
        if k.ndim == 3 and k.shape[0] == 1:
            k = k[0]
        k = k.astype(np.float32)

        res = cv2.filter2D(img, -1, k)
        res_q = np.clip(np.round(res / Q), -T, T).astype(np.int32)

        coocs = []
        h, w = res_q.shape

        # 水平
        sw = sliding_window_view(res_q, (1, 4))[:, :, 0, :]
        arr = sw.reshape(-1, 4)
        arr = np.vectorize(val2idx.get)(arr)
        coocs.append(cooc_4d_bincount(arr, size))

        # 垂直
        sw = sliding_window_view(res_q, (4, 1))[:, :, :, 0]
        arr = sw.reshape(-1, 4)
        arr = np.vectorize(val2idx.get)(arr)
        coocs.append(cooc_4d_bincount(arr, size))

        # 主对角线
        diag_arrs = []
        for offset in range(-h+4, w-3):
            diag = np.diag(res_q, k=offset)
            if len(diag) >= 4:
                sw = sliding_window_view(diag, 4)
                diag_arrs.append(sw)
        if diag_arrs:
            arr = np.concatenate(diag_arrs, axis=0)
            arr = np.vectorize(val2idx.get)(arr)
            coocs.append(cooc_4d_bincount(arr, size))

        # 副对角线
        anti_diag_arrs = []
        flipped = np.fliplr(res_q)
        for offset in range(-h+4, w-3):
            diag = np.diag(flipped, k=offset)
            if len(diag) >= 4:
                sw = sliding_window_view(diag, 4)
                anti_diag_arrs.append(sw)
        if anti_diag_arrs:
            arr = np.concatenate(anti_diag_arrs, axis=0)
            arr = np.vectorize(val2idx.get)(arr)
            coocs.append(cooc_4d_bincount(arr, size))

        feats.extend(np.concatenate(coocs))

    return np.array(feats, dtype=np.float32)

# ==================== 主训练流程 ====================

def process_file(fname, label, kernels):
    img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
    feat_entropy = extract_entropy_features_new(img, bit_depths=[7])
    feat_srm = extract_srm_features(img, kernels)
    return feat_entropy, feat_srm, label

def main(args):
    kernels = np.load(args.srm_kernels, allow_pickle=True)

    cover_files = sorted(glob(os.path.join(args.data_root, "cover", "*.pgm")))
    stego_files = sorted(glob(os.path.join(args.data_root, "stego", "*.pgm")))

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process_file)(fname, label, kernels)
        for label, files in [(0, cover_files), (1, stego_files)]
        for fname in files
    )

    X_entropy, X_srm, y = zip(*results)
    X_entropy, X_srm, y = np.array(X_entropy), np.array(X_srm), np.array(y)

    # SRM 部分: 标准化 + PCA
    scaler = StandardScaler().fit(X_srm)
    X_srm_scaled = scaler.transform(X_srm)
    pca = PCA(n_components=args.pca_dim, random_state=42).fit(X_srm_scaled)
    X_srm_reduced = pca.transform(X_srm_scaled)

    # 拼接 熵 + SRM_reduced
    X_final = np.concatenate([X_entropy, X_srm_reduced], axis=1)

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=20, min_samples_split=5,
        random_state=42, n_jobs=-1
    )
    clf.fit(X_final, y)

    joblib.dump(
        {"scaler": scaler, "pca": pca, "clf": clf, "entropy_dim": X_entropy.shape[1]},
        args.output
    )
    print(f"[Stage2] classifier trained & saved to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--srm_kernels", type=str, default="./SRM_Kernels.npy")
    parser.add_argument("--pca_dim", type=int, default=512)
    parser.add_argument("--output", type=str, default="stage2_classifier_suni04_fanzhuan.joblib")
    parser.add_argument("--n_jobs", type=int, default=8, help="并行进程数")
    args = parser.parse_args()
    main(args)
