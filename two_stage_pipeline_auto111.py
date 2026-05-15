#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two-stage pipeline:
Stage1: CNN (CovNet) -> p1
Stage2: 熵特征 + SRM(PCA降维) -> RF/EC -> p2
Decision: combine p1 & p2
"""
import os, argparse, joblib, cv2
import numpy as np
import torch
from glob import glob
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from joblib import Parallel, delayed

import Covariance_Pooling_Steganalytic_Network as cpsn

# ===== 空域熵特征 =====
def bit_reduce(img, b):
    if b >= 8: return img.copy()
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

# ===== SRM 特征提取 (与训练保持一致) =====
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view

def cooc_4d_bincount(arr, size):
    """
    arr: shape (N,4)，元素在 [0, size-1]
    size: SRM取值范围 (例如 T=2 -> size=5)
    返回: 长度 size^4 的一维计数向量
    """
    idx = ((arr[:,0]*size + arr[:,1])*size + arr[:,2])*size + arr[:,3]
    cnt = np.bincount(idx, minlength=size**4)
    return cnt.astype(np.int64)

def extract_srm_features(img, kernels, T=2, Q=1):
    """
    img: 2D numpy array (uint8)
    kernels: list/array of 2D kernels
    T: 截断阈值
    Q: 量化步长
    """
    feats = []
    img = img.astype(np.float32)
    vals = np.arange(-T, T+1)
    val2idx = {v:i for i,v in enumerate(vals)}
    size = len(vals)

    for k in kernels:
        # 确保 kernel 是 2D (比如 (1,5,5) -> (5,5))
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


# ===== Stage1 CNN =====
def load_modelA(device, state_path):
    model = cpsn.Net().to(device)
    checkpoint = torch.load(state_path, map_location=device)
    if isinstance(checkpoint, dict) and 'original_state' in checkpoint:
        model.load_state_dict(checkpoint['original_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model

def predict_modelA(model, device, folder):
    results = []
    files = sorted([os.path.basename(p) for p in glob(os.path.join(folder, '*.pgm'))])
    for fname in files:
        img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
        x = torch.from_numpy(np.expand_dims(np.expand_dims(img.astype(np.float32),0),0)).to(device)
        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy().squeeze()
        results.append((fname, float(probs[1])))
    return results

def two_stage_decision(p1, p2, T_low, T_high):
    if p1 >= T_high:
        return 1, 1.0
    elif p1 <= T_low:
        return 0, 1.0
    else:
        return (1,0.8) if p2>0.5 else (0,0.6)

# ===== Main =====
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_modelA(device, args.modelA_path)

    stage2 = joblib.load(args.stage2_path)
    scaler, pca, clf, entropy_dim = stage2["scaler"], stage2["pca"], stage2["clf"], stage2["entropy_dim"]
    kernels = np.load(args.srm_kernels, allow_pickle=True)

    test_cover_preds = predict_modelA(model, device, os.path.join(args.data_root, "test", "cover"))
    test_stego_preds = predict_modelA(model, device, os.path.join(args.data_root, "test", "stego"))

    preds, labels = [], []
    for label, results, subfolder in [(0, test_cover_preds, "cover"), (1, test_stego_preds, "stego")]:
        for fname, p1 in results:
            labels.append(label)
            if args.T_low < p1 < args.T_high:
                img = cv2.imread(os.path.join(args.data_root,"test",subfolder,fname),0)
                feat_entropy = extract_entropy_features_new(img, bit_depths=[7])
                feat_srm = extract_srm_features(img, kernels)
                feat_srm_scaled = scaler.transform([feat_srm])
                feat_srm_reduced = pca.transform(feat_srm_scaled)
                feat_all = np.concatenate([feat_entropy, feat_srm_reduced[0]])
                p2 = clf.predict_proba([feat_all])[0][1]
                pred,_ = two_stage_decision(p1,p2,args.T_low,args.T_high)
            else:
                pred,_ = two_stage_decision(p1,0.5,args.T_low,args.T_high)
            preds.append(pred)

    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    cm = confusion_matrix(labels, preds)
    print("\n=== 最终性能结果 ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}")
    print("Confusion Matrix:\n", cm)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--modelA_path", type=str, required=True)
    parser.add_argument("--stage2_path", type=str, default="/home/lizongming/lzm/Cov-Pooling-Steganalytic-Network-master/stage2_classifier_suni04_fanzhuan.joblib")
    parser.add_argument("--srm_kernels", type=str, default="/home/lizongming/lzm/Cov-Pooling-Steganalytic-Network-master/SRM_Kernels.npy")
    parser.add_argument("--T_low", type=float, default=0.20)
    parser.add_argument("--T_high", type=float, default=0.50)
    args = parser.parse_args()
    main(args)
