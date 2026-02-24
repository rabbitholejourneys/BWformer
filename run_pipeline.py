from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import laspy

import os
import sys
import glob
import numpy as np
from collections import defaultdict
import cv2
import json
#import open3d as o3d
from pathlib import Path
import laspy
#from sklearn.linear_model import RANSACRegressor
#from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader
from datasets.outdoor_buildings import OutdoorBuildingDataset
from datasets.test_outdoor_buildings import testOutdoorBuildingDataset
from datasets.data_utils import collate_fn, get_pixel_features
from models.resnet import ResNetBackbone
from models.corner_models import HeatCorner
from models.corner_models_3d import HeatCorner3d
from models.edge_models import HeatEdge
from models.corner_to_edge import get_infer_edge_pairs

import skimage
import torch
import torch.nn as nn
import shutil
import tempfile
from pathlib import Path
import argparse
import scipy.ndimage.filters as filters


def save_wireframe(vertices, edges, wireframe_file):
    with open(wireframe_file, 'w') as f:
        for vertex in vertices:
            line = ' '.join(map(str, vertex))
            f.write('v ' + line + '\n')
        for edge in edges:
            edge = ' '.join(map(str, edge + 1))
            f.write('l ' + edge + '\n')



def calculate_distance(point1, point2):

    return np.linalg.norm(point1 - point2)

def process_each_corner_sample(data, max_corner_num):
    output = data['output']

    preds = output.detach().cpu().numpy()
    NEIGHBOUR_SIZE = 5
    
    LOCAL_MAX_THRESH = 0.01
    data_max = filters.maximum_filter(preds, NEIGHBOUR_SIZE)
    maxima = (preds == data_max)
    data_min = filters.minimum_filter(preds, NEIGHBOUR_SIZE)
    diff = ((data_max - data_min) > 0)
    maxima[diff == 0] = 0
    local_maximas = np.where((maxima > 0) & (preds > LOCAL_MAX_THRESH))
    pred_corners = np.stack(local_maximas, axis=-1)[:, [1, 0]]  
    if pred_corners.shape[0] > max_corner_num:
        indices = np.random.choice(pred_corners.shape[0], max_corner_num, replace=False)
        pred_corners = pred_corners[indices]
    if pred_corners.shape[0] < max_corner_num:
        num_padding = max_corner_num - pred_corners.shape[0]
    
        additional_corners = np.ones((num_padding, 2), dtype=pred_corners.dtype) * 255
      
        pred_corners = np.vstack((pred_corners, additional_corners))

    pred_corners = np.concatenate([pred_corners,pred_corners], axis=0)
    ind = np.lexsort(pred_corners.T)  
    pred_corners = pred_corners[ind]   
    return pred_corners

def prepare_corner_data(c_outputs, max_corner_num):
    bs = c_outputs.shape[0]
    all_results = list()

    for b_i in range(bs):
        output = c_outputs[b_i]
        results = process_each_corner_sample({'output': output}, max_corner_num)
        all_results.append(results)

    return torch.tensor(all_results).to(c_outputs.device)

def get_results(image, backbone, corner_model, corner_model3d, edge_model,  pixels, pixel_features,
                args, infer_times, corner_thresh=0.5, image_size=256):
    image_feats, feat_mask, all_image_feats = backbone(image)
    pixel_features = pixel_features.unsqueeze(0).repeat(image.shape[0], 1, 1, 1)
    preds_s1 = corner_model(image_feats, feat_mask, pixel_features, pixels, all_image_feats)
    c_outputs = preds_s1
    maxnum = 150
    
    corners2d = prepare_corner_data(c_outputs,maxnum)

    corner_logits, corner_coord = corner_model3d(corners2d, image_feats, feat_mask, all_image_feats)

    c_outputs = corner_logits.sigmoid()
    
    corner_coord = corner_coord*255
    corner_coord = torch.clip(corner_coord, 0, 255) 
    c_outputs_np = c_outputs[0].detach().cpu().numpy()
    c_coord_np = corner_coord[0].detach().cpu().numpy()
    
    pos_indices = np.where(c_outputs_np >= corner_thresh)
    coor_indices = np.array(pos_indices[0])
    pred_corners = c_coord_np[coor_indices,:]
   
    pred_confs = np.array(c_outputs_np[pos_indices])

    sorted_indices = np.argsort(-pred_confs)  

    pred_corners_sorted = pred_corners[sorted_indices]
    pred_confs_sorted = pred_confs[sorted_indices]
    newpred_corners = []
    newpred_conf = []
    for i in range(pred_confs_sorted.shape[0]):
        addyn = True
        for j in range(len(newpred_corners)):
            if calculate_distance(newpred_corners[j], pred_corners_sorted[i])<5:
                addyn = False
                continue
        if addyn:
            newpred_corners.append(pred_corners_sorted[i])
            newpred_conf.append(pred_confs_sorted[i])
    pred_confs = np.array(newpred_conf)
    pred_corners = np.array(newpred_corners)
    
    pred_corners, pred_confs, edge_coords, edge_mask, edge_ids = get_infer_edge_pairs(pred_corners, pred_confs)
    corner_nums = torch.tensor([len(pred_corners)]).to(image.device)
    max_candidates = torch.stack([corner_nums.max() * args.corner_to_edge_multiplier] * len(corner_nums), dim=0)

    all_pos_ids = set()
    all_edge_confs = dict()

    for tt in range(infer_times):
        if tt == 0:
            gt_values = torch.zeros_like(edge_mask).long()
            gt_values[:, :] = 2

        s1_logits, s2_logits_hb, s2_logits_rel, selected_ids, s2_mask, s2_gt_values = edge_model(image_feats, feat_mask,
                                                                                                 pixel_features,
                                                                                                 edge_coords, edge_mask,
                                                                                                 gt_values, corner_nums,
                                                                                                 max_candidates,
                                                                                                 True)
        
        num_total = s1_logits.shape[2]
        num_selected = selected_ids.shape[1]
        num_filtered = num_total - num_selected

        s1_preds = s1_logits.squeeze().softmax(0)
        s2_preds_rel = s2_logits_rel.squeeze().softmax(0)
        s2_preds_hb = s2_logits_hb.squeeze().softmax(0)
        s1_preds_np = s1_preds[1, :].detach().cpu().numpy()
        s2_preds_rel_np = s2_preds_rel[1, :].detach().cpu().numpy()
        s2_preds_hb_np = s2_preds_hb[1, :].detach().cpu().numpy()

        selected_ids = selected_ids.squeeze().detach().cpu().numpy()
        if tt != infer_times - 1:
            s2_preds_np = s2_preds_hb_np

            pos_edge_ids = np.where(s2_preds_np >= 0.9)
            neg_edge_ids = np.where(s2_preds_np <= 0.01)
            for pos_id in pos_edge_ids[0]:
                actual_id = selected_ids[pos_id]
                if gt_values[0, actual_id] != 2:
                    continue
                all_pos_ids.add(actual_id)
                all_edge_confs[actual_id] = s2_preds_np[pos_id]
                gt_values[0, actual_id] = 1
            for neg_id in neg_edge_ids[0]:
                actual_id = selected_ids[neg_id]
                if gt_values[0, actual_id] != 2:
                    continue
                gt_values[0, actual_id] = 0
            num_to_pred = (gt_values == 2).sum()
            if num_to_pred <= num_filtered:
                break
        else:
            s2_preds_np = s2_preds_hb_np

            pos_edge_ids = np.where(s2_preds_np >= 0.5)
            for pos_id in pos_edge_ids[0]:
                actual_id = selected_ids[pos_id]
                if s2_mask[0][pos_id] is True or gt_values[0, actual_id] != 2:
                    continue
                all_pos_ids.add(actual_id)
                all_edge_confs[actual_id] = s2_preds_np[pos_id]

    
    pos_edge_ids = list(all_pos_ids)
    edge_confs = [all_edge_confs[idx] for idx in pos_edge_ids]
    pos_edges = edge_ids[pos_edge_ids].cpu().numpy()
    edge_confs = np.array(edge_confs)

    if image_size != 256:
        pred_corners = pred_corners / (image_size / 256)

    return pred_corners, pred_confs, pos_edges, edge_confs, c_outputs_np


def postprocess_preds(corners, confs, edges):
    corner_degrees = dict()
    for edge_i, edge_pair in enumerate(edges):
        corner_degrees[edge_pair[0]] = corner_degrees.setdefault(edge_pair[0], 0) + 1
        corner_degrees[edge_pair[1]] = corner_degrees.setdefault(edge_pair[1], 0) + 1
    good_ids = [i for i in range(len(corners)) if i in corner_degrees]
    if len(good_ids) == len(corners):
        return corners, confs, edges
    else:
        good_corners = corners[good_ids]
        good_confs = confs[good_ids]
        id_mapping = {value: idx for idx, value in enumerate(good_ids)}
        new_edges = list()
        for edge_pair in edges:
            new_pair = (id_mapping[edge_pair[0]], id_mapping[edge_pair[1]])
            new_edges.append(new_pair)
        new_edges = np.array(new_edges)
        return good_corners, good_confs, new_edges

def run_bwformer_single(
    *,
    las_path: str | os.PathLike,
    ckpt_path: str | os.PathLike,
    output_obj_path: str | os.PathLike,
    image_size: int = 256,
    infer_times: int = 3,
    device: str = "cuda",
) -> str:
    """
    End-to-end single-sample BWFormer inference.

    Pipeline:
      1) Read LAS/LAZ
      2) Create normalized XYZ + projected image in temporary folder
      3) Run model inference
      4) Write OBJ wireframe to output_obj_path

    Returns
    -------
    Path to written OBJ file.
    """
    las_path = Path(las_path)
    output_obj_path = Path(output_obj_path)
    output_obj_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="bwformer_single_") as tmp_root:
        tmp_root = Path(tmp_root)

        # Step 1–2: prepare projection + xyz
        prep = prepare_single_las_for_bwformer(
            las_path=las_path,
            out_root=tmp_root,
        )

        name = prep["name"]
        xyz_path = Path(prep["xyz_path"])
        proj_dir = Path(prep["proj_dir"])

        # Assumes proj_img(...) wrote <name>.jpg into proj_dir
        img_path = proj_dir / f"{name}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"Projected image not found: {img_path}")

        # Step 3: inference (writes into tmp results dir)
        tmp_result_dir = tmp_root / "results"
        tmp_result_dir.mkdir(parents=True, exist_ok=True)

        obj_tmp_path = infer_single_sample(
            ckpt_path=ckpt_path,
            image_size=image_size,
            infer_times=infer_times,
            sample_name=name,
            img_path=img_path,
            xyz_path=xyz_path,
            result_dir=tmp_result_dir,
            device=device,
        )

        # Step 4: move final OBJ to requested location
        shutil.move(obj_tmp_path, output_obj_path)

    return str(output_obj_path)



def infer_single_sample(
    *,
    ckpt_path: str | os.PathLike,
    image_size: int,
    infer_times: int,
    sample_name: str,
    img_path: str | os.PathLike,
    xyz_path: str | os.PathLike,
    result_dir: str | os.PathLike,
    device: str = "cuda",
) -> str:
    """
    Run BWFormer inference for a single prepared sample.

    Assumptions:
      - `img_path` points to the projected image used by the dataset / model (whatever your pipeline produces).
      - `xyz_path` points to a text file with Nx3 points (the same normalization as used for projection).
      - `get_pixel_features`, `get_results`, `postprocess_preds`, `save_wireframe`,
        `ResNetBackbone`, `HeatCorner`, `HeatCorner3d`, `HeatEdge` exist in scope.

    Returns
    -------
    Path to the written OBJ file.
    """
    ckpt_path = Path(ckpt_path)
    img_path = Path(img_path)
    xyz_path = Path(xyz_path)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = ckpt["args"]
    print(f"Load from ckpts of epoch {ckpt.get('epoch', 'unknown')}")
    print(f"Loaded saved model from {ckpt_path}")

    backbone = ResNetBackbone()
    strides = backbone.strides
    num_channels = backbone.num_channels

    backbone = nn.DataParallel(backbone).to(device).eval()

    corner_model = HeatCorner(
        input_dim=128,
        hidden_dim=256,
        num_feature_levels=4,
        backbone_strides=strides,
        backbone_num_channels=num_channels,
    )
    corner_model = nn.DataParallel(corner_model).to(device).eval()

    corner_model3d = HeatCorner3d(
        input_dim=128,
        hidden_dim=256,
        num_feature_levels=4,
        backbone_strides=strides,
        backbone_num_channels=num_channels,
    )
    corner_model3d = nn.DataParallel(corner_model3d).to(device).eval()

    edge_model = HeatEdge(
        input_dim=128,
        hidden_dim=256,
        num_feature_levels=4,
        backbone_strides=strides,
        backbone_num_channels=num_channels,
    )
    edge_model = nn.DataParallel(edge_model).to(device).eval()

    backbone.load_state_dict(ckpt["backbone"])
    corner_model.load_state_dict(ckpt["corner_model"])
    corner_model3d.load_state_dict(ckpt["corner_model3d"])
    edge_model.load_state_dict(ckpt["edge_model"])

    pixels, pixel_features = get_pixel_features(image_size=image_size)

    # Load inputs
    point_cloud = np.loadtxt(xyz_path, dtype=np.float64)[:, 0:3]
    image = load_image_for_model(img_path).to(device)  

    print(f"Finish inference for sample {sample_name}")

    with torch.no_grad():
        pred_corners, pred_confs, pos_edges, edge_confs, c_outputs_np = get_results(
            image,
            backbone,
            corner_model,
            corner_model3d,
            edge_model,
            pixels,
            pixel_features,
            ckpt_args,
            infer_times,
            corner_thresh=0.01,
            image_size=image_size,
        )

    centroid = np.mean(point_cloud[:, 0:3], axis=0)
    point_cloud[:, 0:3] -= centroid
    max_distance = np.max(np.linalg.norm(point_cloud[:, 0:3], axis=1))
    if max_distance > 0:
        point_cloud[:, 0:3] /= max_distance
    point_cloud[:, 0:3] = (point_cloud[:, 0:3] + np.ones_like(point_cloud[:, 0:3])) * 127.5

    pred_corners = ((pred_corners - 127.5 * np.ones_like(pred_corners)) / 127.5) * max_distance + centroid
    pred_corners, pred_confs, pos_edges = postprocess_preds(pred_corners, pred_confs, pos_edges)

    objpath = result_dir / f"{sample_name}.obj"
    save_wireframe(pred_corners, pos_edges, str(objpath))
    return str(objpath)



def load_image_for_model(
    img_path: str | os.PathLike,
    *,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Replicates the dataset __getitem__ image preprocessing for single-sample inference.

    Returns a tensor shaped (1, 3, H, W) with ImageNet mean/std normalization.
    """
    img_path = Path(img_path)
    rgb = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(f"cv2.imread failed for: {img_path}")

    image = skimage.img_as_float(rgb)
    img = image.transpose((2, 0, 1)).astype(np.float32)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    img = (img - mean) / std

    t = torch.from_numpy(img).unsqueeze(0)  # (1, 3, H, W)
    return t.to(device, non_blocking=True)


def proj_img(pc, index, output_dir):

    x_pixels = np.floor(pc[:, 0]).astype(int)
    y_pixels = np.floor(pc[:, 1]).astype(int)


    image = np.zeros((256, 256, 3), dtype=np.uint8)


    for i in range(len(pc)):
        if image[y_pixels[i], x_pixels[i]][0] == 0:
            image[y_pixels[i], x_pixels[i]] = [pc[i, 2], pc[i, 2], pc[i, 2]]
        else:
            if pc[i, 2] < image[y_pixels[i], x_pixels[i]][0]:
                image[y_pixels[i], x_pixels[i]] = [pc[i, 2], pc[i, 2], pc[i, 2]]


    cv2.imwrite(os.path.join(output_dir, f"{index}.jpg"), image)
    p = os.path.join(output_dir, f"{index}.jpg")
    print(f"wrote {p}")
    return image

def prepare_single_las_for_bwformer(
    las_path: str | os.PathLike,
    *,
    out_root: str | os.PathLike | None = None,
    stem: str | None = None,
) -> dict:
    """
    Prepare BWFormer-style single-sample inputs from one LAS/LAZ file.

    Creates:
      - <out>/xyz/<name>.xyz  (normalized + scaled to [0, 255]-like range as in the original snippet)
      - projected image(s) via proj_img(point_cloud, name, proj_dir)

    Parameters
    ----------
    las_path:
        Path to .las or .laz file.
    out_root:
        If provided, use this directory. Otherwise create a TemporaryDirectory.
    stem:
        Optional override for the sample name; defaults to file stem.

    Returns
    -------
    dict with keys:
        name, las_path, out_dir, xyz_path, proj_dir, proj_result
    """
    las_path = Path(las_path)
    if not las_path.exists():
        raise FileNotFoundError(str(las_path))
    if las_path.suffix.lower() not in {".las", ".laz"}:
        raise ValueError(f"Expected .las or .laz, got: {las_path.suffix}")

    name = stem or las_path.stem

    tmp_ctx = None
    if out_root is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="bwformer_single_")
        out_dir = Path(tmp_ctx.name)
    else:
        out_dir = Path(out_root)
        out_dir.mkdir(parents=True, exist_ok=True)

    xyz_dir = out_dir / "xyz"
    proj_dir = out_dir / "proj"
    xyz_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    las = laspy.read(las_path)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    pts = np.stack([x, y, z], axis=1)

    # Save raw XYZ (optional; comment out if you want only normalized)
    # np.savetxt(xyz_dir / f"{name}__raw.xyz", pts, fmt="%.6f")

    # Match the normalization pipeline from your snippet
    pts = pts.copy()
    pts[:, 0:3] -= pts[:, 0:3].min(axis=0)
    centroid = np.mean(pts[:, 0:3], axis=0)
    pts[:, 0:3] -= centroid
    max_distance = np.max(np.linalg.norm(pts[:, 0:3], axis=1))
    if max_distance > 0:
        pts[:, 0:3] /= max_distance
    pts[:, 0:3] = (pts[:, 0:3] + np.ones_like(pts[:, 0:3])) * 127.5

    xyz_path = xyz_dir / f"{name}.xyz"
    np.savetxt(xyz_path, pts[:, :3], fmt="%.6f")

    # Project to image(s); proj_img is assumed to exist in your codebase.
    # It should write into proj_dir and may return a path / array / dict.
    proj_result = proj_img(pts, name, str(proj_dir))

    return {
        "name": name,
        "las_path": str(las_path),
        "out_dir": str(out_dir),
        "xyz_path": str(xyz_path),
        "proj_dir": str(proj_dir),
        "proj_result": proj_result,
        "tmp_ctx": tmp_ctx,  # keep this object alive to keep temp dir; call tmp_ctx.cleanup() when done
    }


def get_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BWFormer single-sample inference from LAS/LAZ."
    )
    parser.add_argument(
        "--input_las",
        required=True,
        help="Path to input LAS/LAZ file.",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help="Path to trained BWFormer checkpoint (.pth).",
    )
    parser.add_argument(
        "--output_obj",
        required=True,
        help="Path to output OBJ wireframe.",
    )
    parser.add_argument(
        "--image_size",
        default=256,
        type=int,
        help="Input image size used during training.",
    )
    parser.add_argument(
        "--infer_times",
        default=3,
        type=int,
        help="Number of inference refinement iterations.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Computation device.",
    )
    return parser

def main():
    parser = get_cli_parser()
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print("Running BWFormer single-sample inference")
    print(f"Input LAS: {args.input_las}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Output OBJ: {args.output_obj}")
    print(f"Image size: {args.image_size}")
    print(f"Infer times: {args.infer_times}")
    print(f"Device: {args.device}")

    obj_path = run_bwformer_single(
        las_path=args.input_las,
        ckpt_path=args.checkpoint_path,
        output_obj_path=args.output_obj,
        image_size=args.image_size,
        infer_times=args.infer_times,
        device=args.device,
    )

    print(f"Finished. Wireframe written to: {obj_path}")


if __name__ == "__main__":
    main()