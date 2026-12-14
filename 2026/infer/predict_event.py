"""
학습된 STGCN 앙상블로 통제 사건 하나의 교통 변화량을 예측하고 SALT 결과와 비교한다.

입력
  --control / --baseline : 같은 route 의 통제 시나리오와 무통제 시나리오 PeriodicOutput CSV
  --links                : 통제 링크 id 목록 (공백 구분)
  --onset / --release    : 통제 개시·해제 인터벌 번호 (07:00 이 0)
  체크포인트(stgcn_gcn_s*.pt)와 정규화 통계(norm_mean.npy, norm_std.npy)는 config.OUTPUT_ROOT 에서 읽는다.

처리 순서
  1. 그래프와 학습 링크 재구성 : 학습 때와 같은 manifest 로 학습 대상 링크(keep)를 다시 만들고,
                                 그 수가 norm_mean.npy 행 수와 같은지 확인한다.
  2. 통제 조건               : 통제 링크와 개시·해제 시각으로 ctl_zone/ctl_active/ctl_phase 를 만든다.
                                 통제 링크가 keep 밖이면 모델이 통제를 볼 수 없으므로 중단한다.
  3. 정답                   : 통제 CSV 에서 무통제 CSV 를 뺀 변화량을 학습 때와 같은 윈도우로 자른다.
  4. 예측                   : 체크포인트마다 구조를 읽어 모델을 만들고(strict 로드), 예측을 평균한다.
  5. 비교                   : 영향권 안팎 변화율, 예측 인터벌별 MAE, VDS 지점별 변화를 SALT 와 비교한다.
  6. 이중차분과 오차 분해     : VDS0089 상행(처리군)과 하행(대조군)의 순효과를 SALT 와 모델로 구하고,
                                 실측 순효과(--real-did)와 비교해 오차를 셋으로 나눈다.
                                   ① 시뮬레이터 재현 오차 = SALT − 실측
                                   ② 모델 근사 오차       = 모델 − SALT
                                   ③ 전체 오차            = 모델 − 실측   (①+②=③ 을 검산한다)

출력 (--outdir, 파일명 앞에 --tag)
  _pred_rate.csv : 영향권 안팎·전체의 SALT/모델 변화율
  _pred_mae.csv  : 영향권 안 예측 인터벌별 MAE
  _pred_did.csv  : 이중차분과 오차 분해
  _pred_vds.csv  : VDS 지점별 변화 (--vds 를 줄 때)
  _pred.npz      : 예측, 정답, 무통제 값, keep, ctl_zone, 홉 거리 원배열

--manifest 는 학습 때와 같은 파일이어야 한다. 다르면 keep 이 달라져 정규화 통계 행 수 검증에서
중단된다(그것이 정상 동작이다).
"""
import argparse
import csv
import io
import os
import sys

import numpy as np
import torch
from torch_geometric.utils import to_undirected

import config
from data.graph_utils import build_adjacency, expand_by_hops, manifest_rows, subset_graph
from data.loader import control_features_from_links, csv_to_matrix, make_windows
from model.stgcn import build_stgcn

INPUT_STEPS = config.INPUT_STEPS
HORIZON_STEPS = config.HORIZON_STEPS
FEATURES = config.FEATURES


def read_matrix(path, node_ids):
    """PeriodicOutput CSV 를 학습 전처리와 같은 행렬로 읽는다. 분석 구간에 행이 없으면 중단한다."""
    matrix, _, _ = csv_to_matrix(path, node_ids)
    if matrix is None:
        raise SystemExit(f"분석 구간에 데이터 없음: {path}")
    return matrix


def training_zone(manifest_path, node_ids, edge_index, hop):
    """학습 때와 같은 방식으로 학습 대상 링크(keep)와 그 부분 그래프를 다시 만든다.

    manifest 의 통제 시나리오(is_control 1) 통제 링크를 시작점으로 hop 홉 안의 링크를 남긴다.
    """
    manifest = manifest_rows(manifest_path)
    node_index_of = {node_id: index for index, node_id in enumerate(node_ids)}
    seeds = set()
    for _, row in manifest.iterrows():
        if int(row.get("is_control", 0)) != 1:
            continue
        for link in str(row.get("loc_links", "") or "").split():
            if link in node_index_of:
                seeds.add(node_index_of[link])
    edge_index_array = edge_index.cpu().numpy()
    reached = expand_by_hops(seeds, edge_index_array, hop)
    return subset_graph(reached, edge_index_array, len(node_ids))


def control_for_links(links, node_index_of, adjacency, n_steps, onset, release):
    """통제 링크 id 로 통제 조건 배열, ctl_zone, 홉 거리를 만든다.

    그래프에 없는 링크는 알리고, 하나도 없으면 중단한다.
    """
    seeds = [node_index_of[link] for link in links if link in node_index_of]
    missing = [link for link in links if link not in node_index_of]
    if missing:
        print(f"    [!] node_ids 에 없는 통제 링크: {missing}")
    if not seeds:
        raise SystemExit("통제 링크가 하나도 node_ids 에 없습니다.")
    return control_features_from_links(seeds, adjacency, n_steps, onset, release)


def load_ensemble(checkpoint_paths, in_features, out_features, n_nodes, n_slots, device):
    """체크포인트마다 저장된 구조를 읽어 모델을 만들고 strict 로 가중치를 불러온다.

    임베딩 크기, 채널 수, 공간 계층 수, 잔차 게이트 여부는 state_dict 에서 읽으므로
    config 를 학습 때와 손으로 맞출 필요가 없다. 불러온 모델 목록을 돌려준다.
    """
    models = []
    for path in checkpoint_paths:
        if not os.path.exists(path):
            print(f"    [!] 없음: {path}")
            continue
        state_dict = torch.load(path, map_location=device)
        node_embedding_dim = 0
        if "node_emb.weight" in state_dict:
            node_embedding_dim = state_dict["node_emb.weight"].shape[1]
        slot_embedding_dim = 0
        checkpoint_slots = n_slots
        if "slot_emb.weight" in state_dict:
            slot_embedding_dim = state_dict["slot_emb.weight"].shape[1]
            checkpoint_slots = state_dict["slot_emb.weight"].shape[0]
        hidden_channels = config.HIDDEN_CHANNELS
        if "gnns.0.lin.weight" in state_dict:
            hidden_channels = state_dict["gnns.0.lin.weight"].shape[0]
        temporal_channels = config.TEMPORAL_CHANNELS
        if "tconv1.weight" in state_dict:
            temporal_channels = state_dict["tconv1.weight"].shape[0]
        layer_ids = {key.split(".")[1] for key in state_dict if key.startswith("gnns.")}
        gnn_layers = len(layer_ids) or config.GNN_LAYERS
        residual_gate = "alpha" in state_dict
        if node_embedding_dim and state_dict["node_emb.weight"].shape[0] != n_nodes:
            sys.exit(f"[중단] {path} 의 node_emb 행수 {state_dict['node_emb.weight'].shape[0]} "
                     f"!= keep {n_nodes}\n"
                     f"        manifest 가 학습 때와 다릅니다. --manifest 확인.")
        print(f"    {os.path.basename(path)} 구조: node_emb={node_embedding_dim} "
              f"slot_emb={slot_embedding_dim}({checkpoint_slots}) "
              f"hidden={hidden_channels} tch={temporal_channels} gnn={gnn_layers} "
              f"resid_gate={residual_gate}")
        model = build_stgcn(in_features, out_features, n_nodes=n_nodes, n_slots=checkpoint_slots,
                            device=device,
                            hidden_channels=hidden_channels,
                            temporal_channels=temporal_channels,
                            gnn_layers=gnn_layers,
                            node_embedding_dim=node_embedding_dim,
                            residual_gate=residual_gate,
                            slot_embedding_dim=slot_embedding_dim)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            sys.exit(f"[중단] {path} 로드 실패 (구조 불일치)\n{error}")
        model.eval()
        models.append((path, model))
    return models


def change_rate(delta, baseline, feature_index, link_mask=None):
    """변화율(%) = 변화량 합 / 무통제 값 합 x 100 과 사용한 셀 수.

    무통제 값이 RATE_MIN_BASE 미만인 셀은 뺀다. 남는 셀이 없으면 (nan, 0) 이다.
    """
    delta = delta[..., feature_index]
    baseline = baseline[..., feature_index]
    if link_mask is not None:
        delta = delta[:, link_mask]
        baseline = baseline[:, link_mask]
    usable = baseline >= config.RATE_MIN_BASE[FEATURES[feature_index]]
    if usable.sum() == 0:
        return float("nan"), 0
    return float(delta[usable].sum() / baseline[usable].sum() * 100.0), int(usable.sum())


def clock(seconds):
    """초를 HH:MM 문자열로 바꾼다."""
    return f"{seconds//3600:02d}:{seconds%3600//60:02d}"


def write_rows(output_dir, file_name, rows):
    """dict 목록을 utf-8-sig CSV 로 저장한다. 빈 목록이면 쓰지 않는다."""
    if not rows:
        return
    path = os.path.join(output_dir, file_name)
    with io.open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"    {file_name}  {len(rows)}행")


def parse_args():
    parser = argparse.ArgumentParser(description="학습된 STGCN 으로 통제 사건 하나를 예측하고 SALT 와 비교")
    parser.add_argument("--control", required=True, help="통제 시나리오 PeriodicOutput CSV")
    parser.add_argument("--baseline", required=True, help="같은 route 무통제 시나리오 PeriodicOutput CSV")
    parser.add_argument("--links", required=True, help="통제 링크 (공백 구분)")
    parser.add_argument("--onset", type=int, default=0, help="개시 인터벌")
    parser.add_argument("--release", type=int, default=-1, help="해제 인터벌, -1=종료없음")
    # 학습 때와 반드시 같은 파일이어야 한다. 다르면 keep 이 달라져 정규화 통계·체크포인트와 어긋난다.
    parser.add_argument("--manifest", default=config.MANIFEST_PATH)
    parser.add_argument("--did-treat", default="-564108423",
                        help="이중차분 처리군 엣지 (기본 VDS0089 상행)")
    parser.add_argument("--did-ctrl", default="564108423",
                        help="이중차분 대조군 엣지 (기본 VDS0089 하행)")
    parser.add_argument("--real-did", type=float, default=-9.27,
                        help="실측 순효과(%%p). 오차 3분해에 쓴다")
    parser.add_argument("--real-treat", type=float, default=-2.46)
    parser.add_argument("--real-ctrl", type=float, default=6.81)
    parser.add_argument("--node-ids", default=config.NODE_IDS_PATH)
    parser.add_argument("--edge-index", default=config.EDGE_INDEX_PATH)
    parser.add_argument("--norm-mean", default=config.NORM_MEAN_PATH)
    parser.add_argument("--norm-std", default=config.NORM_STD_PATH)
    parser.add_argument("--ckpt", nargs="+",
                        default=[config.checkpoint_path(config.SEED + offset)
                                 for offset in range(config.ENSEMBLE_SIZE)])
    parser.add_argument("--vds", default=None, help="VDS 좌표 CSV (vds_coords.csv)")
    parser.add_argument("--tag", default="EVENT")
    parser.add_argument("--outdir", default=config.output_path("pred_out"))
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[0] 장치 {device}")

    # ── 그래프
    node_ids = np.load(args.node_ids).astype(str)
    edge_index_array = np.load(args.edge_index)
    node_index_of = {node_id: index for index, node_id in enumerate(node_ids)}
    edge_index = torch.tensor(edge_index_array, dtype=torch.long)
    if config.SYMMETRIC_GRAPH:
        edge_index = to_undirected(edge_index)
    print(f"[1] 노드 {len(node_ids):,}  엣지(무향화) {edge_index.shape[1]:,}")

    # ── 학습 노드 부분집합 재구성
    keep, zone_edge_index = training_zone(args.manifest, node_ids, edge_index, config.ZONE_HOP)
    print(f"[2] 학습 노드 재구성: {len(keep):,} / {len(node_ids):,} "
          f"({len(keep)/len(node_ids)*100:.1f}%, {config.ZONE_HOP}홉)")

    mean = np.load(args.norm_mean)
    std = np.load(args.norm_std)
    print(f"[2] norm_mean {mean.shape}  norm_std {std.shape}")
    if mean.shape[0] != len(keep):
        sys.exit(f"[중단] 학습 노드 수 불일치: 재구성 {len(keep)} vs 저장된 통계 {mean.shape[0]}\n"
                 f"        manifest 또는 node_ids/edge_index 가 학습 당시와 다릅니다.")
    print("[2] ✔ 학습 노드 재구성 검증 통과")

    # ── 통제 조건
    links = args.links.split()
    adjacency = build_adjacency(edge_index_array, len(node_ids))
    n_steps = config.N_INTERVALS
    control_full, zone, hop_distance = control_for_links(links, node_index_of, adjacency, n_steps,
                                                         args.onset, args.release)

    keep_set = set(keep.tolist())
    links_in_keep = [link for link in links
                     if link in node_index_of and node_index_of[link] in keep_set]
    print(f"[3] 통제 링크 {len(links)}개 중 학습 노드 포함 {len(links_in_keep)}개: {links_in_keep}")
    if not links_in_keep:
        sys.exit("[중단] 통제 링크가 학습 노드 밖입니다. 예측 불가.")
    n_zone = int((zone[keep] > 0).sum())
    print(f"[3] 영향권(ctl_zone>0) 노드 {n_zone:,} / {len(keep):,}")
    for hop in range(config.CONTROL_MAX_HOP + 1):
        print(f"      {hop}홉 {int((hop_distance[keep] == hop).sum()):,}개")

    # ── 데이터
    control_matrix = read_matrix(args.control, node_ids)
    baseline_matrix = read_matrix(args.baseline, node_ids)
    delta_matrix = control_matrix - baseline_matrix          # 차분 = 정답 정의
    print(f"[4] 인터벌 {delta_matrix.shape[1]}개, 차분 절대합 {np.abs(delta_matrix).sum():,.0f}")

    control_kept = control_full[keep]
    inputs, targets = make_windows(delta_matrix[keep], INPUT_STEPS, HORIZON_STEPS, control_kept)
    _, baselines = make_windows(baseline_matrix[keep], INPUT_STEPS, HORIZON_STEPS, control_kept)
    n_windows = inputs.shape[0]
    print(f"[4] 윈도우 {n_windows}개  X{inputs.shape}  Y{targets.shape}")

    # ── 정규화
    batch_mean = mean[None, :, None, :]
    batch_std = std[None, :, None, :]
    normalized_inputs = ((inputs - batch_mean) / batch_std).astype(np.float32)
    slots = np.arange(n_windows, dtype=np.int64)

    # ── 모델
    in_features = inputs.shape[-1]
    out_features = targets.shape[-1]
    zone_edge_index = zone_edge_index.to(device)
    models = load_ensemble(args.ckpt, in_features, out_features, len(keep), n_windows, device)
    predictions = []
    for path, model in models:
        with torch.no_grad():
            output = model(torch.tensor(normalized_inputs).to(device), zone_edge_index,
                           torch.tensor(slots).to(device), None)
            output = (output.cpu().numpy() * std[None, :, None, :out_features]
                      + mean[None, :, None, :out_features])
        predictions.append(output)
        print(f"[5] {os.path.basename(path)} 추론 완료")
    if not predictions:
        sys.exit("[중단] 로드된 체크포인트 없음")
    prediction = np.mean(predictions, axis=0)
    print(f"[5] 앙상블 {len(predictions)}개 평균")

    # ── 변화율 비교
    zone_mask = zone[keep] > 0
    rate_rows = []
    mae_rows = []
    print(f"\n  ── {args.tag} · 변화율 (%) — SALT 실측 / 모델 예측 ──")
    print(f"    {'범위':10s} {'특성':16s} {'SALT':>9s} {'모델':>9s} {'오차%p':>9s} {'셀':>8s}")
    for label, link_mask in [("영향권 내", zone_mask), ("영향권 밖", ~zone_mask), ("전체", None)]:
        for index, name in enumerate(FEATURES):
            salt_rate, n_cells = change_rate(targets, baselines, index, link_mask)
            model_rate, _ = change_rate(prediction, baselines, index, link_mask)
            print(f"    {label:10s} {name:16s} {salt_rate:+9.3f} {model_rate:+9.3f} "
                  f"{model_rate-salt_rate:+9.3f} {n_cells:8,d}")
            rate_rows.append(dict(tag=args.tag, scope=label, feature=name,
                                  salt_pct=round(salt_rate, 4), model_pct=round(model_rate, 4),
                                  err_pp=round(model_rate - salt_rate, 4), n_cell=n_cells))

    print(f"\n  ── {args.tag} · 지평선별 MAE (원단위, 영향권 내) ──")
    print(f"    {'특성':16s} {'H=1':>10s} {'H=2':>10s} {'H=3':>10s} {'정답|평균|':>11s}")
    for index, name in enumerate(FEATURES):
        maes = [float(np.abs(prediction[:, zone_mask, horizon, index]
                             - targets[:, zone_mask, horizon, index]).mean())
                for horizon in range(HORIZON_STEPS)]
        mean_abs_true = float(np.abs(targets[:, zone_mask, :, index]).mean())
        print(f"    {name:16s} " + " ".join(f"{value:10.4f}" for value in maes)
              + f" {mean_abs_true:11.4f}")
        if mean_abs_true > 0:
            relative_h1 = round(maes[0] / mean_abs_true * 100, 2)
        else:
            relative_h1 = float("nan")
        mae_rows.append(dict(tag=args.tag, scope="영향권내", feature=name,
                             mae_h1=round(maes[0], 5), mae_h2=round(maes[1], 5),
                             mae_h3=round(maes[2], 5), mean_abs_true=round(mean_abs_true, 5),
                             nmae_h1_pct=relative_h1))

    # ── 이중차분: 오차 3분해의 모델 행
    #    실측 대조는 VDS0089 상행(처리군) / 하행(대조군) 의 순효과로 한다.
    #    같은 지점·같은 날이므로 배경 추세가 상쇄된다.
    #    창(window) 가중과 구간(interval) 합은 값이 다르다. 모델 예측은 창 단위로만 있으므로
    #    구간으로 다시 배치해 평균한 뒤 합한다. SALT 는 전 구간과 예측 구간 두 방식을 함께 낸다.
    #    analysis/c37_variants.py 는 구간 합 방식이므로 그 값과 대조하려면 '구간 합' 행을 본다.
    print(f"\n  ── {args.tag} · 이중차분 (VDS0089 기준) ──")
    keep_position = {int(node): position for position, node in enumerate(keep)}
    treat_node = node_index_of.get(args.did_treat)
    control_node = node_index_of.get(args.did_ctrl)
    did_rows = []
    if treat_node is None or control_node is None:
        print(f"    [!] 엣지를 node_ids 에서 찾지 못함: "
              f"{args.did_treat if treat_node is None else ''} "
              f"{args.did_ctrl if control_node is None else ''}")
    elif treat_node not in keep_position or control_node not in keep_position:
        print(f"    [!] 이중차분 엣지가 학습 노드(keep) 밖입니다 — 모델 예측 불가")
        print(f"        처리군 {args.did_treat} {'포함' if treat_node in keep_position else '누락'} · "
              f"대조군 {args.did_ctrl} {'포함' if control_node in keep_position else '누락'}")
    else:
        treat_position = keep_position[treat_node]
        control_position = keep_position[control_node]

        # 모델은 인터벌 INPUT_STEPS 부터 끝까지만 예측한다. 앞 칸은 입력으로만 쓰인다.
        # SALT 전 구간과 바로 비교하면 '통제 초기 구간이 빠진 차이' 가 근사 오차처럼 섞이므로
        # 같은 구간으로 맞춘다.
        first_step = INPUT_STEPS
        last_step = INPUT_STEPS + n_windows + HORIZON_STEPS - 2
        window_begin = config.ANALYSIS_BEGIN + first_step * config.INTERVAL_SECONDS
        window_end = config.ANALYSIS_BEGIN + (last_step + 1) * config.INTERVAL_SECONDS
        print(f"    예측 구간 {first_step}~{last_step} = {clock(window_begin)}~{clock(window_end)}  "
              f"(전구간 {clock(config.ANALYSIS_BEGIN)}~{clock(config.ANALYSIS_END)})")

        def model_interval_sum(position, feature_index):
            """창 예측을 인터벌로 다시 배치해 평균한 뒤 합한다. SALT 와 가중이 같아진다."""
            totals = np.zeros(n_steps)
            counts = np.zeros(n_steps)
            for window in range(n_windows):
                for horizon in range(HORIZON_STEPS):
                    totals[window + INPUT_STEPS + horizon] += float(
                        prediction[window, position, horizon, feature_index])
                    counts[window + INPUT_STEPS + horizon] += 1
            covered = counts > 0
            return float((totals[covered] / counts[covered]).sum())

        def salt_rate_full(node, feature_index):
            base = float(baseline_matrix[node, :, feature_index].sum())
            if base <= 0:
                return float("nan")
            change = float((control_matrix[node, :, feature_index]
                            - baseline_matrix[node, :, feature_index]).sum())
            return change / base * 100.0

        def salt_rate_window(node, feature_index):
            base = float(baseline_matrix[node, first_step:last_step + 1, feature_index].sum())
            if base <= 0:
                return float("nan")
            change = float((control_matrix[node, first_step:last_step + 1, feature_index]
                            - baseline_matrix[node, first_step:last_step + 1, feature_index]).sum())
            return change / base * 100.0

        def model_rate_window(node, position, feature_index):
            base = float(baseline_matrix[node, first_step:last_step + 1, feature_index].sum())
            if base <= 0:
                return float("nan")
            return model_interval_sum(position, feature_index) / base * 100.0

        window_label = f"{clock(window_begin)}~{clock(window_end)}"
        for index, name in enumerate(FEATURES):
            if name == "WaitingQLength":
                continue
            full_treat = salt_rate_full(treat_node, index)
            full_control = salt_rate_full(control_node, index)
            salt_treat = salt_rate_window(treat_node, index)
            salt_control = salt_rate_window(control_node, index)
            model_treat = model_rate_window(treat_node, treat_position, index)
            model_control = model_rate_window(control_node, control_position, index)
            print(f"\n    [{name}]")
            print(f"      {'':20s} {'처리군':>9s} {'대조군':>9s} {'순효과':>10s}")
            print(f"      {'SALT 전구간 07-10':20s} {full_treat:+9.2f} {full_control:+9.2f} "
                  f"{full_treat-full_control:+10.2f}")
            print(f"      {'SALT 예측구간 08-10':20s} {salt_treat:+9.2f} {salt_control:+9.2f} "
                  f"{salt_treat-salt_control:+10.2f}")
            print(f"      {'모델 예측구간 08-10':20s} {model_treat:+9.2f} {model_control:+9.2f} "
                  f"{model_treat-model_control:+10.2f}")
            did_rows.append(dict(tag=args.tag, feature=name,
                                 salt_full_treat=round(full_treat, 3),
                                 salt_full_ctrl=round(full_control, 3),
                                 salt_full_did=round(full_treat - full_control, 3),
                                 salt_pred_treat=round(salt_treat, 3),
                                 salt_pred_ctrl=round(salt_control, 3),
                                 salt_pred_did=round(salt_treat - salt_control, 3),
                                 model_treat=round(model_treat, 3),
                                 model_ctrl=round(model_control, 3),
                                 model_did=round(model_treat - model_control, 3),
                                 window=window_label))
            if name == "VehPassed":
                salt_did = salt_treat - salt_control
                model_did = model_treat - model_control
                real_did = args.real_did
                print(f"\n      ── 오차 3분해  (전부 {window_label} 기준) ──")
                print(f"      실측 VDS  순효과 {real_did:+.2f}%p")
                print(f"      ① 시뮬 재현   SALT − 실측 = {salt_did - real_did:+.2f}%p")
                print(f"      ② 모델 근사   모델 − SALT = {model_did - salt_did:+.2f}%p")
                print(f"      ③ 전체        모델 − 실측 = {model_did - real_did:+.2f}%p")
                residual = (salt_did - real_did) + (model_did - salt_did) - (model_did - real_did)
                print(f"      ①+②=③ 검산 잔차 {residual:+.4f}%p "
                      f"({'닫힘' if abs(residual) < 1e-6 else '★ 불일치'})")
                print(f"      ★ --real-did 에는 {window_label} 실측 순효과를")
                print(f"        넣어야 한다:  python -m validation.vds_did --begin {clock(window_begin)} "
                      f"--end {clock(window_end)}")
                print(f"        전구간(07-10) SALT 순효과는 {full_treat-full_control:+.2f}%p 로 "
                      f"{salt_did-(full_treat-full_control):+.2f}%p 차이가 난다.")
                did_rows[-1].update(real_did=real_did,
                                    err1_sim=round(salt_did - real_did, 3),
                                    err2_model=round(model_did - salt_did, 3),
                                    err3_total=round(model_did - real_did, 3))

    # ── VDS 지점
    vds_rows = []
    if args.vds and os.path.exists(args.vds):
        with io.open(args.vds, encoding="utf-8-sig") as handle:
            vds_points = [row for row in csv.DictReader(handle)
                          if row.get("vds_id") and row.get("in_net") == "1"]
        print(f"\n  ── {args.tag} · VDS 지점 (VehPassed 합, 07:00~10:00 창 기준) ──")
        print(f"    {'VDS':11s} {'홉':>3s} {'기준':>10s} {'SALT':>10s} {'모델':>10s} "
              f"{'SALT%':>8s} {'모델%':>8s}")
        for point in sorted(vds_points, key=lambda row: float(row.get("dist_m") or 9e9)):
            link = point["edge_id"].strip()
            node = node_index_of.get(link)
            if node is None or node not in keep_position:
                continue
            position = keep_position[node]
            base_total = float(baselines[:, position, :, 0].sum())
            salt_total = float(targets[:, position, :, 0].sum())
            model_total = float(prediction[:, position, :, 0].sum())
            if base_total < 1:
                continue
            hop = int(hop_distance[node])
            hop_text = "—" if hop < 0 else str(hop)
            print(f"    {point['vds_id']:11s} {hop_text:>3s} {base_total:10.1f} {salt_total:+10.1f} "
                  f"{model_total:+10.1f} {salt_total/base_total*100:+8.2f} "
                  f"{model_total/base_total*100:+8.2f}")
            vds_rows.append(dict(tag=args.tag, vds_id=point["vds_id"], edge_id=link,
                                 hop=hop, dist_m=point.get("dist_m", ""),
                                 base_veh=round(base_total, 1), salt_delta=round(salt_total, 1),
                                 model_delta=round(model_total, 1),
                                 salt_pct=round(salt_total / base_total * 100, 3),
                                 model_pct=round(model_total / base_total * 100, 3)))

    print(f"\n[6] 저장 → {args.outdir}")
    write_rows(args.outdir, f"{args.tag}_pred_rate.csv", rate_rows)
    write_rows(args.outdir, f"{args.tag}_pred_did.csv", did_rows)
    write_rows(args.outdir, f"{args.tag}_pred_mae.csv", mae_rows)
    write_rows(args.outdir, f"{args.tag}_pred_vds.csv", vds_rows)

    np.savez_compressed(os.path.join(args.outdir, f"{args.tag}_pred.npz"),
                        pred=prediction.astype(np.float32), true=targets.astype(np.float32),
                        base=baselines.astype(np.float32), keep=keep,
                        zone=zone[keep].astype(np.float32),
                        hop=hop_distance[keep].astype(np.int16))
    print(f"    {args.tag}_pred.npz  (예측·정답·기준값 원배열)")


if __name__ == "__main__":
    main()
