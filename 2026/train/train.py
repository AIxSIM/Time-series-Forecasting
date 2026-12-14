"""
STGCN 대리모델 학습.

실행: 저장소 루트에서 python -m train.train
설정은 모두 config.py 에서 바꾼다. 실행할 때마다 OUTPUT_ROOT 의 체크포인트,
정규화 통계, 지표 CSV 를 덮어쓰므로 필요하면 먼저 train/backup_run.py 로 보관한다.

처리 순서
  1. 데이터 로드     : data/loader.py 로 모든 시나리오를 윈도우 배열로 읽고 그래프를 무향화한다.
  2. 분할           : manifest 의 split_location 으로 구간(corridor) 단위 train/val 을 나눈다.
                      같은 구간의 단방향/양방향은 통제 지점이 같아 강하게 상관되므로
                      시나리오 단위로 나누면 정보가 샌다.
  3. 국면 라벨      : 윈도우의 예측 구간이 통제 개시 시점보다 앞(사전), 걸침(전이), 뒤(활성)인지
                      표시하고, 시나리오 안에서 몇 번째 윈도우인지(시간 슬롯)를 매긴다.
  4. 영향권         : 평가용으로 val 통제 링크에서 INFLUENCE_HOP 홉 안의 링크를 표시하고,
                      ZONE_ONLY 이면 전 시나리오 통제 링크에서 ZONE_HOP 홉 안의 링크만 남긴다.
  5. 정규화         : train 분할로 링크별 평균·표준편차를 구해 저장하고 입력과 정답을 정규화한다.
                      통제 조건 채널은 이미 0~1 지시값이라 정규화하지 않는다.
  6. 학습           : 시드를 바꿔 ENSEMBLE_SIZE 개 모델을 학습한다. 미니배치 Adam,
                      val MSE 기준 조기 종료와 학습률 감쇠를 쓰고, 가장 좋은 가중치를 저장한다.
  7. 평가           : evaluate/report.py 로 기준선 비교, 국면·영향권 분해, 변화율, 추론 속도를 낸다.

출력 (OUTPUT_ROOT)
  stgcn_gcn_s<시드>.pt, norm_mean.npy, norm_std.npy, training_log.csv,
  그리고 evaluate/report.py 가 쓰는 metrics_*.csv, change_rate*.csv, speed_bench_*.csv
"""
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.utils import to_undirected
from tqdm import tqdm

import config
from data.graph_utils import expand_by_hops, manifest_rows, subset_graph
from data.loader import compute_global_norm_stats, load_all_scenarios, require_manifest
from evaluate import report
from model.stgcn import build_stgcn

PHASES = ["사전", "전이", "활성"]


# ── 1. 데이터 로드 ───────────────────────────────────────────────
def load_data(device):
    """전 시나리오 윈도우 배열과 무향화한 그래프를 읽는다."""
    result = load_all_scenarios()
    if result is None:
        print("\n데이터가 없어 학습을 건너뜁니다. scenarios/ 에 CSV를 넣어주세요.")
        raise SystemExit
    edge_index_array, node_ids, inputs, targets, groups, scenario_names, baselines = result

    out_features = targets.shape[-1]
    in_features = inputs.shape[-1]
    n_control = in_features - out_features
    print(f"입력 특성 {in_features}개 (교통 {out_features} + 통제 {n_control}) → 출력 {out_features}개")
    if n_control:
        print(f"  통제 조건 {config.CONTROL_FEATURES[:n_control]} 은 입력 전용 (예측 대상 아님)")

    # node_ids 는 중복이 없으므로 edge_index 번호를 그대로 쓴다
    edge_index = torch.tensor(edge_index_array, dtype=torch.long)
    if config.SYMMETRIC_GRAPH:
        edge_index = to_undirected(edge_index)

    return SimpleNamespace(device=device,
                           edge_index=edge_index.to(device),
                           node_ids=node_ids,
                           inputs=inputs,
                           targets=targets,
                           baselines=baselines,
                           groups=np.asarray(groups),
                           scenario_names=scenario_names,
                           in_features=in_features,
                           out_features=out_features,
                           n_control=n_control)


# ── 2. 분할 ──────────────────────────────────────────────────────
def check_manifest_coverage(scenario_names, manifest_path):
    """manifest 와 읽은 시나리오를 대조하고, manifest 의 시나리오 id 집합을 돌려준다.

    manifest 에 없는 시나리오는 분할에서 기본값 train 으로 들어간다. scenarios/ 에
    옛 번호의 출력 CSV 가 남아 있으면 검증 구역 자료가 학습에 섞여 정보가 새는데,
    지표는 정상으로 보이므로 여기서 중단한다.
    """
    manifest_ids = set(pd.read_csv(manifest_path).scenario_id.astype(str))
    unknown = [name for name in scenario_names if str(name) not in manifest_ids]
    if unknown:
        raise SystemExit(
            f"[중단] manifest 에 없는 시나리오 {len(unknown)}개: {unknown[:10]}\n"
            f"        scenarios/ 에서 옛 출력 CSV 를 치우고 다시 실행하세요.")
    loaded = set(map(str, scenario_names))
    without_output = [name for name in manifest_ids if name not in loaded]
    if without_output:
        status = f"  [주의] 출력이 없는 시나리오 {len(without_output)}개: {without_output[:6]}"
    else:
        status = "  · 전부 일치"
    print(f"  시나리오 {len(scenario_names)}개 · manifest {len(manifest_ids)}개" + status)
    return manifest_ids


def build_split(scenario_names, manifest_path):
    """시나리오를 train/val 로 나눈다.

    manifest 의 split_location 에 train 과 val 이 모두 있으면 그대로 쓰고,
    없으면 구간(corr_id) 단위로 25% 를 무작위로 val 에 둔다.
    train 시나리오 번호 집합, val 시나리오 번호 집합, 시나리오별 구간 id 배열을 돌려준다.
    """
    manifest = manifest_rows(manifest_path)
    corridor_of = dict(zip(manifest.scenario_id, manifest.corr_id.fillna("base")))
    split_of = dict(zip(manifest.scenario_id, manifest.split_location))
    corridors = np.array([corridor_of.get(name, "base") for name in scenario_names])
    splits = np.array([split_of.get(name, "train") for name in scenario_names])
    if set(splits) >= {"train", "val"}:
        train_scenarios = set(np.where(splits == "train")[0].tolist())
        val_scenarios = set(np.where(splits == "val")[0].tolist())
        print("분할: manifest.csv 의 split_location (구간 홀드아웃)")
        return train_scenarios, val_scenarios, corridors
    print("분할: manifest 에 val 표시가 없어 구간 단위 무작위로 대체")

    generator = np.random.default_rng(config.SEED)
    unique_corridors = np.unique(corridors)
    permutation = generator.permutation(len(unique_corridors))
    n_val = max(1, int(round(len(unique_corridors) * 0.25)))
    val_corridors = set(unique_corridors[permutation[:n_val]].tolist())
    train_scenarios = {index for index, corridor in enumerate(corridors)
                       if corridor not in val_corridors}
    val_scenarios = {index for index, corridor in enumerate(corridors)
                     if corridor in val_corridors}
    return train_scenarios, val_scenarios, corridors


def split_data(data, manifest_path):
    """분할 결과를 data 에 기록하고 요약을 출력한다."""
    if len(data.scenario_names) < 2:
        raise SystemExit(f"시나리오가 {len(data.scenario_names)}개뿐이라 분할 불가. 최소 2개 필요.")
    train_scenarios, val_scenarios, corridors = build_split(data.scenario_names, manifest_path)
    if not train_scenarios or not val_scenarios:
        raise SystemExit("train 또는 val 이 비었습니다. 분할 설정을 확인하세요.")

    data.train_scenarios = train_scenarios
    data.val_scenarios = val_scenarios
    data.train_mask = np.isin(data.groups, list(train_scenarios))
    data.val_mask = np.isin(data.groups, list(val_scenarios))

    train_corridors = set(corridors[list(train_scenarios)])
    val_corridors = set(corridors[list(val_scenarios)])
    print(f"  train 시나리오 {len(train_scenarios)}개 / val {len(val_scenarios)}개")
    print(f"  train 구간 {len(train_corridors)}개 / val 구간 {len(val_corridors)}개")
    overlap = train_corridors & val_corridors
    overlap.discard("base")
    if overlap:
        print(f"  ⚠ 같은 구간이 양쪽에 존재합니다 (누출): {sorted(overlap)[:5]}")


# ── 3. 국면 라벨과 시간 슬롯 ─────────────────────────────────────
def build_regime(scenario_names, groups, manifest_path):
    """윈도우마다 예측 구간이 통제 개시 시점 기준 어느 국면인지 라벨을 단다.

    사전 : 예측 구간 전체가 개시 전
    전이 : 예측 구간 안에 개시 시점이 있음
    활성 : 예측 구간 전체가 개시 후
    비통제 : 개시 시점이 없는 시나리오
    통제 해제(end)가 시뮬에 반영되지 않는 것으로 확인되어 회복 국면은 두지 않는다.
    같은 시나리오의 윈도우가 시간 순서대로 한 칸 간격으로 놓여 있다고 가정한다.
    """
    manifest = manifest_rows(manifest_path)
    onset_of = dict(zip(manifest.scenario_id, manifest.onset_interval))
    regime = np.empty(len(groups), dtype=object)
    for group in np.unique(groups):
        indices = np.where(groups == group)[0]
        onset = onset_of.get(scenario_names[group], -1)
        for window, sample in enumerate(indices):
            if onset < 0:
                regime[sample] = "비통제"
                continue
            first_step = config.INPUT_STEPS + window
            last_step = config.INPUT_STEPS + config.HORIZON_STEPS - 1 + window
            if last_step < onset:
                regime[sample] = "사전"
            elif first_step <= onset <= last_step:
                regime[sample] = "전이"
            else:
                regime[sample] = "활성"
    return regime


def build_slots(groups):
    """샘플마다 시나리오 안에서 몇 번째 윈도우인지(시간 슬롯) 번호를 매긴다."""
    slots = np.zeros(len(groups), dtype=np.int64)
    for group in np.unique(groups):
        indices = np.where(groups == group)[0]
        slots[indices] = np.arange(len(indices))
    return slots


def build_future_mask(scenario_names, groups, slots, manifest_path):
    """샘플별, 예측 인터벌별로 통제 개시 이후면 1, 이전이면 0 인 마스크를 만든다.

    차분 과제에서 개시 전 정답은 항상 0 이므로, PRE_ONSET_GATE 를 켜면
    이 마스크로 그 구간의 출력을 0 으로 누른다.
    """
    manifest = manifest_rows(manifest_path)
    onset_of = dict(zip(manifest.scenario_id.astype(str), manifest.onset_interval))
    mask = np.ones((len(groups), config.HORIZON_STEPS), dtype=np.float32)
    for sample, (group, slot) in enumerate(zip(groups, slots)):
        onset = onset_of.get(scenario_names[group], -1)
        if onset < 0:
            continue
        for horizon in range(config.HORIZON_STEPS):
            if slot + config.INPUT_STEPS + horizon < onset:
                mask[sample, horizon] = 0.0
    return mask


def label_windows(data, manifest_path):
    """국면 라벨, 시간 슬롯, 개시 전 마스크를 data 에 기록한다."""
    data.regime = build_regime(data.scenario_names, data.groups, manifest_path)
    data.slots = build_slots(data.groups)
    data.n_slots = int(data.slots.max()) + 1
    print(f"  시간 슬롯 {data.n_slots}개 (시나리오당 윈도우 수)")
    data.future_mask = None
    if config.PRE_ONSET_GATE:
        data.future_mask = build_future_mask(data.scenario_names, data.groups, data.slots,
                                             manifest_path)
        masked_share = float((data.future_mask == 0).mean())
        print(f"  개시 전 게이트: 출력 셀의 {masked_share*100:.1f}% 를 0 으로 고정")


# ── 4. 영향권 ────────────────────────────────────────────────────
def control_link_seeds(scenario_names, node_index_of, manifest_path):
    """시나리오들의 manifest loc_links 중 그래프에 있는 링크 번호 집합을 돌려준다."""
    manifest = manifest_rows(manifest_path)
    links_of = dict(zip(manifest.scenario_id.astype(str), manifest.loc_links.fillna("")))
    seeds = set()
    for name in scenario_names:
        for link in str(links_of.get(name, "")).split():
            if link in node_index_of:
                seeds.add(node_index_of[link])
    return seeds


def apply_zone(data, manifest_path):
    """평가용 영향권 마스크를 만들고, ZONE_ONLY 이면 학습 대상 링크를 영향권으로 줄인다."""
    node_index_of = {node_id: index for index, node_id in enumerate(data.node_ids)}
    edge_index_array = data.edge_index.cpu().numpy()
    n_nodes = len(data.node_ids)

    # val 시나리오 통제 링크에서 INFLUENCE_HOP 홉 안 = 평가 분해용 영향권
    val_names = [data.scenario_names[index] for index in data.val_scenarios]
    influence_seeds = control_link_seeds(val_names, node_index_of, manifest_path)
    data.influence_mask = None
    if influence_seeds:
        reached = expand_by_hops(influence_seeds, edge_index_array, config.INFLUENCE_HOP)
        data.influence_mask = np.zeros(n_nodes, dtype=bool)
        data.influence_mask[list(reached)] = True
        print(f"  통제 영향권 링크 {data.influence_mask.sum():,} / {n_nodes:,} "
              f"({data.influence_mask.mean()*100:.1f}%, {config.INFLUENCE_HOP}홉)")

    data.n_nodes = n_nodes
    if not config.ZONE_ONLY:
        return
    zone_seeds = control_link_seeds(data.scenario_names, node_index_of, manifest_path)
    if not zone_seeds:
        print("  ⚠ 통제 링크 정보가 없어 영향권 한정을 건너뜁니다 (전체 노드 사용).")
        return
    reached = expand_by_hops(zone_seeds, edge_index_array, config.ZONE_HOP)
    keep, zone_edge_index = subset_graph(reached, edge_index_array, n_nodes)
    print(f"영향권 한정: 노드 {n_nodes:,} → {len(keep):,} "
          f"({len(keep)/n_nodes*100:.1f}%, {config.ZONE_HOP}홉), "
          f"엣지 {data.edge_index.shape[1]:,} → {zone_edge_index.shape[1]:,}")
    data.inputs = data.inputs[:, keep]
    data.targets = data.targets[:, keep]
    if data.baselines is not None:
        data.baselines = data.baselines[:, keep]
    data.node_ids = np.asarray(data.node_ids)[keep]
    data.edge_index = zone_edge_index.to(data.device)
    data.n_nodes = len(keep)
    if data.influence_mask is not None:
        data.influence_mask = data.influence_mask[keep]


# ── 5. 정규화 ────────────────────────────────────────────────────
def compute_norm_stats(data):
    """train 분할로 정규화 통계를 구해 저장하고, 배치 축을 붙인 평균·표준편차를 돌려준다."""
    out_features = data.out_features
    train_inputs = data.inputs[data.train_mask]
    if config.NORMALIZATION == "link":
        # 링크별 z-score: 샘플과 인터벌 축으로 평균을 내 링크 x 특성 통계를 만든다
        mean = train_inputs.mean(axis=(0, 2)).astype(np.float32)
        std = train_inputs.std(axis=(0, 2)).astype(np.float32)
        # 거의 상수인 링크가 정규화 후 폭발하지 않도록 하한을 분포 기반으로 잡는다
        floor = []
        for feature in range(std.shape[1]):
            positive = std[:, feature] > 0
            if positive.any():
                floor.append(np.quantile(std[:, feature][positive], config.STD_FLOOR_QUANTILE))
            else:
                floor.append(1.0)
        floor = np.array(floor, dtype=np.float32)
        std = np.maximum(std, floor[None, :])
        print(f"  std 하한(특성별): {np.round(floor[:out_features], 4).tolist()}")
        # 통제 조건은 이미 0~1 범위의 지시값이라 정규화하면 의미가 깨진다
        if data.n_control:
            mean[:, out_features:] = 0.0
            std[:, out_features:] = 1.0
        batch_mean = mean[None, :, None, :]
        batch_std = std[None, :, None, :]
        print(f"정규화: 링크별 z-score  (mean/std shape {mean.shape})")
    else:
        mean, std = compute_global_norm_stats(train_inputs)
        if data.n_control:
            mean[..., out_features:] = 0.0
            std[..., out_features:] = 1.0
        batch_mean = mean
        batch_std = std
        print("정규화: 전역 z-score")
    np.save(config.NORM_MEAN_PATH, mean)
    np.save(config.NORM_STD_PATH, std)
    return batch_mean, batch_std


def normalize(values, batch_mean, batch_std, n_channels=None):
    """정규화한 float32 배열을 돌려준다. n_channels 를 주면 앞 채널 통계만 쓴다(정답용)."""
    mean = batch_mean
    std = batch_std
    if n_channels is not None:
        mean = mean[..., :n_channels] if np.ndim(mean) else mean
        std = std[..., :n_channels] if np.ndim(std) else std
    return ((values - mean) / std).astype(np.float32)


def prepare_tensors(data):
    """정규화한 train/val 텐서와 역정규화용 평균·표준편차 텐서를 data 에 기록한다."""
    batch_mean, batch_std = compute_norm_stats(data)
    out_features = data.out_features
    train_mask = data.train_mask
    val_mask = data.val_mask

    data.train_inputs = torch.tensor(normalize(data.inputs[train_mask], batch_mean, batch_std))
    data.train_targets = torch.tensor(normalize(data.targets[train_mask], batch_mean, batch_std,
                                                out_features))
    data.val_inputs = torch.tensor(normalize(data.inputs[val_mask], batch_mean, batch_std))
    data.val_targets = torch.tensor(normalize(data.targets[val_mask], batch_mean, batch_std,
                                              out_features))
    data.train_slots = torch.tensor(data.slots[train_mask])
    data.val_slots = torch.tensor(data.slots[val_mask])
    data.train_future_mask = None
    data.val_future_mask = None
    if data.future_mask is not None:
        data.train_future_mask = torch.tensor(data.future_mask[train_mask])
        data.val_future_mask = torch.tensor(data.future_mask[val_mask])

    # 예측값 역정규화용. 앞쪽 교통 특성 채널만 쓴다.
    mean_array = np.asarray(batch_mean, dtype=np.float32)
    std_array = np.asarray(batch_std, dtype=np.float32)
    data.mean_tensor = torch.tensor(mean_array[..., :out_features].copy()).to(data.device)
    data.std_tensor = torch.tensor(std_array[..., :out_features].copy()).to(data.device)

    print(f"학습 준비 완료: train {data.train_inputs.shape[0]} / val {data.val_inputs.shape[0]}샘플, "
          f"노드 {data.n_nodes}, 엣지 {data.edge_index.shape[1]}, 특성 {out_features}개")


def prepare_data(device):
    """1~5단계를 차례로 실행해 학습에 필요한 모든 것을 담은 data 를 돌려준다."""
    data = load_data(device)
    manifest_path = require_manifest()
    print(f"manifest: {manifest_path}")
    data.manifest_ids = check_manifest_coverage(data.scenario_names, manifest_path)
    data.manifest_path = manifest_path
    split_data(data, manifest_path)
    label_windows(data, manifest_path)
    apply_zone(data, manifest_path)
    prepare_tensors(data)
    return data


# ── 6. 학습 ──────────────────────────────────────────────────────
def build_model(data):
    """config 설정과 data 의 크기로 STGCN 을 만든다."""
    return build_stgcn(data.in_features, data.out_features, n_nodes=data.n_nodes,
                       n_slots=data.n_slots, device=data.device)


def chunk_or_none(tensor, start, end, device):
    """tensor 가 있으면 [start:end] 구간을 device 로 옮겨 돌려준다."""
    if tensor is None:
        return None
    return tensor[start:end].to(device)


@torch.no_grad()
def evaluate_loss(model, data, loss_function, chunk=config.PREDICT_CHUNK):
    """val 전체의 정규화 MSE 와 원단위 특성별 MAE 를 청크로 나눠 잰다.

    MAE 는 정규화를 되돌린 값이라 실제 대수·속도·대기열 단위로 읽을 수 있다.
    """
    model.eval()
    total_loss = 0.0
    n_samples = 0
    absolute_error_sum = torch.zeros(data.val_targets.shape[-1], device=data.device)
    n_cells = 0
    for start in range(0, data.val_inputs.shape[0], chunk):
        end = start + chunk
        input_batch = data.val_inputs[start:end].to(data.device)
        target_batch = data.val_targets[start:end].to(data.device)
        mask_batch = chunk_or_none(data.val_future_mask, start, end, data.device)
        prediction = model(input_batch, data.edge_index,
                           data.val_slots[start:end].to(data.device), mask_batch)
        total_loss += loss_function(prediction, target_batch).item() * input_batch.shape[0]
        n_samples += input_batch.shape[0]
        # 원단위 오차. 평균항은 빼면 상쇄되므로 표준편차만 곱한다.
        absolute_error = ((prediction - target_batch) * data.std_tensor).abs()
        absolute_error_sum += absolute_error.sum(dim=(0, 1, 2))
        n_cells += absolute_error.shape[0] * absolute_error.shape[1] * absolute_error.shape[2]
    model.train()
    return total_loss / max(n_samples, 1), (absolute_error_sum / max(n_cells, 1)).cpu().numpy()


def train_one(seed, data, loss_function):
    """시드 하나로 모델을 학습하고, val 이 가장 좋았던 가중치를 복원해 돌려준다.

    모델, 최고 val MSE, 에폭별 로그 행 목록을 돌려준다.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)

    n_train = data.train_inputs.shape[0]
    steps_per_epoch = int(np.ceil(n_train / config.BATCH_SIZE))
    short_names = [name[:3] for name in config.FEATURES]
    best = {"mse": float("inf"), "epoch": -1, "state": None}
    epochs_without_improvement = 0
    log_rows = []
    start_time = time.time()
    progress = tqdm(total=config.EPOCHS * steps_per_epoch, desc=f"학습 s{seed}", ncols=110,
                    unit="step",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
    for epoch in range(config.EPOCHS):
        permutation = torch.randperm(n_train)
        running_loss = 0.0
        for step in range(steps_per_epoch):
            indices = permutation[step * config.BATCH_SIZE:(step + 1) * config.BATCH_SIZE]
            input_batch = data.train_inputs[indices].to(data.device)
            target_batch = data.train_targets[indices].to(data.device)
            mask_batch = None
            if data.train_future_mask is not None:
                mask_batch = data.train_future_mask[indices].to(data.device)
            optimizer.zero_grad()
            prediction = model(input_batch, data.edge_index,
                               data.train_slots[indices].to(data.device), mask_batch)
            loss = loss_function(prediction, target_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += loss.item() * input_batch.shape[0]
            progress.update(1)
        train_mse = running_loss / n_train

        improved = False
        val_mse = float("nan")
        val_mae = None
        if (epoch + 1) % config.EVAL_EVERY == 0 or epoch == config.EPOCHS - 1:
            val_mse, val_mae = evaluate_loss(model, data, loss_function)
            scheduler.step(val_mse)
            if val_mse < best["mse"] - 1e-6:
                best.update(mse=val_mse, epoch=epoch,
                            state={key: value.detach().clone()
                                   for key, value in model.state_dict().items()})
                epochs_without_improvement = 0
                improved = True
            else:
                epochs_without_improvement += 1

        postfix = {"ep": f"{epoch+1}/{config.EPOCHS}", "tr": f"{train_mse:.4f}",
                   "val": f"{val_mse:.4f}", "best": f"{best['mse']:.4f}"}
        if val_mae is not None:
            postfix["mae"] = "/".join(f"{value:.2f}" for value in val_mae)
        progress.set_postfix(**postfix)

        learning_rate = optimizer.param_groups[0]["lr"]
        if improved or (epoch + 1) % config.LOG_EVERY == 0:
            if val_mae is not None:
                mae_text = "  " + "  ".join(f"{name}={value:.3f}"
                                            for name, value in zip(short_names, val_mae))
            else:
                mae_text = ""
            progress.write(f"  s{seed} ep {epoch+1:4d}  train {train_mse:8.4f}  val {val_mse:8.4f}"
                           f"{' *' if improved else '  '}{mae_text}  lr {learning_rate:.2e}")

        log_row = dict(seed=seed, epoch=epoch + 1, train_mse=train_mse, val_mse=val_mse,
                       lr=learning_rate, best=improved,
                       elapsed_s=round(time.time() - start_time, 1))
        if val_mae is not None:
            for index, name in enumerate(config.FEATURES):
                log_row[f"val_mae_{name}"] = float(val_mae[index])
        log_rows.append(log_row)
        if epochs_without_improvement >= config.PATIENCE:
            progress.write(f"  s{seed} 조기 종료: {config.PATIENCE}에폭 동안 val 개선 없음 "
                           f"(epoch {epoch + 1})")
            break
    progress.close()

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    print(f"  s{seed} best epoch {best['epoch'] + 1}  val MSE {best['mse']:.4f}  "
          f"({(time.time() - start_time)/60:.1f}분)")
    torch.save(model.state_dict(), config.checkpoint_path(seed))
    if model.alpha is not None:
        alpha = model.alpha.detach().cpu().numpy()
        print("    alpha: " + "  ".join(f"{name}={alpha[index]:+.3f}"
                                         for index, name in enumerate(config.FEATURES)))
    return model, best["mse"], log_rows


def train_ensemble(data):
    """ENSEMBLE_SIZE 개 시드로 학습하고 모델 목록과 파라미터 수를 돌려준다."""
    probe_model = build_model(data)
    n_parameters = sum(parameter.numel() for parameter in probe_model.parameters())
    embedding_parameters = 0
    if config.NODE_EMBEDDING_DIM:
        embedding_parameters += data.n_nodes * config.NODE_EMBEDDING_DIM
    if config.SLOT_EMBEDDING_DIM:
        embedding_parameters += data.n_slots * config.SLOT_EMBEDDING_DIM
    print(f"모델 파라미터 {n_parameters:,}개 (공유 {n_parameters - embedding_parameters:,} "
          f"+ 임베딩 {embedding_parameters:,})")
    print(f"정규화: weight_decay={config.WEIGHT_DECAY}, dropout={config.DROPOUT}")
    del probe_model

    loss_function = nn.MSELoss()
    steps_per_epoch = int(np.ceil(data.train_inputs.shape[0] / config.BATCH_SIZE))
    short_names = [name[:3] for name in config.FEATURES]
    ensemble_note = f", 앙상블 {config.ENSEMBLE_SIZE}개" if config.ENSEMBLE_SIZE > 1 else ""
    print(f"\n=== 학습 시작 === (에폭당 {steps_per_epoch}스텝, 배치 {config.BATCH_SIZE}, "
          f"최대 {config.EPOCHS}에폭" + ensemble_note + ")")
    print(f"진행바의 ep=에폭, tr=train MSE, val=val MSE, best=최고 val, "
          f"{'/'.join(short_names)}=원단위 val MAE")

    models = []
    best_mse_list = []
    all_log_rows = []
    start_time = time.time()
    for offset in range(config.ENSEMBLE_SIZE):
        model, best_mse, log_rows = train_one(config.SEED + offset, data, loss_function)
        models.append(model)
        best_mse_list.append(best_mse)
        all_log_rows += log_rows
    pd.DataFrame(all_log_rows).to_csv(config.TRAINING_LOG_PATH, index=False, encoding="utf-8-sig")
    print(f"\n총 학습 시간 {(time.time() - start_time)/60:.1f}분   로그: {config.TRAINING_LOG_PATH}")
    if config.ENSEMBLE_SIZE > 1:
        print(f"개별 best val MSE: {[round(value, 4) for value in best_mse_list]}  "
              f"평균 {np.mean(best_mse_list):.4f}")
    return models, n_parameters


def main():
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.makedirs(config.OUTPUT_ROOT, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"학습 디바이스: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    data = prepare_data(device)
    models, n_parameters = train_ensemble(data)
    report.report_all(data, models, n_parameters)


if __name__ == "__main__":
    main()
