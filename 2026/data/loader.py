"""
시뮬레이션 결과를 학습용 윈도우 배열로 바꾸는 전처리 모듈.

train/train.py 가 load_all_scenarios() 를 호출해 학습 데이터를 얻는다.
infer/predict_event.py 도 같은 함수(csv_to_matrix, control_features_from_links,
make_windows)를 써서 학습 때와 똑같이 전처리한다.

처리 순서
  1. 그래프 로드      : edge_index.npy 와 node_ids.npy 를 읽는다. 링크 순서는 node_ids 를 따른다.
  2. CSV → 행렬       : 시나리오별 PeriodicOutput CSV 에서 분석 구간(07:00~10:00)만 잘라
                        링크 x 인터벌 x 교통 특성 행렬을 만든다. 없는 링크는 0 이다.
  3. 변화량 계산      : TARGET 이 "delta" 이면 같은 route 의 무통제 시나리오 행렬을 빼서
                        통제가 만든 변화량만 남긴다. 무통제 시나리오 자신은 제외한다.
  4. 통제 조건        : manifest 의 통제 링크와 개시·해제 인터벌로
                        ctl_zone, ctl_active, ctl_phase 세 채널을 만든다.
  5. 윈도우 자르기    : 시간 순서대로 한 칸씩 밀며 입력 INPUT_STEPS 칸, 정답 HORIZON_STEPS 칸을
                        자른다. 입력은 교통 특성 뒤에 통제 조건을 붙이고, 정답은 교통 특성만이다.

반환값 (load_all_scenarios)
  edge_index      : 전체 링크 그래프 배열
  node_ids        : 링크 id 배열
  inputs          : 모든 윈도우의 입력. 축 순서는 샘플, 링크, 인터벌, 특성
  targets         : 모든 윈도우의 정답 (교통 특성만)
  groups          : 샘플별 시나리오 번호 (scenario_names 의 위치)
  scenario_names  : 시나리오 id 목록 (manifest 의 scenario_id 형식)
  baselines       : 정답과 같은 위치의 무통제 절대값. 변화율 계산의 분모로 쓴다

주의
  같은 시나리오의 윈도우는 시간 순서대로 한 칸 간격으로 만들어진다. train/train.py 의
  국면 라벨과 evaluate/metrics.py 의 infer_slots 가 이 순서를 가정하므로 섞으면 안 된다.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

import config
from data.graph_utils import build_adjacency, hop_distance, manifest_rows


def load_graph():
    """전 시나리오가 공유하는 링크 그래프와 링크 id 목록을 읽는다."""
    edge_index = np.load(config.EDGE_INDEX_PATH)
    node_ids = np.load(config.NODE_IDS_PATH).astype(str)
    return edge_index, node_ids


def scenario_id_from_path(path):
    """PeriodicOutput 파일명에서 manifest 의 scenario_id 를 만든다.

    파일명에 "Scenario_<번호>" 가 있으면 그대로 쓰고, 없으면 "_PeriodicOutput.csv"
    직전의 마지막 정수를 시나리오 번호로 보고 "Scenario_<번호>" 를 만든다.
    """
    file_name = os.path.basename(path)
    match = re.search(r"(Scenario_\d+)", file_name)
    if match:
        return match.group(1)
    stem = re.sub(r"_PeriodicOutput\.csv$", "", file_name, flags=re.I)
    numbers = re.findall(r"\d+", stem)
    if numbers:
        return "Scenario_%d" % int(numbers[-1])
    return stem


def require_manifest():
    """config.MANIFEST_PATH 가 있는지 확인하고 경로를 돌려준다. 없으면 중단한다.

    manifest 없이 진행하면 통제 조건 없이 학습이 끝나는데, 지표는 정상으로 보여
    원인을 알아채기 어렵다. 그래서 조용히 넘어가지 않고 중단한다.
    """
    if not os.path.exists(config.MANIFEST_PATH):
        raise SystemExit("[중단] manifest 를 찾지 못했습니다: %s\n"
                         "        config.py 의 MANIFEST_PATH 를 확인하세요." % config.MANIFEST_PATH)
    return config.MANIFEST_PATH


def control_features_from_links(seeds, adjacency, n_steps, onset, release):
    """통제 링크 번호와 개시·해제 인터벌로 통제 조건 배열을 만든다.

    seeds   : 통제 링크의 노드 번호 목록
    onset   : 통제 개시 인터벌 번호
    release : 통제 해제 인터벌 번호. 음수면 끝까지 통제한다

    링크 x 인터벌 x 통제 채널 배열과 함께, 링크별 ctl_zone 값과 홉 거리를 돌려준다.
    """
    distance = hop_distance(adjacency, seeds, config.CONTROL_MAX_HOP)
    zone = np.where(distance >= 0, np.exp(-distance.astype(np.float32)), 0.0).astype(np.float32)
    if release < 0:
        release = n_steps
    steps = np.arange(n_steps, dtype=np.float32)
    active = ((steps >= onset) & (steps < release)).astype(np.float32)
    phase = np.clip((steps - onset) / config.CONTROL_PHASE_SCALE, -1.0, 1.0)

    control = np.zeros((len(adjacency), n_steps, len(config.CONTROL_FEATURES)), dtype=np.float32)
    control[:, :, 0] = zone[:, None]
    control[:, :, 1] = zone[:, None] * active[None, :]
    control[:, :, 2] = zone[:, None] * phase[None, :]
    return control, zone, distance


def build_control_features(manifest_row, node_index_of, adjacency, n_steps):
    """manifest 한 행으로 통제 조건 배열을 만든다.

    비통제 시나리오이거나 통제 링크가 그래프에 없으면 전부 0 이다.
    """
    n_nodes = len(adjacency)
    empty = np.zeros((n_nodes, n_steps, len(config.CONTROL_FEATURES)), dtype=np.float32)
    if manifest_row is None or int(manifest_row.get("is_control", 0)) != 1:
        return empty
    links = str(manifest_row.get("loc_links", "") or "").split()
    seeds = [node_index_of[link] for link in links if link in node_index_of]
    if not seeds:
        return empty
    onset = int(manifest_row.get("onset_interval", -1))
    release = int(manifest_row.get("release_interval", -1))
    control, _, _ = control_features_from_links(seeds, adjacency, n_steps, onset, release)
    return control


def csv_to_matrix(csv_path, node_ids):
    """PeriodicOutput CSV 하나를 링크 x 인터벌 x 교통 특성 행렬로 바꾼다.

    분석 구간 밖의 행과 "simulation" 행은 버리고, 링크 순서는 node_ids 를 따른다.
    CSV 에 없는 링크는 0 으로 채운다.
    행렬, 인터벌 수, CSV 에 없던 링크 수를 돌려준다. 분석 구간에 행이 없으면 행렬은 None 이다.
    """
    frame = pd.read_csv(csv_path, dtype={"roadID": str}, low_memory=False)
    frame = frame[frame["roadID"] != "simulation"]
    frame = frame[(frame["intervalbegin"] >= config.ANALYSIS_BEGIN) &
                  (frame["intervalbegin"] < config.ANALYSIS_END)].copy()
    if frame.empty:
        return None, 0, 0

    duplicates = frame.duplicated(["roadID", "intervalbegin"]).sum()
    if duplicates:
        raise ValueError("%s: (roadID, intervalbegin) 중복 %d건. CSV를 확인하세요."
                         % (os.path.basename(csv_path), duplicates))

    feature_matrices = []
    present_links = None
    for column in config.FEATURES:
        table = frame.pivot(index="roadID", columns="intervalbegin", values=column).sort_index(axis=1)
        if present_links is None:
            present_links = table.index
        table = table.reindex(node_ids).fillna(0.0)
        feature_matrices.append(table.to_numpy(dtype=np.float32))

    matrix = np.stack(feature_matrices, axis=0).transpose(1, 2, 0)
    missing_links = int(len(node_ids) - len(set(node_ids) & set(present_links)))
    return matrix, matrix.shape[1], missing_links


def make_windows(matrix, input_steps, horizon_steps, control=None):
    """한 시나리오 행렬을 시간 순서대로 한 칸씩 밀며 입력·정답 윈도우로 자른다.

    control 을 주면 입력 윈도우의 교통 특성 뒤에 통제 조건 채널을 붙인다.
    정답 윈도우는 교통 특성만이다. 통제 조건은 지정한 값이라 맞힐 대상이 아니다.
    인터벌이 input_steps + horizon_steps 보다 적으면 (None, None) 을 돌려준다.
    """
    n_steps = matrix.shape[1]
    if n_steps < input_steps + horizon_steps:
        return None, None
    inputs = []
    targets = []
    for start in range(n_steps - input_steps - horizon_steps + 1):
        input_window = matrix[:, start:start + input_steps, :]
        if control is not None:
            input_window = np.concatenate(
                [input_window, control[:, start:start + input_steps, :]], axis=2)
        inputs.append(input_window)
        targets.append(matrix[:, start + input_steps:start + input_steps + horizon_steps, :])
    return np.stack(inputs), np.stack(targets)


def n_traffic_features():
    """예측 대상 교통 특성 수. 입력 채널의 앞쪽 이만큼이 교통 특성이다."""
    return len(config.FEATURES)


def compute_global_norm_stats(values):
    """전 링크 공통(특성별) 평균과 표준편차를 구한다. train 분할만 넣어야 한다.

    링크별 수준 차이가 사라져 성능이 크게 떨어지므로 config.NORMALIZATION 이
    "global" 일 때만 쓴다. 기본값 "link" 는 train/train.py 에서 링크별로 계산한다.
    """
    mean = values.mean(axis=(0, 1, 2), keepdims=True)
    std = values.std(axis=(0, 1, 2), keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_norm(values, mean, std):
    return (values - mean) / std


def denorm(values, mean, std):
    return values * std + mean


def load_all_scenarios(verbose=True):
    """scenarios 폴더의 모든 CSV 를 읽어 학습용 윈도우 배열을 만든다.

    반환값 구성은 모듈 설명을 본다. 유효한 윈도우가 없으면 None 을 돌려준다.
    """
    input_steps = config.INPUT_STEPS
    horizon_steps = config.HORIZON_STEPS
    edge_index, node_ids = load_graph()
    csv_files = sorted(glob.glob(os.path.join(config.SCENARIO_DIR, config.SCENARIO_GLOB)))
    if not csv_files:
        print("[주의] %s/%s 에 해당하는 파일이 없습니다." % (config.SCENARIO_DIR, config.SCENARIO_GLOB))
        return None

    expected_windows = config.N_INTERVALS - (input_steps + horizon_steps) + 1
    print(f"시나리오 {len(csv_files)}개 발견")
    print(f"  분석 구간 {config.ANALYSIS_BEGIN}~{config.ANALYSIS_END} "
          f"({config.ANALYSIS_BEGIN // 3600:02d}:00~{config.ANALYSIS_END // 3600:02d}:00, "
          f"{config.N_INTERVALS}인터벌), W={input_steps} H={horizon_steps} "
          f"→ 시나리오당 윈도우 {expected_windows}개 예상")
    print(f"  특성 {config.FEATURES}")

    # 통제 조건 준비
    manifest_by_scenario = {}
    adjacency = None
    node_index_of = None
    if config.USE_CONTROL_FEATURES:
        manifest_path = require_manifest()
        manifest = manifest_rows(manifest_path)
        manifest_by_scenario = {str(row["scenario_id"]): row for _, row in manifest.iterrows()}
        node_index_of = {node_id: index for index, node_id in enumerate(node_ids)}
        adjacency = build_adjacency(edge_index, len(node_ids))
        print(f"  통제 조건 {config.CONTROL_FEATURES} 사용 (manifest: {manifest_path}, "
              f"최대 {config.CONTROL_MAX_HOP}홉)")
        # 파일과 manifest 의 대조. 어긋나면 오류 없이 틀린 결과가 나온다.
        file_scenarios = {scenario_id_from_path(path) for path in csv_files}
        extra = sorted(file_scenarios - set(manifest_by_scenario))
        absent = sorted(set(manifest_by_scenario) - file_scenarios)
        print(f"  파일 {len(file_scenarios)}개 · manifest {len(manifest_by_scenario)}행")
        if extra:
            print(f"  ★ manifest 에 없는 출력 파일 {len(extra)}개: {extra[:8]}")
            print(f"    옛 번호의 시뮬 출력이 남아 있을 수 있습니다. delta 모드에서는")
            print(f"    건너뛰지만, 번호가 겹치면 다른 시나리오로 오인됩니다. 치우세요.")
        if absent:
            print(f"  ★ 출력 파일이 없는 manifest 행 {len(absent)}개: {absent[:8]}")

    # 1차: 파일을 시나리오 id 별 행렬로 읽어 둔다
    matrices = {}
    interval_counts = []
    for path in csv_files:
        matrix, n_steps, missing_links = csv_to_matrix(path, node_ids)
        if matrix is None:
            print(f"  - {os.path.basename(path)}: 분석 구간에 데이터 없음, 건너뜀")
            continue
        scenario_id = scenario_id_from_path(path)
        matrices[scenario_id] = matrix
        interval_counts.append(n_steps)
        if verbose and len(matrices) <= 3:
            note = f"  (node_ids 중 {missing_links}개 결측→0)" if missing_links else ""
            print(f"  - {os.path.basename(path)} → {scenario_id}: {n_steps}칸{note}")
    if verbose and len(matrices) > 3:
        print(f"  - … 총 {len(matrices)}개 읽음")

    # route 별 무통제 기준 시나리오
    baseline_of_route = {}
    route_of = {}
    if config.TARGET == "delta":
        if not manifest_by_scenario:
            raise SystemExit("TARGET='delta' 에는 manifest.csv 가 필요합니다.")
        for scenario_id, row in manifest_by_scenario.items():
            route_of[scenario_id] = str(row.get("route_id", "R00"))
            if int(row.get("is_control", 0)) == 0 and scenario_id in matrices:
                baseline_of_route[route_of[scenario_id]] = matrices[scenario_id]
        routes = sorted(baseline_of_route)
        print(f"  기준(무통제) 시나리오 {len(baseline_of_route)}개: "
              f"{routes[:6]}{' …' if len(baseline_of_route) > 6 else ''}")
        if not baseline_of_route:
            raise SystemExit("무통제 시나리오를 찾지 못했습니다.")

    all_inputs = []
    all_targets = []
    all_baselines = []
    all_groups = []
    scenario_names = []
    n_controlled = 0
    skipped_no_manifest = []
    pair_log = []
    for scenario_id in sorted(matrices, key=lambda name: (len(name), name)):
        row = manifest_by_scenario.get(scenario_id) if manifest_by_scenario else None
        is_control = row is not None and int(row.get("is_control", 0)) == 1

        if config.TARGET == "delta":
            if row is None:
                skipped_no_manifest.append(scenario_id)
            if not is_control:
                continue                     # 무통제 기준 자신은 변화량이 0 이라 제외
            route_id = route_of.get(scenario_id, "R00")
            baseline_matrix = baseline_of_route.get(route_id)
            if baseline_matrix is None:
                print(f"  ⚠ {scenario_id}: route {route_id} 의 무통제 시나리오 없음 → 건너뜀")
                continue
            matrix = matrices[scenario_id] - baseline_matrix     # 통제가 만든 변화량
            # 무통제 짝은 manifest 의 route_id 로 정해진다. manifest 가 실제 파일과
            # 어긋나면 여기서 조용히 틀린 기준선을 뺀다.
            pair_log.append((scenario_id, route_id, str(row.get("corr_id", "")),
                             row.get("onset_interval", ""),
                             row.get("release_interval", "")))
        else:
            matrix = matrices[scenario_id]

        n_steps = matrix.shape[1]
        control = None
        if adjacency is not None:
            if row is None:
                print(f"  ⚠ {scenario_id}: manifest 에 없음 → 통제 조건 0 으로 처리")
            control = build_control_features(row, node_index_of, adjacency, n_steps)
            if control[:, :, 1].max() > 0:
                n_controlled += 1
        input_windows, target_windows = make_windows(matrix, input_steps, horizon_steps, control)
        # 변화율 계산을 위해 같은 구간의 무통제 절대값도 함께 보관한다
        if config.TARGET == "delta":
            _, baseline_windows = make_windows(baseline_matrix, input_steps, horizon_steps)
        elif target_windows is not None:
            baseline_windows = np.zeros_like(target_windows)
        else:
            baseline_windows = None
        if input_windows is None:
            print(f"  - {scenario_id}: 시간칸 {n_steps} < {input_steps + horizon_steps}, 건너뜀")
            continue
        group = len(scenario_names)
        all_inputs.append(input_windows)
        all_targets.append(target_windows)
        all_baselines.append(baseline_windows)
        all_groups.append(np.full(input_windows.shape[0], group, dtype=np.int64))
        scenario_names.append(scenario_id)

    if not all_inputs:
        print("[주의] 유효한 윈도우가 없습니다.")
        return None

    target_note = "  (같은 route 무통제 대비 차분)" if config.TARGET == "delta" else "  (절대값)"
    print(f"  예측 대상: {config.TARGET}" + target_note)
    if skipped_no_manifest:
        print(f"  ★ manifest 에 없어 제외한 파일 {len(skipped_no_manifest)}개: "
              f"{skipped_no_manifest[:8]}")
    # C37 은 실측 대조의 유일한 근거이므로 무통제 짝과 개시 시각을 눈으로 확인한다
    c37_pairs = [pair for pair in pair_log if pair[2] == "C37"]
    if c37_pairs:
        print(f"  C37 짝 확인 (route → 무통제 시나리오)")
        for scenario_id, route_id, _, onset, release in c37_pairs:
            print(f"    {scenario_id:14s} route {route_id}  onset {onset}  release {release}")
    if len(set(interval_counts)) != 1:
        print(f"  ⚠ 시나리오마다 인터벌 수가 다릅니다: {sorted(set(interval_counts))}")
        print("     국면 라벨과 지평선 평가가 어긋납니다. CSV 시간 범위를 확인하세요.")
    elif interval_counts[0] != config.N_INTERVALS:
        print(f"  ⚠ 인터벌이 {interval_counts[0]}개로 예상({config.N_INTERVALS})과 다릅니다.")

    inputs = np.concatenate(all_inputs, axis=0)
    baselines = np.concatenate(all_baselines, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    del all_inputs, all_targets, all_baselines, all_groups

    gigabytes = (inputs.nbytes + targets.nbytes + baselines.nbytes) / 1e9
    print(f"\n최종 배치: 입력 {inputs.shape}, 정답 {targets.shape}  ({gigabytes:.2f} GB)")
    print(f"  노드 {inputs.shape[1]}, 입력 특성 {inputs.shape[3]}개 "
          f"(교통 {len(config.FEATURES)} + 통제 {inputs.shape[3] - len(config.FEATURES)}), "
          f"출력 특성 {targets.shape[3]}개, {input_steps}칸 → {horizon_steps}칸")
    print(f"  총 {inputs.shape[0]}샘플, 시나리오 {len(scenario_names)}개 "
          f"(통제 활성 {n_controlled}개)")
    print(f"  시나리오 id 예: {scenario_names[:3]} … {scenario_names[-1]}")
    print("  (이 id 로 manifest.csv 의 scenario_id 를 조회합니다. 형식이 다르면 "
          "구간 분할·국면 분해가 동작하지 않습니다.)")
    return edge_index, node_ids, inputs, targets, groups, scenario_names, baselines


def main():
    """전처리만 실행해 배열 크기, 전역 통계, manifest 매칭 결과를 출력한다."""
    result = load_all_scenarios()
    if result is None:
        return
    _, _, inputs, _, _, scenario_names, _ = result
    mean, std = compute_global_norm_stats(inputs)
    print("\n특성별 정규화 통계(전역):")
    for index, name in enumerate(config.FEATURES):
        print(f"  {name:16s} mean={mean[0, 0, 0, index]:10.3f}  std={std[0, 0, 0, index]:10.3f}")

    manifest = pd.read_csv(config.MANIFEST_PATH)
    manifest_ids = set(manifest.scenario_id.astype(str))
    matched = len(set(scenario_names) & manifest_ids)
    print(f"\nmanifest 대조: {matched}/{len(scenario_names)}개 매칭 ({config.MANIFEST_PATH})")
    if matched < len(scenario_names):
        unmatched = sorted(set(scenario_names) - manifest_ids)[:5]
        print(f"  ⚠ 매칭 실패 예: {unmatched}")


if __name__ == "__main__":
    main()
