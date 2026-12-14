# -*- coding: utf-8 -*-
"""
SALT 이벤트 모델 진단 (2차): 1차 결론의 확증 측정.

배경
  1차(analysis/salt_1st.py)에서 얻은 결론
    - 감소는 구간이 결정하는 구조적 현상이다
      (상위 30 링크 자카드: 같은 구간 0.54 / 다른 구간 0.00).
    - 증가는 구간과 무관한 전역 재배정 잡음이다 (0.044 / 0.053).
  다만 자카드는 상위 30 링크 집합 기준이라, 증가 분포가 평평하면 불안정할 수 있다.
  이 스크립트는 상위 N 절단 없이 전체 링크로 같은 결론이 나오는지 확인하고,
  인수인계 문서의 감쇠 곡선(모든 거리대에서 음수)을 증가·감소 성분으로 나눈다.

입력
  --dir       : 시나리오별 PeriodicOutput CSV 가 있는 폴더.
  --net       : SUMO 형식 net.xml. 링크 형상 좌표를 읽는다.
  --manifest  : 시나리오 목록. 통제 여부, route_id, 통제 구간(corr_id), 방향,
                규모 등급, 개시 인터벌, 지속 시간(duration_s), train/val 구분을 읽는다.
                옛 시나리오 번호 체계를 쓰므로 DATA_ROOT 의 manifest.csv 가 기본값이다.
  --corridors : 구간별 통제 링크 목록 (links_one = 단방향, links_both = 양방향).
  --limit     : 0 이 아니면 앞에서부터 그 개수의 통제 시나리오만 처리한다.

처리 순서
  1. net.xml 에서 링크 형상을 읽어 netOffset 을 보정한 좌표로 바꾸고,
     링크마다 형상 점들의 평균을 중심좌표로 쓴다.
  2. 구간마다 단방향 통제 링크의 형상을 선분으로 나누고, 모든 링크 중심에서
     그 선분까지의 최단거리를 구한다 (역방향 링크는 기하가 같으므로 단방향만 쓴다).
  3. 무통제 시나리오(약 90개)는 VehPassed 만 메모리에 올린다 (약 71 MB).
  4. 통제 시나리오(약 216개)를 하나씩 읽어 같은 route 무통제와의 VehPassed 차분을
     활성 국면(개시 ~ 개시 + 지속 시간, 최대 10:00)에 걸쳐 링크별로 합산한다.
     이 링크별 합 벡터만 보관한다 (216 x 8,225 x 4B 약 7 MB).
     동시에 통제 링크와 거리 구간별로 증가·감소·순변화 총량과 기저 대비 비율을 집계한다 (F).
  5. E. 시나리오간 상관
     링크별 차분 벡터 전체(8,225개 링크)로 모든 시나리오 쌍의 상관을 구한다.
     전체 / 증가 성분(양수만) / 감소 성분(음수만)을 각각 계산한다.
  6. 콘솔에 같은·다른 구간, 같은·다른 시간창으로 나눈 상관 중위값과
     대 등급 시나리오의 거리별 변화율 중위값을 출력한다.

출력 (--outdir)
  E_pair_correlation.csv : 통제 시나리오 쌍별 차분 벡터 상관
  F_distance_bins.csv    : 시나리오 x 거리 구간별 증가·감소·순변화 집계
"""

import argparse
import csv
import io
import itertools
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas 필요:  pip install pandas")

import config
from common.file_io import build_link_index, find_scenario_files


SIMULATION_BEGIN, INTERVAL_SECONDS, SIMULATION_INTERVALS, TRAIN_INTERVALS = 25200, 600, 24, 18
DISTANCE_BINS = [0, 300, 600, 1000, 1500, 2500, float("inf")]
DISTANCE_BIN_LABELS = ["0~0.3km", "0.3~0.6km", "0.6~1.0km", "1.0~1.5km", "1.5~2.5km", "2.5km+"]


# ─────────────────────────────────────────────────────────────
def load_manifest(path):
    """manifest CSV 를 읽어 시나리오 행 목록을 돌려준다.

    scenario_id 가 빈 행은 버린다. 각 행에 시나리오 번호(num)를 더하고,
    is_control 은 bool, onset_interval·duration_s 는 정수로 바꾼다.
    해제 인터벌(rel)은 개시 + 지속 시간이며 학습 구간 끝(10:00)을 넘지 않는다.
    지속 시간이 -1 이면 학습 구간 끝으로 둔다.
    """
    with io.open(path, encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("scenario_id")]
    for row in rows:
        row["num"] = int(row["scenario_id"].split("_")[1])
        row["is_control"] = row["is_control"] == "1"
        row["onset_interval"] = int(row["onset_interval"])
        row["duration_s"] = int(row["duration_s"])
        onset = row["onset_interval"]
        row["rel"] = TRAIN_INTERVALS if row["duration_s"] == -1 else min(
            TRAIN_INTERVALS, onset + row["duration_s"] // INTERVAL_SECONDS)
    return rows


def read_veh_passed(path, link_index):
    """PeriodicOutput CSV 에서 VehPassed 만 링크 x 인터벌 float32 배열로 읽는다.

    메모리 절약용이다. link_index 에 없는 링크와 07:00~11:00 밖의 행은 버리고,
    값이 없는 칸은 0 으로 둔다.
    """
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID", "VehPassed"],
                        dtype={"roadID": str}, engine="c", on_bad_lines="skip")
    frame = frame[frame["roadID"] != "simulation"]
    values = np.zeros((len(link_index), SIMULATION_INTERVALS), dtype=np.float32)
    interval_indices = ((frame["intervalbegin"].to_numpy() - SIMULATION_BEGIN)
                        // INTERVAL_SECONDS).astype(np.int32)
    row_of_link = frame["roadID"].map(link_index)
    valid = ((interval_indices >= 0) & (interval_indices < SIMULATION_INTERVALS)
             & row_of_link.notna().to_numpy())
    row_indices = row_of_link.fillna(0).to_numpy().astype(np.int32)
    veh_passed = np.nan_to_num(frame["VehPassed"].to_numpy(dtype=np.float32), nan=0.0)
    values[row_indices[valid], interval_indices[valid]] = veh_passed[valid]
    return values


# ─────────────────────────────────────────────────────────────
def parse_net_shapes(net_path, wanted):
    """net.xml 에서 wanted 에 든 edge 의 형상 좌표를 읽는다.

    edge 에 shape 속성이 없으면 shape 가 있는 첫 lane 의 것을 쓴다. 좌표에서 location 의
    netOffset 을 빼 UTM 좌표로 되돌린다. edge id 에서 형상 점 배열로 가는 사전을 돌려준다.
    """
    shapes = {}
    offset_x = offset_y = 0.0
    element_events = ET.iterparse(net_path, events=("end",))
    for _, element in element_events:
        tag = element.tag.split("}")[-1]
        if tag == "location":
            net_offset = element.get("netOffset", "0,0").split(",")
            offset_x, offset_y = float(net_offset[0]), float(net_offset[1])
            print("    [좌표계] " + "  ".join(f"{attr_name}={attr_value}"
                                                 for attr_name, attr_value in element.attrib.items()))
            element.clear()
            continue
        if tag != "edge":
            continue
        edge_id = element.get("id")
        if edge_id in wanted:
            shape_text = element.get("shape")
            if not shape_text:
                for child in element:
                    if child.tag.split("}")[-1] == "lane" and child.get("shape"):
                        shape_text = child.get("shape")
                        break
            if shape_text:
                points = [(float(point_text.split(",")[0]) - offset_x,
                           float(point_text.split(",")[1]) - offset_y)
                          for point_text in shape_text.split() if len(point_text.split(",")) >= 2]
                if points:
                    shapes[edge_id] = np.array(points, dtype=np.float64)
        element.clear()
    return shapes


def points_to_segments_distance(points, segments):
    """각 점에서 모든 선분까지의 최단거리를 돌려준다.

    points 는 점 좌표 배열, segments 는 행마다 선분 양 끝점 [ax, ay, bx, by] 를 담은 배열이다.
    선분이 없으면 모두 inf 다. 메모리를 억제하려고 선분을 덩어리로 나눠 계산한다.
    """
    if len(segments) == 0:
        return np.full(len(points), np.inf)
    seg_start = segments[:, :2]
    seg_end = segments[:, 2:]
    seg_vector = seg_end - seg_start
    seg_length_sq = (seg_vector * seg_vector).sum(1)
    seg_length_sq[seg_length_sq == 0] = 1e-12
    min_distance = np.full(len(points), np.inf)
    # 선분을 덩어리로 나눠 메모리 억제
    chunk_size = max(1, int(2e7 // max(1, len(points))))
    for chunk_start in range(0, len(segments), chunk_size):
        chunk_end = min(len(segments), chunk_start + chunk_size)
        to_point = points[:, None, :] - seg_start[None, chunk_start:chunk_end, :]
        ratio = ((to_point * seg_vector[None, chunk_start:chunk_end, :]).sum(2)
                 / seg_length_sq[None, chunk_start:chunk_end])
        ratio = np.clip(ratio, 0.0, 1.0)
        projection = (seg_start[None, chunk_start:chunk_end, :]
                      + ratio[:, :, None] * seg_vector[None, chunk_start:chunk_end, :])
        distance = np.sqrt(((points[:, None, :] - projection) ** 2).sum(2))
        min_distance = np.minimum(min_distance, distance.min(1))
    return min_distance


# ─────────────────────────────────────────────────────────────
def main():
    """인자를 읽고 시나리오간 상관과 거리별 분해를 계산해 결과 CSV 를 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--net", required=True)
    parser.add_argument("--manifest", default=config.data_path("manifest.csv"))
    parser.add_argument("--corridors", default=config.data_path("corridors.csv"))
    parser.add_argument("--outdir", default=config.output_path("analysis_out2"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start_time = time.time()

    scenario_files = find_scenario_files(args.dir)
    manifest = load_manifest(args.manifest)
    baseline_of_route = {row["route_id"]: row["num"]
                         for row in manifest if not row["is_control"]}
    control_rows = [row for row in manifest if row["is_control"]]
    if args.limit:
        control_rows = control_rows[: args.limit]

    link_index, link_ids = build_link_index(scenario_files[min(scenario_files)])
    n_links = len(link_index)
    print(f"[준비] 파일 {len(scenario_files)}개 / 링크 {n_links}개 / 통제 {len(control_rows)}개")

    with io.open(args.corridors, encoding="utf-8-sig") as handle:
        corridors = {row["corr_id"]: row for row in csv.DictReader(handle) if row.get("corr_id")}

    # ── 좌표
    print("\n[1] net.xml 파싱 ...")
    shapes = parse_net_shapes(args.net, set(link_index))
    print(f"[1] 좌표 확보 {len(shapes)} / {n_links}")

    centroids = np.full((n_links, 2), np.nan)
    for link_id, i in link_index.items():
        shape = shapes.get(link_id)
        if shape is not None:
            centroids[i] = shape.mean(axis=0)
    has_xy = ~np.isnan(centroids[:, 0])
    print(f"[1] 중심좌표 보유 링크 {int(has_xy.sum())}개")

    # 구간별 거리 (단방향 링크 기하 사용, 역방향은 동일)
    print("\n[2] 구간별 링크 거리 산출 ...")
    distance_of_corridor = {}
    for corridor_id, corridor in corridors.items():
        segments = []
        for corridor_link in corridor["links_one"].split():
            shape = shapes.get(corridor_link)
            if shape is not None and len(shape) >= 2:
                segments.append(np.hstack([shape[:-1], shape[1:]]))
        segments = np.vstack(segments) if segments else np.zeros((0, 4))
        distance = np.full(n_links, np.inf)
        if len(segments):
            distance[has_xy] = points_to_segments_distance(centroids[has_xy], segments)
        distance_of_corridor[corridor_id] = distance
    print(f"[2] 완료 ({time.time()-start_time:.0f}s)")

    # ── 무통제 적재
    baseline_numbers = sorted(set(baseline_of_route.values()))
    print(f"\n[3] 무통제 {len(baseline_numbers)}개 적재 ...")
    baselines = {}
    for k, scenario_number in enumerate(baseline_numbers):
        if scenario_number in scenario_files:
            baselines[scenario_number] = read_veh_passed(scenario_files[scenario_number], link_index)
        if (k + 1) % 20 == 0:
            print(f"    {k+1}/{len(baseline_numbers)} ({time.time()-start_time:.0f}s)")
    print(f"[3] 메모리 {sum(value.nbytes for value in baselines.values())/1e6:.0f} MB")

    # ── 통제 스트리밍
    print(f"\n[4] 통제 {len(control_rows)}개 처리 ...")
    delta_vectors, scenario_meta = [], []
    bin_rows = []
    for k, row in enumerate(control_rows):
        baseline_number = baseline_of_route.get(row["route_id"])
        if row["num"] not in scenario_files or baseline_number not in baselines:
            continue
        current = read_veh_passed(scenario_files[row["num"]], link_index)
        onset, release = max(0, row["onset_interval"]), row["rel"]
        if release <= onset:
            release = TRAIN_INTERVALS
        delta = (current[:, onset:release]
                 - baselines[baseline_number][:, onset:release]).sum(axis=1)
        baseline_sum = baselines[baseline_number][:, onset:release].sum(axis=1)

        delta_vectors.append(delta.astype(np.float32))
        scenario_meta.append({"scenario_id": row["scenario_id"], "corr_id": row["corr_id"],
                              "direction": row["direction"], "size_class": row["size_class"],
                              "split": row["split_location"], "win": (onset, release)})

        # 거리 구간 집계
        scenario_distance = distance_of_corridor[row["corr_id"]]
        control_link_rows = {link_index[corridor_link]
                             for corridor_link in corridors[row["corr_id"]]["links_both"].split()
                             if corridor_link in link_index}
        is_control = np.zeros(n_links, dtype=bool)
        if control_link_rows:
            is_control[list(control_link_rows)] = True

        groups = [("ctl", is_control)]
        for bin_index in range(len(DISTANCE_BINS) - 1):
            mask = ((~is_control) & has_xy
                    & (scenario_distance >= DISTANCE_BINS[bin_index])
                    & (scenario_distance < DISTANCE_BINS[bin_index + 1]))
            groups.append((DISTANCE_BIN_LABELS[bin_index], mask))

        for label, mask in groups:
            if not mask.any():
                continue
            delta_masked, baseline_masked = delta[mask], baseline_sum[mask]
            bin_rows.append({
                "scenario_id": row["scenario_id"], "corr_id": row["corr_id"],
                "direction": row["direction"], "size_class": row["size_class"],
                "n_active_int": release - onset, "bin": label, "n_links": int(mask.sum()),
                "base_veh": f"{baseline_masked.sum():.0f}",
                "sum_pos": f"{delta_masked[delta_masked > 0].sum():.1f}",
                "sum_neg": f"{delta_masked[delta_masked < 0].sum():.1f}",
                "net": f"{delta_masked.sum():.1f}",
                "pct_net": f"{delta_masked.sum()/baseline_masked.sum()*100 if baseline_masked.sum() > 0 else float('nan'):.3f}",
                "pct_pos": f"{delta_masked[delta_masked > 0].sum()/baseline_masked.sum()*100 if baseline_masked.sum() > 0 else float('nan'):.3f}",
                "pct_neg": f"{delta_masked[delta_masked < 0].sum()/baseline_masked.sum()*100 if baseline_masked.sum() > 0 else float('nan'):.3f}",
            })

        if (k + 1) % 30 == 0:
            print(f"    {k+1}/{len(control_rows)} ({time.time()-start_time:.0f}s)")

    delta_matrix = np.vstack(delta_vectors)         # 시나리오 x 링크
    n_scenarios = len(scenario_meta)
    print(f"[4] 차분 벡터 {delta_matrix.shape}  ({time.time()-start_time:.0f}s)")

    # ── E. 전체 벡터 상관
    print("\n[5] 시나리오간 상관 산출 ...")

    def correlation_matrix(matrix):
        """행마다 평균을 빼고 단위 길이로 맞춘 뒤 행 사이 상관 행렬을 돌려준다."""
        matrix = matrix - matrix.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = matrix / norms
        return normalized @ normalized.T

    corr_all = correlation_matrix(delta_matrix.astype(np.float64))
    corr_positive = correlation_matrix(np.maximum(delta_matrix, 0).astype(np.float64))
    corr_negative = correlation_matrix(np.minimum(delta_matrix, 0).astype(np.float64))

    pair_rows = []
    for i, j in itertools.combinations(range(n_scenarios), 2):
        meta_i, meta_j = scenario_meta[i], scenario_meta[j]
        same_corridor = meta_i["corr_id"] == meta_j["corr_id"]
        same_window = meta_i["win"] == meta_j["win"]
        pair_rows.append({
            "a": meta_i["scenario_id"], "b": meta_j["scenario_id"],
            "corr_a": meta_i["corr_id"], "corr_b": meta_j["corr_id"],
            "same_corridor": int(same_corridor), "same_window": int(same_window),
            "size_a": meta_i["size_class"], "size_b": meta_j["size_class"],
            "r_all": f"{corr_all[i, j]:.4f}",
            "r_pos": f"{corr_positive[i, j]:.4f}",
            "r_neg": f"{corr_negative[i, j]:.4f}",
        })

    # ── 저장
    def write_csv(file_name, rows):
        """행 사전 목록을 outdir 아래 CSV 로 저장한다. 비어 있으면 경고만 출력한다."""
        if not rows:
            print(f"    [!] {file_name} 비어 있음")
            return
        csv_path = os.path.join(args.outdir, file_name)
        with io.open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"    {file_name}  {len(rows)}행")

    print(f"\n[6] 저장 → {args.outdir}")
    write_csv("E_pair_correlation.csv", pair_rows)
    write_csv("F_distance_bins.csv", bin_rows)

    # ── 콘솔 요약
    grouped = defaultdict(lambda: defaultdict(list))
    for pair in pair_rows:
        group_key = (("같은구간" if pair["same_corridor"] else "다른구간") + " · " +
                     ("같은시간창" if pair["same_window"] else "다른시간창"))
        for column in ("r_all", "r_pos", "r_neg"):
            grouped[group_key][column].append(float(pair[column]))
    print(f"\n  ── E. 전체 링크 차분 벡터 상관 ({n_links:,}차원, 절단 없음) ──")
    print(f"    {'분류':22s} {'n':>6s} {'전체':>8s} {'증가성분':>9s} {'감소성분':>9s}")
    for group_key in ["같은구간 · 같은시간창", "같은구간 · 다른시간창",
                      "다른구간 · 같은시간창", "다른구간 · 다른시간창"]:
        if group_key not in grouped:
            continue
        group = grouped[group_key]
        print(f"    {group_key:22s} {len(group['r_all']):6d} "
              f"{np.median(group['r_all']):8.3f} {np.median(group['r_pos']):9.3f} "
              f"{np.median(group['r_neg']):9.3f}")

    print("\n  ── F. 거리별 분해 (대 등급, 순변화 %) ──")
    large_rows = [bin_row for bin_row in bin_rows if bin_row["size_class"] == "lrg"]
    print(f"    {'구간':10s} {'순%':>8s} {'증가%':>8s} {'감소%':>8s} {'링크수중위':>10s}")
    for label in ["ctl"] + DISTANCE_BIN_LABELS:
        label_rows = [bin_row for bin_row in large_rows if bin_row["bin"] == label]
        if not label_rows:
            continue
        median_of = lambda column: np.median([float(label_row[column]) for label_row in label_rows
                                              if label_row[column] not in ("nan", "")])
        print(f"    {label:10s} {median_of('pct_net'):8.3f} {median_of('pct_pos'):8.3f} "
              f"{median_of('pct_neg'):8.3f} "
              f"{np.median([label_row['n_links'] for label_row in label_rows]):10.0f}")

    print(f"\n[완료] {time.time()-start_time:.0f}초")


if __name__ == "__main__":
    main()