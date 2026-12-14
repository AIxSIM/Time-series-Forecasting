# -*- coding: utf-8 -*-
"""
실제 사건 시나리오 결과 분석.

실제 사건을 재현한 통제 시나리오 1개를 무통제 시나리오(Scenario_0)와 비교해
통제가 만든 변화를 세 관점에서 정리한다.
  1) 통제 링크 자체의 반응
  2) 네트워크 안 VDS 지점(33개)의 변화. 실측과 대조할 지점이다.
  3) 통제 지점으로부터 거리별 증가·감소 분해
런 1개당 1회 실행하며, --tag 로 출력 파일을 구분한다. 대체 시나리오(통제 엣지를
바꾼 런)도 --edges 와 --tag 만 바꿔 같은 방식으로 한 번 더 돌린다.

입력
  --control  : 통제 시나리오의 PeriodicOutput CSV
  --baseline : 무통제 시나리오의 PeriodicOutput CSV. 링크 색인도 이 파일 순서로 만든다.
  --net      : SUMO 형식 net.xml. 링크 형상 좌표를 읽는다.
  --edges    : 통제한 엣지 id 목록 (공백 구분 문자열)
  --vds      : VDS 좌표표. in_net 이 1 인 지점만 쓴다. 파일이 없으면 VDS 분석을 건너뛴다.

처리 순서
  1. 두 PeriodicOutput 을 같은 링크 색인으로 읽어 통제 - 무통제 차분을 만든다.
     사전 검증으로 전 인터벌 차분이 0 인 링크 수를 출력한다.
  2. 통제 링크마다 인터벌별 무통제·통제 값(통행량·속도·대기열)을 기록하고,
     07:00~10:00 통행량 합의 변화율을 출력한다.
  3. net.xml 에서 링크 형상을 읽어 링크 중심좌표를 구하고, 각 링크 중심에서
     통제 엣지 선분까지의 최단거리를 구한다.
  4. 통제 링크와 거리 구간별로 07:00~10:00 VehPassed 차분의 증가·감소·순변화 총량과
     기저 대비 비율을 집계한다.
  5. VDS 지점마다 인터벌별 값과 07:00~10:00 요약(통행량 합, 평균 속도,
     대기열 합의 변화율)을 기록하고 통제 지점에서 가까운 순으로 정렬한다.
  6. 거리별 분해와 가까운 VDS 12개의 변화를 콘솔에 출력한다.

출력 (--outdir, 파일명 앞에 --tag 가 붙는다)
  <tag>_ctl_links.csv   : 통제 링크의 인터벌별 무통제·통제 값
  <tag>_bins.csv        : 거리 구간별 증가·감소·순변화 집계
  <tag>_vds.csv         : VDS 지점의 인터벌별 무통제·통제 값
  <tag>_vds_summary.csv : VDS 지점별 07:00~10:00 변화율 요약
"""

import argparse
import csv
import io
import os
import xml.etree.ElementTree as ET

import numpy as np

import config
from common.file_io import build_link_index, read_periodic

SIMULATION_BEGIN, INTERVAL_SECONDS, SIMULATION_INTERVALS, TRAIN_INTERVALS = 25200, 600, 24, 18
DISTANCE_BINS = [0, 300, 600, 1000, 1500, 2500, float("inf")]
DISTANCE_BIN_LABELS = ["0~0.3km", "0.3~0.6km", "0.6~1.0km", "1.0~1.5km", "1.5~2.5km", "2.5km+"]


def parse_net_shapes(path, wanted):
    """net.xml 에서 wanted 에 든 edge 의 형상 좌표를 읽는다.

    edge 에 shape 속성이 없으면 shape 가 있는 첫 lane 의 것을 쓴다. 좌표에서 location 의
    netOffset 을 빼 UTM 좌표로 되돌린다. edge id 에서 형상 점 배열로 가는 사전을 돌려준다.
    """
    shapes = {}
    offset_x = offset_y = 0.0
    for _, element in ET.iterparse(path, events=("end",)):
        tag = element.tag.split("}")[-1]
        if tag == "location":
            net_offset = element.get("netOffset", "0,0").split(",")
            offset_x, offset_y = float(net_offset[0]), float(net_offset[1])
        elif tag == "edge":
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
        else:
            continue          # lane 은 clear 하지 않음 (속성 소실 방지)
        element.clear()
    return shapes


def points_to_segments_distance(points, segments):
    """각 점에서 모든 선분까지의 최단거리를 돌려준다.

    points 는 점 좌표 배열, segments 는 행마다 선분 양 끝점 [ax, ay, bx, by] 를 담은 배열이다.
    선분이 없으면 모두 inf 다. 메모리를 억제하려고 선분을 덩어리로 나눠 계산한다.
    """
    if len(segments) == 0:
        return np.full(len(points), np.inf)
    seg_start, seg_end = segments[:, :2], segments[:, 2:]
    seg_vector = seg_end - seg_start
    seg_length_sq = (seg_vector * seg_vector).sum(1)
    seg_length_sq[seg_length_sq == 0] = 1e-12
    min_distance = np.full(len(points), np.inf)
    chunk_size = max(1, int(2e7 // max(1, len(points))))
    for chunk_start in range(0, len(segments), chunk_size):
        chunk_end = min(len(segments), chunk_start + chunk_size)
        to_point = points[:, None, :] - seg_start[None, chunk_start:chunk_end, :]
        ratio = np.clip((to_point * seg_vector[None, chunk_start:chunk_end, :]).sum(2)
                        / seg_length_sq[None, chunk_start:chunk_end], 0.0, 1.0)
        projection = (seg_start[None, chunk_start:chunk_end, :]
                      + ratio[:, :, None] * seg_vector[None, chunk_start:chunk_end, :])
        min_distance = np.minimum(min_distance,
                                  np.sqrt(((points[:, None, :] - projection) ** 2).sum(2)).min(1))
    return min_distance


def percent(numerator, denominator):
    """numerator / denominator 를 백분율로 돌려준다. denominator 가 0 이하면 nan 이다."""
    return numerator / denominator * 100 if denominator > 0 else float("nan")


def main():
    """인자를 읽고 통제 링크, 거리 구간, VDS 지점별 변화를 계산해 CSV 로 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--net", required=True)
    parser.add_argument("--edges", required=True)
    parser.add_argument("--vds", default=config.data_path("vds_coords.csv"))
    parser.add_argument("--tag", default="RUN")
    parser.add_argument("--outdir", default=config.output_path("real_out"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    control_edges = args.edges.split()

    link_index, link_ids = build_link_index(args.baseline)
    n_links = len(link_index)
    print(f"[1] 링크 {n_links}개 / 통제 지정 엣지 {len(control_edges)}개")
    missing_edges = [edge_id for edge_id in control_edges if edge_id not in link_index]
    if missing_edges:
        print(f"    PeriodicOutput 미보고 통제 엣지 {len(missing_edges)}개: "
              f"{' '.join(missing_edges)}")

    baseline = read_periodic(args.baseline, link_index)
    control = read_periodic(args.control, link_index)
    delta = control - baseline
    print(f"[1] 적재 완료. 사전 검증 — 전 인터벌 차분이 0인 링크 "
          f"{int((np.abs(delta).sum(axis=(1, 2)) == 0).sum())} / {n_links}")

    train_window = slice(0, TRAIN_INTERVALS)      # 07:00~10:00

    # ── 1. 통제 링크
    control_link_rows = []
    for edge_id in control_edges:
        if edge_id not in link_index:
            continue
        i = link_index[edge_id]
        for interval in range(SIMULATION_INTERVALS):
            control_link_rows.append({
                "tag": args.tag, "edge_id": edge_id, "interval": interval,
                "time": (f"{(SIMULATION_BEGIN + interval * INTERVAL_SECONDS) // 3600:02d}:"
                         f"{((SIMULATION_BEGIN + interval * INTERVAL_SECONDS) % 3600) // 60:02d}"),
                "base_veh": f"{baseline[i, interval, 0]:.2f}", "ctl_veh": f"{control[i, interval, 0]:.2f}",
                "base_spd": f"{baseline[i, interval, 1]:.2f}", "ctl_spd": f"{control[i, interval, 1]:.2f}",
                "base_q": f"{baseline[i, interval, 2]:.2f}", "ctl_q": f"{control[i, interval, 2]:.2f}"})
    control_row_indices = [link_index[edge_id] for edge_id in control_edges if edge_id in link_index]
    baseline_total = (float(baseline[control_row_indices, train_window, 0].sum())
                      if control_row_indices else 0.0)
    control_total = (float(control[control_row_indices, train_window, 0].sum())
                     if control_row_indices else 0.0)
    print(f"\n[2] 통제 링크 07:00~10:00  기준 {baseline_total:,.0f} → 통제 {control_total:,.0f} 대  "
          f"({percent(control_total - baseline_total, baseline_total):+.1f}%)")

    # ── 2. 거리
    wanted_links = set(link_ids) | set(control_edges)
    print("\n[3] net.xml 파싱 ...")
    shapes = parse_net_shapes(args.net, wanted_links)
    centroids = np.full((n_links, 2), np.nan)
    for link_id, i in link_index.items():
        shape = shapes.get(link_id)
        if shape is not None:
            centroids[i] = shape.mean(axis=0)
    has_xy = ~np.isnan(centroids[:, 0])
    segments = []
    for edge_id in control_edges:
        shape = shapes.get(edge_id)
        if shape is not None and len(shape) >= 2:
            segments.append(np.hstack([shape[:-1], shape[1:]]))
    segments = np.vstack(segments) if segments else np.zeros((0, 4))
    distance = np.full(n_links, np.inf)
    if len(segments):
        distance[has_xy] = points_to_segments_distance(centroids[has_xy], segments)
    print(f"[3] 좌표 {int(has_xy.sum())} / {n_links},  통제 선분 {len(segments)}개")

    # ── 3. 거리 구간
    is_control = np.zeros(n_links, dtype=bool)
    for edge_id in control_edges:
        if edge_id in link_index:
            is_control[link_index[edge_id]] = True
    link_delta_veh = delta[:, train_window, 0].sum(axis=1)
    link_baseline_veh = baseline[:, train_window, 0].sum(axis=1)
    bin_rows = []
    groups = [("ctl", is_control)] + [
        (DISTANCE_BIN_LABELS[i],
         (~is_control) & has_xy & (distance >= DISTANCE_BINS[i]) & (distance < DISTANCE_BINS[i + 1]))
        for i in range(len(DISTANCE_BINS) - 1)]
    for label, mask in groups:
        if not mask.any():
            continue
        delta_masked, baseline_masked = link_delta_veh[mask], link_baseline_veh[mask]
        bin_rows.append({
            "tag": args.tag, "bin": label, "n_links": int(mask.sum()),
            "base_veh": f"{baseline_masked.sum():.0f}",
            "sum_pos": f"{delta_masked[delta_masked > 0].sum():.1f}",
            "sum_neg": f"{delta_masked[delta_masked < 0].sum():.1f}",
            "net": f"{delta_masked.sum():.1f}",
            "pct_net": f"{percent(delta_masked.sum(), baseline_masked.sum()):.3f}",
            "pct_pos": f"{percent(delta_masked[delta_masked > 0].sum(), baseline_masked.sum()):.3f}",
            "pct_neg": f"{percent(delta_masked[delta_masked < 0].sum(), baseline_masked.sum()):.3f}"})

    # ── 4. VDS
    vds_rows, vds_summary = [], []
    if os.path.exists(args.vds):
        with io.open(args.vds, encoding="utf-8-sig") as handle:
            vds_table = [row for row in csv.DictReader(handle)
                         if row.get("vds_id") and row["in_net"] == "1"]
        for row in vds_table:
            edge_id = row["edge_id"].strip()
            if edge_id not in link_index:
                continue
            i = link_index[edge_id]
            distance_m = float(distance[i]) if np.isfinite(distance[i]) else float("nan")
            for interval in range(SIMULATION_INTERVALS):
                vds_rows.append({
                    "tag": args.tag, "vds_id": row["vds_id"], "edge_id": edge_id,
                    "dist_m": f"{distance_m:.0f}", "interval": interval,
                    "time": (f"{(SIMULATION_BEGIN + interval * INTERVAL_SECONDS) // 3600:02d}:"
                             f"{((SIMULATION_BEGIN + interval * INTERVAL_SECONDS) % 3600) // 60:02d}"),
                    "base_veh": f"{baseline[i, interval, 0]:.2f}", "ctl_veh": f"{control[i, interval, 0]:.2f}",
                    "base_spd": f"{baseline[i, interval, 1]:.2f}", "ctl_spd": f"{control[i, interval, 1]:.2f}",
                    "base_q": f"{baseline[i, interval, 2]:.2f}", "ctl_q": f"{control[i, interval, 2]:.2f}"})
            base_veh_sum, ctl_veh_sum = (float(baseline[i, train_window, 0].sum()),
                                         float(control[i, train_window, 0].sum()))
            base_speed_mean, ctl_speed_mean = (float(baseline[i, train_window, 1].mean()),
                                               float(control[i, train_window, 1].mean()))
            base_queue_sum, ctl_queue_sum = (float(baseline[i, train_window, 2].sum()),
                                             float(control[i, train_window, 2].sum()))
            vds_summary.append({
                "tag": args.tag, "vds_id": row["vds_id"], "gu": row["gu"], "edge_id": edge_id,
                "dist_m": f"{distance_m:.0f}", "on_corridor": row["on_corridor"],
                "base_veh": f"{base_veh_sum:.1f}", "ctl_veh": f"{ctl_veh_sum:.1f}",
                "veh_pct": f"{percent(ctl_veh_sum - base_veh_sum, base_veh_sum):.2f}",
                "base_spd": f"{base_speed_mean:.2f}", "ctl_spd": f"{ctl_speed_mean:.2f}",
                "spd_pct": f"{percent(ctl_speed_mean - base_speed_mean, base_speed_mean):.2f}",
                "base_q": f"{base_queue_sum:.1f}", "ctl_q": f"{ctl_queue_sum:.1f}",
                "q_pct": f"{percent(ctl_queue_sum - base_queue_sum, base_queue_sum):.2f}"})
        vds_summary.sort(key=lambda row: float(row["dist_m"]))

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

    print(f"\n[4] 저장 → {args.outdir}")
    write_csv(f"{args.tag}_ctl_links.csv", control_link_rows)
    write_csv(f"{args.tag}_bins.csv", bin_rows)
    write_csv(f"{args.tag}_vds.csv", vds_rows)
    write_csv(f"{args.tag}_vds_summary.csv", vds_summary)

    print(f"\n  ── 거리별 분해 ({args.tag}, 07:00~10:00) ──")
    print(f"    {'구간':10s} {'링크수':>6s} {'기준통행량':>11s} "
          f"{'순%':>8s} {'증가%':>8s} {'감소%':>8s}")
    for row in bin_rows:
        print(f"    {row['bin']:10s} {row['n_links']:6d} {float(row['base_veh']):11,.0f} "
              f"{float(row['pct_net']):8.3f} {float(row['pct_pos']):8.3f} {float(row['pct_neg']):8.3f}")

    if vds_summary:
        print(f"\n  ── VDS 지점 변화 ({args.tag}, 가까운 순 12개) ──")
        print(f"    {'VDS':11s} {'거리m':>7s} {'기준통행량':>10s} "
              f"{'통행량%':>8s} {'속도%':>8s} {'대기열%':>9s}")
        for row in vds_summary[:12]:
            print(f"    {row['vds_id']:11s} {float(row['dist_m']):7.0f} {float(row['base_veh']):10,.0f} "
                  f"{float(row['veh_pct']):8.2f} {float(row['spd_pct']):8.2f} {float(row['q_pct']):9.2f}")


if __name__ == "__main__":
    main()