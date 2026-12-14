# -*- coding: utf-8 -*-
"""
새 통제 링크 목록이 학습 노드(keep) 안에 들어가는지 확인해 재학습 필요 여부를 판정한다.

배경
  학습과 추론의 build_zone_subset 은 manifest 의 통제 시나리오 loc_links 를 씨앗으로
  삼아 그래프에서 ZONE_HOP(=3) 홉 안의 링크만 학습 노드(keep)로 남긴다.
  학습 당시 C37 씨앗은 3개 링크(892 m) 였으므로, 6,107 m 로 늘어난 새 통제의
  바깥쪽 링크는 keep 밖일 수 있다. keep 밖 링크는 ctl_zone 이 0 이 되어
  모델이 통제를 보지 못한다.

  시뮬레이션은 해당 링크를 정상적으로 막으므로 문제는 모델 입력 쪽에만 있다.
  그래서 시뮬을 돌리기 전에 그래프만으로 먼저 확인하는 것이 싸다 (수 초).

입력
  --links      새 통제 링크. CSV(edge_id 열, length_m 열이 있으면 연장도 사용),
               텍스트 파일, 또는 공백·쉼표로 구분한 링크 id 문자열
  --manifest   학습에 쓴 시나리오 목록 (기본 config.MANIFEST_PATH)
  --node-ids   그래프 노드 순서 (기본 config.NODE_IDS_PATH)
  --edge-index 링크 연결 그래프 (기본 config.EDGE_INDEX_PATH)
  --norm-mean  학습이 저장한 링크별 정규화 평균 (기본 config.NORM_MEAN_PATH).
               행 수가 keep 크기와 같아야 manifest 가 학습 당시와 같다고 볼 수 있다.

계산 순서
  1. 그래프를 무향으로 읽고 새 통제 링크 중 node_ids 에 없는 것을 알린다.
  2. manifest 의 통제 시나리오(rep_index 0) loc_links 를 씨앗으로 --hop 홉까지
     넓혀 keep 을 재구성하고, norm_mean.npy 행 수와 맞는지 확인한다.
  3. 새 통제 링크마다 keep 포함 여부와 씨앗으로부터의 홉 거리를 출력하고,
     연장 기준 누락 비중을 계산한다.
  4. 누락 여부와 누락 연장 비중으로 판정을 출력한다.
  5. --simulate-update 를 주면 manifest 의 --corr 씨앗을 새 링크로 바꿨을 때의
     keep 크기를 미리 계산한다.

판정
  전부 포함          → manifest 그대로. 재학습 불필요.
  일부 누락          → 누락 링크의 연장 비중을 보고 결정 (20% 미만이면 그대로 진행할 만함)
  manifest 갱신 시   → keep 이 커져 norm_mean.npy 행 수와 어긋난다. 재학습 필수.
                       --simulate-update 로 갱신 후 keep 크기를 미리 볼 수 있다.

출력
  화면 출력만 있고 파일은 쓰지 않는다.
"""

import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

import config
from common.file_io import parse_links


def load_links(source):
    """통제 링크 목록과 링크별 연장을 읽는다.

    source 가 CSV 파일이면 edge_id, edge, link_id 중 처음 있는 열(없으면 첫 열)을 링크 id 로,
    length_m 열이 있으면 그 값을 연장으로 쓴다. 다른 파일이면 내용을, 파일이 아니면
    문자열 자체를 parse_links 로 나눈다. 링크 id 목록과 링크 id 에서 연장(m)으로 가는
    사전을 돌려준다. 연장 정보가 없으면 사전은 비어 있다.
    """
    if os.path.exists(source):
        if source.lower().endswith(".csv"):
            frame = pd.read_csv(source, dtype=str)
            column = next((name for name in ("edge_id", "edge", "link_id")
                           if name in frame.columns),
                          frame.columns[0])
            link_lengths = {}
            if "length_m" in frame.columns:
                link_lengths = {str(row[column]): float(row["length_m"])
                                for _, row in frame.iterrows()
                                if str(row.get("length_m", "")).strip() not in ("", "nan")}
            return [str(value) for value in frame[column].tolist()], link_lengths
        return parse_links(io.open(source, encoding="utf-8", errors="replace").read()), {}
    return parse_links(source), {}


def build_neighbors(edge_index):
    """edge_index 를 무향 인접 사전(노드 번호에서 이웃 노드 집합으로)으로 바꾼다."""
    neighbors = {}
    for source_node, target_node in zip(edge_index[0], edge_index[1]):
        neighbors.setdefault(int(source_node), set()).add(int(target_node))
        neighbors.setdefault(int(target_node), set()).add(int(source_node))  # 무향화
    return neighbors


def grow_zone(seeds, neighbors, hop):
    """씨앗 노드 집합을 hop 홉까지 넓힌 노드 집합을 돌려준다."""
    reached = set(seeds)
    for _ in range(hop):
        reached |= {neighbor for node in reached for neighbor in neighbors.get(node, ())}
    return reached


def hop_distances(seeds, neighbors, link_indices, max_hop):
    """link_indices 의 각 노드가 씨앗에서 몇 홉 떨어져 있는지 사전으로 돌려준다.

    max_hop 안에 도달하지 못한 노드는 -1 이다.
    """
    distance = {seed: 0 for seed in seeds}
    frontier = set(seeds)
    for hop in range(1, max_hop + 1):
        next_frontier = {neighbor for node in frontier for neighbor in neighbors.get(node, ())
                         if neighbor not in distance}
        for neighbor in next_frontier:
            distance[neighbor] = hop
        frontier = next_frontier
        if not frontier:
            break
    return {index: distance.get(index, -1) for index in link_indices}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--links", required=True,
                        help="c37_v5_links.csv 또는 링크 목록")
    parser.add_argument("--manifest", default=config.MANIFEST_PATH)
    parser.add_argument("--node-ids", default=config.NODE_IDS_PATH)
    parser.add_argument("--edge-index", default=config.EDGE_INDEX_PATH)
    parser.add_argument("--norm-mean", default=config.NORM_MEAN_PATH)
    parser.add_argument("--corr", default="C37")
    parser.add_argument("--hop", type=int, default=config.ZONE_HOP)
    parser.add_argument("--simulate-update", action="store_true",
                        help="manifest 를 새 링크로 갱신했을 때의 keep 크기를 계산")
    args = parser.parse_args()

    for path in (args.node_ids, args.edge_index, args.manifest):
        if not os.path.exists(path):
            sys.exit(f"[중단] {path} 가 없습니다. config.OUTPUT_ROOT 에 학습 산출물이 있는지 확인하세요.")

    links, link_lengths = load_links(args.links)
    node_ids = np.load(args.node_ids).astype(str)
    index_of = {link_id: index for index, link_id in enumerate(node_ids)}
    edge_index = np.load(args.edge_index)
    neighbors = build_neighbors(edge_index)
    print("=" * 74 + "\n  1. 그래프\n" + "=" * 74)
    print(f"  노드 {len(node_ids):,}  ·  엣지 {edge_index.shape[1]:,}  ·  통제 링크 {len(links)}개")

    missing_in_graph = [link for link in links if link not in index_of]
    if missing_in_graph:
        print(f"  ★ node_ids 에 없는 링크 {len(missing_in_graph)}개: {missing_in_graph}")
    graph_links = [link for link in links if link in index_of]

    # ── 현재 manifest 로 keep 재구성
    manifest = pd.read_csv(args.manifest)
    if "rep_index" in manifest.columns:
        manifest = manifest[manifest.rep_index == 0]
    seeds = set()
    for _, row in manifest.iterrows():
        if int(row.get("is_control", 0)) != 1:
            continue
        for link in str(row.get("loc_links", "") or "").split():
            if link in index_of:
                seeds.add(index_of[link])
    keep = grow_zone(seeds, neighbors, args.hop)
    print("\n" + "=" * 74 + "\n  2. 학습 노드 재구성\n" + "=" * 74)
    print(f"  씨앗 {len(seeds):,}개  →  keep {len(keep):,}개 "
          f"({len(keep)/len(node_ids)*100:.1f}%, {args.hop}홉)")
    if os.path.exists(args.norm_mean):
        norm_mean = np.load(args.norm_mean)
        rows_match = (norm_mean.shape[0] == len(keep))
        print(f"  norm_mean.npy 행 {norm_mean.shape[0]:,}  →  "
              f"{'일치 ✔' if rows_match else '불일치 ★ manifest 가 학습 당시와 다릅니다'}")
    else:
        print(f"  [주의] {args.norm_mean} 없음 — 일치 검증 생략")

    # ── C37 씨앗
    corridor_rows = manifest[(manifest.get("corr_id") == args.corr)
                             & (manifest.get("is_control") == 1)] \
        if "corr_id" in manifest.columns else manifest.iloc[0:0]
    old_seed_links = []
    if len(corridor_rows):
        old_seed_links = str(corridor_rows.iloc[0].get("loc_links", "") or "").split()
    print(f"  manifest 의 {args.corr} loc_links {len(old_seed_links)}개: {old_seed_links}")

    # ── 3. 커버리지
    print("\n" + "=" * 74 + "\n  3. 새 통제 링크의 keep 포함 여부\n" + "=" * 74)
    link_indices = [index_of[link] for link in graph_links]
    seed_hops = hop_distances(seeds, neighbors, link_indices, args.hop)
    included = [link for link in graph_links if index_of[link] in keep]
    excluded = [link for link in graph_links if index_of[link] not in keep]
    print(f"{'edge':14s} {'keep':>5s} {'씨앗거리':>7s} {'연장m':>8s}")
    for link in graph_links:
        hop = seed_hops[index_of[link]]
        print(f"{link:14s} {'포함' if index_of[link] in keep else '누락 ★':>5s} "
              f"{(str(hop) if hop >= 0 else '>'+str(args.hop)):>7s} "
              f"{link_lengths.get(link, float('nan')):8.1f}")
    total_length = sum(link_lengths.get(link, 0.0) for link in graph_links)
    lost_length = sum(link_lengths.get(link, 0.0) for link in excluded)
    print(f"\n  포함 {len(included)}/{len(graph_links)}개")
    if total_length > 0:
        print(f"  연장 기준 누락 비중 {lost_length:,.0f} / {total_length:,.0f} m = "
              f"{lost_length/total_length*100:.1f}%")

    # ── 4. 판정
    print("\n" + "=" * 74 + "\n  4. 판정\n" + "=" * 74)
    if not excluded:
        print("  전부 keep 안에 있습니다.")
        print("  → manifest 를 건드리지 마세요. 재학습 불필요.")
        print("     infer/predict_event.py 에 --links 로 새 17개를 넘기면 그대로 돌아갑니다.")
    else:
        lost_percent = lost_length / total_length * 100 if total_length > 0 else 0.0
        print(f"  {len(excluded)}개 링크가 keep 밖입니다: {excluded}")
        print(f"  이 링크의 ctl_zone 은 0 이 되어 모델이 통제를 보지 못합니다.")
        print(f"  (시뮬레이션은 정상적으로 막습니다. 모델 입력만의 문제입니다.)")
        if lost_percent < 20:
            print(f"\n  누락 연장 {lost_percent:.1f}% — 작습니다.")
            print(f"  → manifest 유지 + 재학습 없이 진행할 만합니다.")
            print(f"     발표에서 '통제 구간의 {lost_percent:.0f}%가 모델 수용영역 밖' 으로 명시하세요.")
        else:
            print(f"\n  누락 연장 {lost_percent:.1f}% — 큽니다.")
            print(f"  → manifest 의 {args.corr} loc_links 를 새 링크로 갱신하고 재학습하세요.")
            print(f"     갱신 없이 진행하면 모델이 통제의 {lost_percent:.0f}%를 못 본 채")
            print(f"     예측하므로, 근사 오차가 커져도 원인을 분리할 수 없습니다.")

    # ── 5. 갱신 시뮬레이션
    if args.simulate_update:
        print("\n" + "=" * 74 + "\n  5. manifest 갱신 시 keep 크기\n" + "=" * 74)
        updated_seeds = set(seeds)
        for link in old_seed_links:
            if link in index_of:
                updated_seeds.discard(index_of[link])
        updated_seeds |= {index_of[link] for link in graph_links}
        updated_keep = grow_zone(updated_seeds, neighbors, args.hop)
        print(f"  씨앗 {len(seeds):,} → {len(updated_seeds):,}")
        print(f"  keep  {len(keep):,} → {len(updated_keep):,}  "
              f"({(len(updated_keep)-len(keep))/max(len(keep),1)*100:+.1f}%)")
        print(f"  전체 대비 {len(updated_keep)/len(node_ids)*100:.1f}%")
        print(f"\n  ★ keep 이 바뀌므로 norm_mean/std 와 체크포인트를 다시 만들어야 합니다.")
        print(f"    재학습 전에 반드시:  python -m train.backup_run --tag final_v4")


if __name__ == "__main__":
    main()