# -*- coding: utf-8 -*-
"""
천변고속화도로(C37) 통제 링크 주변의 connection 구조를 추적한다.

배경
  -564108144 → -564101882 connection 은 존재하는데 라우터가 그 경로를
  쓰지 않는다. 45~51 km/h 로 비어 있는데도 12,000대를 넣어도 안 쓴다.
  가설: -564101882 의 하류가 막혀 있어 들어가면 나갈 데가 없다.
  이 스크립트는 네트워크 파일의 connection 만으로 그 가설을 확인한다.

입력
  --net       SALT 네트워크 XML (connection 요소의 from, to 속성을 쓴다)
  --baseline  선택. 무통제 PeriodicOutput CSV. 주면 엣지별 07:00~10:00
              VehPassed 합을 함께 표시하고, 주지 않으면 통행량은 "미보고" 로 나온다.

처리 순서
  1. 네트워크의 connection 을 읽어 엣지 간 선행·후행 관계를 만든다.
     내부 엣지(":" 로 시작)는 뺀다.
  2. 대상 엣지 묶음(TARGET_EDGES)으로 들어오는 외부 엣지를 찾는다 = restrict_points 후보.
  3. 대상 엣지 묶음에서 나가는 외부 엣지를 찾는다 = 목적지 TAZ 후보.
  4. 상행 본선(MAINLINE_EDGE)에서 --hops 홉까지 후행 엣지를 너비 우선으로 따라가며
     홉마다 도달 엣지 수와 통행량 합을 출력한다. 막다른 길이면 몇 홉 만에
     끊기는지 바로 보인다.
  5. 도달 엣지 전체의 통행량 합으로 하류가 비어 있는지 판정한다.

출력
  --out CSV (group, edge_id, veh_0700_1000 열)
    group 은 inbound, outbound, downstream_hop<홉 번호> 중 하나다.
"""

import argparse
import collections
import csv
import io
import os
import xml.etree.ElementTree as ET

import config

TARGET_EDGES = ["-564101882", "-564103779", "-564106905", "-564101758"]
MAINLINE_EDGE = "-564101882"          # 상행 본선. 여기서 하류를 추적한다


def load_link_volume(path):
    """PeriodicOutput CSV 에서 엣지별 07:00~10:00 VehPassed 합을 읽는다.

    roadID 에서 통행량 합으로 가는 사전을 돌려준다.
    경로가 비었거나 파일이 없거나 pandas 가 없으면 빈 사전을 돌려준다.
    """
    if not path or not os.path.exists(path):
        return {}
    try:
        import pandas as pd
    except ImportError:
        print("  [주의] pandas 없음 — 통행량 표시 생략")
        return {}
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID", "VehPassed"],
                        dtype={"roadID": str}, low_memory=False)
    frame = frame[(frame["roadID"] != "simulation") & (frame["intervalbegin"] < 36000)]
    return frame.groupby("roadID")["VehPassed"].sum().to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", required=True)
    parser.add_argument("--baseline", default="", help="통행량 표시용 PeriodicOutput")
    parser.add_argument("--hops", type=int, default=6, help="하류 추적 홉 수")
    parser.add_argument("--out", default=config.output_path("c37_connections.csv"))
    args = parser.parse_args()

    target_set = set(TARGET_EDGES)
    successors = collections.defaultdict(set)     # from -> {to}
    predecessors = collections.defaultdict(set)   # to -> {from}
    connection_count = 0
    for _, element in ET.iterparse(args.net, events=("end",)):
        if element.tag.split("}")[-1] == "connection":
            from_edge, to_edge = element.get("from"), element.get("to")
            if (from_edge and to_edge and not from_edge.startswith(":")
                    and not to_edge.startswith(":")):
                connection_count += 1
                successors[from_edge].add(to_edge)
                predecessors[to_edge].add(from_edge)
        element.clear()
    print(f"connection {connection_count:,}개 파싱")

    link_volume = load_link_volume(args.baseline)
    format_volume = lambda edge: (f"{link_volume[edge]:,.0f}" if edge in link_volume else "미보고")

    print(f"\n대상 엣지: {' '.join(TARGET_EDGES)}")

    inbound = sorted({upstream_edge for target_edge in TARGET_EDGES
                      for upstream_edge in predecessors.get(target_edge, ())
                      if upstream_edge not in target_set})
    outbound = sorted({downstream_edge for source_edge in TARGET_EDGES
                       for downstream_edge in successors.get(source_edge, ())
                       if downstream_edge not in target_set})

    print(f"\n[1] 진입 connection 을 갖는 외부 엣지 = restrict_points 후보  {len(inbound)}개")
    for edge in inbound:
        print(f"      {edge:14s} {format_volume(edge):>10s}")

    print(f"\n[2] 대상에서 나가는 외부 엣지 = 목적지 TAZ 후보  {len(outbound)}개")
    for edge in outbound:
        print(f"      {edge:14s} {format_volume(edge):>10s}")
    if not outbound:
        print("      없음  →  통제 링크에서 나가는 연결이 아예 없음 (완전 막다른 길)")

    # ── 하류 추적
    print(f"\n[3] {MAINLINE_EDGE} 하류 추적 ({args.hops}홉)")
    rows = []
    visited = {MAINLINE_EDGE}
    frontier = [MAINLINE_EDGE]
    for hop_index in range(1, args.hops + 1):
        next_frontier = []
        for current_edge in frontier:
            for next_edge in successors.get(current_edge, ()):
                if next_edge not in visited:
                    visited.add(next_edge)
                    next_frontier.append(next_edge)
        if not next_frontier:
            print(f"      {hop_index}홉: 없음  →  {hop_index-1}홉에서 막다른 길")
            break
        hop_volume = sum(link_volume.get(reached_edge, 0.0) for reached_edge in next_frontier)
        active_edges = [reached_edge for reached_edge in next_frontier
                        if link_volume.get(reached_edge, 0.0) > 0]
        print(f"      {hop_index}홉: 엣지 {len(next_frontier):3d}개  통행량 합 {hop_volume:10,.0f}  "
              f"통행 있는 엣지 {len(active_edges)}개")
        for reached_edge in sorted(next_frontier,
                                   key=lambda edge: -link_volume.get(edge, 0.0))[:6]:
            print(f"           {reached_edge:14s} {format_volume(reached_edge):>10s}")
        for reached_edge in next_frontier:
            rows.append(dict(hop=hop_index, edge_id=reached_edge,
                             veh=link_volume.get(reached_edge, "")))
        frontier = next_frontier

    total_volume = sum(link_volume.get(reached_edge, 0.0) for reached_edge in visited
                       if reached_edge != MAINLINE_EDGE)
    print(f"\n      {args.hops}홉 내 도달 엣지 {len(visited)-1}개, 통행량 합 {total_volume:,.0f}")
    if total_volume < 1000:
        print("      →  하류 전체가 사실상 비어 있음. 이 시설은 통과 경로를 형성하지 못함.")
        print("         TAZ·OD 조정으로 해결 불가.")
    else:
        print("      →  하류에 통행이 있음. 목적지 TAZ 를 여기로 잡으면 경로가 성립할 수 있음.")

    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "edge_id", "veh_0700_1000"])
        for edge in inbound:
            writer.writerow(["inbound", edge, link_volume.get(edge, "")])
        for edge in outbound:
            writer.writerow(["outbound", edge, link_volume.get(edge, "")])
        for row in rows:
            writer.writerow([f"downstream_hop{row['hop']}", row["edge_id"], row["veh"]])
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
