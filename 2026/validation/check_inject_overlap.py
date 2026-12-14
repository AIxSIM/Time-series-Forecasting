# -*- coding: utf-8 -*-
"""
주입 교통의 출발지가 통제 구간 안에 있는지 판별한다. 재학습 전에 반드시 돌리는 점검이다.

배경
  TAZ 재설계에서 주입 12,000대의 출발지를 본선 1~4홉 고규격 엣지로 잡았고,
  그중 -564108144 는 이번에 확인된 실제 통제 링크 17개 안에 있다.

  출발지가 통제 구간 안이면 그 차량들은 '우회'가 아니라 '미출발'이 된다.
  경로 전체가 사라지므로 통제 지점에서 수 km 떨어진 링크까지 붕괴한다.
  실제로 VDS0088(3,658 m)이 -74%(활성 -88%)로 무너졌다.

  그 경우 C37 시나리오는 통제 효과가 아니라 주입 수요 제거를 측정하므로
  학습 데이터로도, 실측 대조용으로도 무효다.

입력
  --route  무통제 런에 쓴 route 파일 (.rou.xml)
  --taz    TAZ 정의 파일 (선택)
  --links  통제 링크 목록. CSV(edge_id 열), 텍스트 파일, 또는 링크 id 문자열.
           주어진 경로에 파일이 없으면 코드에 적어 둔 C37 실제 통제 링크 17개를 쓴다.

계산 순서
  1. TAZ 파일의 tazSource / tazSink (또는 taz 의 edges) 가 통제 링크와 겹치는지 본다.
  2. route 파일의 vehicle / trip / flow 마다 경로를 읽어
     통제 링크를 첫 엣지로 갖는 차량(출발), 마지막 엣지로 갖는 차량(도착),
     중간에 지나는 차량(경유, 재배정 대상)을 센다.  ← 출발 차량 수가 결정적
  3. 출발 차량 수로 판정과 선택지를 출력한다.

판정
  출발 차량이 많다  → 미출발. event 를 고치거나 출발지를 옮겨야 한다.
  출발 차량이 0     → 가설 기각. 붕괴 원인은 다른 데 있다.

출력
  --out (기본 OUTPUT_ROOT/inject_overlap.csv)
    통제 링크별 출발·도착 차량 수. 열은 edge_id, role(출발/도착), n_vehicle.
"""

import argparse
import collections
import csv
import io
import os
import xml.etree.ElementTree as ET

import config
from common.file_io import parse_links, read_text_any_encoding

LINKS_DEFAULT = """
-564101868 -564101882 -564107238 -564108144 -564108206 -564111849 -564115913
-564120280 564101793 564101831 564101835 564107236 564107994 564108142
564108143 564111851 564120277
"""


def load_links(source):
    """통제 링크 id 목록을 읽는다.

    source 가 CSV 파일이면 구분자(쉼표, 탭, 세미콜론 중 헤더에 가장 많은 것)를 추정하고
    edge_id, edge, link_id 중 처음 있는 열(없으면 첫 열)을 링크 id 로 쓴다.
    다른 파일이면 내용을 parse_links 로 나눈다. source 가 비었거나 파일이 없으면
    LINKS_DEFAULT 의 링크를 돌려준다.
    """
    if source and os.path.exists(source):
        if source.lower().endswith(".csv"):
            text = read_text_any_encoding(source)
            header = text.split("\n", 1)[0]
            separator = max((",", "\t", ";"), key=header.count)
            rows = list(csv.DictReader(io.StringIO(text), delimiter=separator))
            column = next((name for name in ("edge_id", "edge", "link_id") if name in rows[0]),
                          list(rows[0])[0])
            return [str(row[column]).strip() for row in rows]
        return parse_links(read_text_any_encoding(source))
    return parse_links(LINKS_DEFAULT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True, help="무통제 런에 쓴 .rou.xml")
    parser.add_argument("--taz", default="", help="TAZ 정의 파일 (선택)")
    parser.add_argument("--links", default=config.data_path("c37_v5_links.csv"))
    parser.add_argument("--out", default=config.output_path("inject_overlap.csv"))
    args = parser.parse_args()

    links = load_links(args.links)
    control_links = set(links)
    print("=" * 74 + f"\n  통제 링크 {len(control_links)}개\n" + "=" * 74)

    # ── 1. TAZ
    if args.taz and os.path.exists(args.taz):
        taz_sources = set()
        taz_sinks = set()
        for _, element in ET.iterparse(args.taz, events=("end",)):
            taz_tag = element.tag.split("}")[-1]
            if taz_tag == "tazSource" and element.get("id"):
                taz_sources.add(element.get("id"))
            elif taz_tag == "tazSink" and element.get("id"):
                taz_sinks.add(element.get("id"))
            elif taz_tag == "taz":
                for attribute in ("edges",):
                    if element.get(attribute):
                        taz_sources |= set(element.get(attribute).split())
                element.clear()
        print(f"\n[1] TAZ  출발지 {len(taz_sources)}개 · 목적지 {len(taz_sinks)}개")
        source_overlap = sorted(control_links & taz_sources)
        sink_overlap = sorted(control_links & taz_sinks)
        print(f"    통제 링크와 겹치는 출발지 {len(source_overlap)}개  {source_overlap}")
        print(f"    통제 링크와 겹치는 목적지 {len(sink_overlap)}개  {sink_overlap}")
        if source_overlap:
            print(f"    ★ 출발지가 통제 구간 안입니다. 미출발이 발생합니다.")
    else:
        print(f"\n[1] TAZ 파일 미지정 — 건너뜁니다 (--taz 로 줄 수 있습니다)")

    # ── 2. route 파일
    print(f"\n[2] route 파일 주사  {os.path.basename(args.route)}")
    n_vehicles = 0
    first_edge_hits = collections.Counter()
    last_edge_hits = collections.Counter()
    middle_hits = 0
    depart_edges = collections.Counter()
    for _, element in ET.iterparse(args.route, events=("end",)):
        tag = element.tag.split("}")[-1]
        if tag not in ("vehicle", "trip", "flow"):
            continue
        n_vehicles += 1
        edges = None
        route_element = element.find("route")
        if route_element is not None and route_element.get("edges"):
            edges = route_element.get("edges").split()
        elif element.get("from"):
            edges = [element.get("from")] + ([element.get("to")] if element.get("to") else [])
        if edges:
            depart_edges[edges[0]] += 1
            if edges[0] in control_links:
                first_edge_hits[edges[0]] += 1
            if edges[-1] in control_links:
                last_edge_hits[edges[-1]] += 1
            if any(edge in control_links for edge in edges[1:-1]):
                middle_hits += 1
        element.clear()

    n_first = sum(first_edge_hits.values())
    n_last = sum(last_edge_hits.values())
    print(f"    차량 {n_vehicles:,}대")
    print(f"    통제 링크에서 '출발' 하는 차량   {n_first:,}대  ({n_first/max(n_vehicles,1)*100:.2f}%)")
    print(f"    통제 링크에서 '도착' 하는 차량   {n_last:,}대  ({n_last/max(n_vehicles,1)*100:.2f}%)")
    print(f"    통제 링크를 '경유' 하는 차량     {middle_hits:,}대  "
          f"({middle_hits/max(n_vehicles,1)*100:.2f}%)")
    if first_edge_hits:
        print(f"\n    출발지별 내역")
        for edge, count in first_edge_hits.most_common():
            print(f"      {edge:16s} {count:8,d}대")

    print(f"\n    전체 출발지 상위 8개 (참고)")
    for edge, count in depart_edges.most_common(8):
        print(f"      {edge:16s} {count:8,d}대{'   ← 통제 대상' if edge in control_links else ''}")

    # ── 3. 판정
    print("\n" + "=" * 74 + "\n  판정\n" + "=" * 74)
    if n_first == 0:
        print("  통제 링크에서 출발하는 차량이 없습니다.")
        print("  → 미출발 가설 기각. VDS0088 붕괴의 원인은 다른 데 있습니다.")
        print("     python -m analysis.c37_variants --top 로 붕괴 링크 목록을 먼저 보세요.")
    else:
        print(f"  통제 링크에서 출발하는 차량 {n_first:,}대.")
        print(f"  이 차량들은 통제 런에서 우회가 아니라 '미출발' 이 됩니다.")
        print(f"  경로 전체가 사라지므로 통제 지점에서 먼 링크까지 붕괴합니다.")
        print(f"\n  선택지")
        print(f"    A. 출발지를 통제 구간 밖으로 옮겨 route 재생성 · 무통제 6런도 재실행")
        print(f"       → 정확하지만 비쌈. 무통제 짝이 바뀌므로 델타 기준선이 전부 갱신됨")
        print(f"    B. 해당 출발지 링크를 evacuation_area 에서 빼고 재시뮬")
        print(f"       → 싸지만 통제 범위가 실제와 어긋남")
        print(f"    C. 현 상태 유지하고 '주입 수요 제거가 섞여 있음' 을 한계로 명시")
        print(f"       → 시간이 없을 때. 다만 C37 재현 오차 해석이 불가능해짐")
        print(f"\n  비중이 작으면({n_first/max(n_vehicles,1)*100:.2f}%) C 도 성립합니다. "
              f"붕괴 규모와 함께 판단하세요.")

    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["edge_id", "role", "n_vehicle"])
        for edge, count in first_edge_hits.items():
            writer.writerow([edge, "출발", count])
        for edge, count in last_edge_hits.items():
            writer.writerow([edge, "도착", count])
    print(f"\n  저장 {args.out}")


if __name__ == "__main__":
    main()