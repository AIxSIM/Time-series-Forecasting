# -*- coding: utf-8 -*-
"""
VDS 설치 지점이 축소 네트워크 안에 있는지, 통제 구간에서 얼마나 떨어져 있는지 점검한다 (v2).

배경
  실측 VDS 로 통제 효과를 검증하려면 VDS 가 붙은 엣지가 모델 그래프(node_ids) 에
  있어야 하고, 어느 통제 구간과 가까운지 알아야 한다.

v1 대비 변경
  - corridors.csv 의 cx/cy 를 쓰지 않는다.
    corridors.csv 좌표계(등장방형 근사)와 net.xml 좌표계(UTM 52N)가 서로 달라
    직접 비교하면 20 km 이상 어긋난다. 구간 링크 목록으로 네트워크에서 직접
    좌표를 뽑아 계산한다.
  - net.xml 의 netOffset 을 반영해 원래 UTM 좌표로 복원한 뒤 위경도로 변환한다.
  - 거리를 중심점 사이 거리가 아니라 폴리라인 점 대 선분 최단거리로 잰다.
    구간 연장이 1 km 급이라 중심점 거리는 크게 과대평가된다.
  - 외부 의존성 없음 (numpy 만 사용, pyproj 불필요).

입력
  --vds2link   VDS 와 표준링크·엣지 대응표 (기본 DATA_ROOT/vds2stdlink.csv)
  --nodeids    그래프 노드 순서 (기본 config.NODE_IDS_PATH)
  --corridors  통제 구간 목록과 구간별 링크 (기본 DATA_ROOT/corridors.csv)
  --net        SALT/SUMO net.xml. 주지 않으면 1단계만 하고 끝낸다.
  --zone       UTM 존 번호 (기본 52)

계산 순서
  1단계  vds2stdlink.csv 의 VDS 엣지 중 node_ids 에 있는 것을 판정하고 자치구별로 센다.
  2단계  net.xml 에서 VDS 엣지와 구간 링크의 형상 좌표를 뽑는다 (UTM → 위경도).
  3단계  VDS 엣지 중심점에서 각 통제 구간 폴리라인까지 최단거리를 재고
         가장 가까운 구간을 고른다. VDS 엣지가 구간 링크 자체이면 on_corridor 에 적는다.

읽는 법
  in_net 이 1 이고 dist_m 이 작은 VDS 가 그 통제 구간의 효과를 실측으로 볼 수 있는 후보다.

출력
  --out (기본 OUTPUT_ROOT/vds_coords.csv)
                       VDS별 좌표·위경도·최근접 구간·거리
  corridors_latlon.csv 구간별 중심 위경도·범위 (지도 확인용, --out 과 같은 폴더에 쓴다)
"""

import argparse
import csv
import io
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

import config


# ─────────────────────────────────────────────────────────────
# 자치구 코드 (표준링크 ID 접두 4자리)
# ─────────────────────────────────────────────────────────────
GU_NAMES = {"3011": "동구", "3014": "중구", "3017": "서구",
            "3020": "유성구", "3023": "대덕구"}


def gu_of(link_id):
    """표준링크 id 접두 4자리로 자치구 이름을 돌려준다. 형식이 다르면 "미상"."""
    match = re.match(r"^A[A-Z]{1,2}(\d{4})", str(link_id))
    return GU_NAMES.get(match.group(1), "기타") if match else "미상"


# ─────────────────────────────────────────────────────────────
# UTM → 위경도 역변환 (WGS84). pyproj 의존 회피용 표준 공식.
# ─────────────────────────────────────────────────────────────
def utm_to_latlon(easting, northing, zone=52, northern=True):
    """UTM 좌표를 WGS84 위도·경도(도 단위)로 바꿔 (위도, 경도) 로 돌려준다."""
    semi_major_axis = 6378137.0             # WGS84 장반경
    flattening = 1 / 298.257223563          # 편평률
    scale_factor = 0.9996                   # UTM 축척계수
    e2 = flattening * (2 - flattening)      # 제1이심률 제곱
    ep2 = e2 / (1 - e2)                     # 제2이심률 제곱
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0

    m = y / scale_factor
    mu = m / (semi_major_axis * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))

    phi1 = (mu
            + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))

    sin_phi1, cos_phi1, tan_phi1 = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    c1 = ep2 * cos_phi1 ** 2
    t1 = tan_phi1 ** 2
    n1 = semi_major_axis / math.sqrt(1 - e2 * sin_phi1 ** 2)
    r1 = semi_major_axis * (1 - e2) / (1 - e2 * sin_phi1 ** 2) ** 1.5
    d = x / (n1 * scale_factor)

    lat = phi1 - (n1 * tan_phi1 / r1) * (
        d ** 2 / 2
        - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2
           - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)

    lon = (d
           - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2
              + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / cos_phi1

    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return math.degrees(lat), math.degrees(lon0 + lon)


# ─────────────────────────────────────────────────────────────
# 입력 로드
# ─────────────────────────────────────────────────────────────
def load_vds(path):
    """VDS 대응표를 읽어 행 사전 목록으로 돌려준다.

    vds_id 가 빈 행은 버리고, 각 행에 자치구(gu)를 붙이고 edge_id 의 공백을 지운다.
    """
    with io.open(path, encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("vds_id")]
    for row in rows:
        row["gu"] = gu_of(row["link_id"])
        row["edge_id"] = str(row["edge_id"]).strip()
    return rows


def load_node_ids(path):
    """node_ids.npy 의 링크 id 를 문자열 집합으로 읽는다."""
    values = np.load(path, allow_pickle=True)
    return {str(value).strip() for value in values.ravel().tolist()}


def load_corridors(path):
    """통제 구간 목록을 읽어 행 사전 목록으로 돌려준다.

    corr_id 가 빈 행은 버리고, 각 행의 links 에 단방향 링크 id 목록을 넣는다.
    """
    with io.open(path, encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("corr_id")]
    for row in rows:
        # 단방향 링크 목록만 사용 (양방향은 역방향 중복이라 기하가 동일)
        row["links"] = [link.strip() for link in row["links_one"].split() if link.strip()]
    return rows


# ─────────────────────────────────────────────────────────────
# net.xml 파싱
# ─────────────────────────────────────────────────────────────
def parse_net(net_path, wanted):
    """net.xml 에서 wanted 에 든 엣지의 형상 좌표와 좌표계 정보를 읽는다.

    엣지에 shape 속성이 없으면 첫 lane 의 shape 를 쓴다. 좌표는 netOffset 을 되돌린
    원래 UTM 좌표다. 엣지 id 에서 (x, y) 점 목록으로 가는 사전과,
    location 요소의 속성(netOffset, projParameter, convBoundary 등) 사전을 돌려준다.
    """
    shapes, meta = {}, {}
    offset_x = offset_y = 0.0

    element_events = ET.iterparse(net_path, events=("end",))
    for _, element in element_events:
        tag = element.tag.split("}")[-1]

        if tag == "location":
            meta = dict(element.attrib)
            net_offset = element.get("netOffset", "0,0").split(",")
            offset_x, offset_y = float(net_offset[0]), float(net_offset[1])
            print("    [좌표계] " + "  ".join(f"{key}={value}" for key, value in meta.items()))
            element.clear()
            continue

        if tag != "edge":
            continue

        edge_id = element.get("id")
        if edge_id in wanted:
            shape = element.get("shape")
            if not shape:
                for child in element:
                    if child.tag.split("}")[-1] == "lane" and child.get("shape"):
                        shape = child.get("shape")
                        break
            if shape:
                points = []
                for token in shape.split():
                    parts = token.split(",")
                    if len(parts) >= 2:
                        # netOffset 을 되돌려 원래 UTM 좌표로 복원
                        points.append((float(parts[0]) - offset_x, float(parts[1]) - offset_y))
                if points:
                    shapes[edge_id] = points
        element.clear()

    return shapes, meta


# ─────────────────────────────────────────────────────────────
# 기하 계산
# ─────────────────────────────────────────────────────────────
def centroid(points):
    """점 목록의 평균 좌표를 돌려준다."""
    return (sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points))


def polyline_length(points):
    """폴리라인의 길이(좌표 단위)를 돌려준다."""
    return sum(math.dist(points[index], points[index + 1]) for index in range(len(points) - 1))


def point_segment_distance(point, seg_start, seg_end):
    """점 point 에서 선분 seg_start-seg_end 까지의 최단거리."""
    ax, ay = seg_start
    bx, by = seg_end
    px, py = point
    dx, dy = bx - ax, by - ay
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.dist(point, seg_start)
    ratio = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_squared))
    return math.dist(point, (ax + ratio * dx, ay + ratio * dy))


def point_shapes_distance(point, polylines):
    """점 point 에서 여러 폴리라인(polylines)까지의 최단거리."""
    best = float("inf")
    for points in polylines:
        for index in range(len(points) - 1):
            distance = point_segment_distance(point, points[index], points[index + 1])
            if distance < best:
                best = distance
        if len(points) == 1:
            best = min(best, math.dist(point, points[0]))
    return best


# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vds2link", default=config.data_path("vds2stdlink.csv"))
    parser.add_argument("--nodeids", default=config.NODE_IDS_PATH)
    parser.add_argument("--net", default=None)
    parser.add_argument("--corridors", default=config.data_path("corridors.csv"))
    parser.add_argument("--out", default=config.output_path("vds_coords.csv"))
    parser.add_argument("--zone", type=int, default=52)
    args = parser.parse_args()

    # ── 1단계
    vds_rows = load_vds(args.vds2link)
    node_ids = load_node_ids(args.nodeids)
    for row in vds_rows:
        row["in_net"] = row["edge_id"] in node_ids
    in_network = [row for row in vds_rows if row["in_net"]]

    print(f"[1] vds2stdlink {len(vds_rows)}건 / node_ids {len(node_ids)}개")
    print(f"[1] 네트워크 내 VDS: {len(in_network)} / {len(vds_rows)}")

    counts_by_gu = defaultdict(lambda: [0, 0])
    for row in vds_rows:
        counts_by_gu[row["gu"]][1] += 1
        if row["in_net"]:
            counts_by_gu[row["gu"]][0] += 1
    print("\n    자치구별 (네트워크 내 / 전체)")
    for gu, (n_in, n_total) in sorted(counts_by_gu.items(), key=lambda item: -item[1][0]):
        print(f"      {gu:5s} {n_in:3d} / {n_total:3d}")

    corridors = load_corridors(args.corridors)
    print(f"\n[1] 통제 구간 {len(corridors)}개 로드")

    if not args.net:
        print("\n[!] --net 미지정. 좌표 단계 생략.")
        return
    if not os.path.exists(args.net):
        print(f"\n[!] 네트워크 파일 없음: {args.net}")
        return

    # ── 2단계
    wanted = {row["edge_id"] for row in in_network}
    for corridor in corridors:
        wanted.update(corridor["links"])
    print(f"\n[2] net.xml 파싱 (대상 엣지 {len(wanted)}개)")
    shapes, meta = parse_net(args.net, wanted)
    print(f"[2] 좌표 추출 {len(shapes)} / {len(wanted)}")

    missing_vds = sorted(edge_id for edge_id in {row['edge_id'] for row in in_network}
                         if edge_id not in shapes)
    if missing_vds:
        print(f"    VDS 미추출 {len(missing_vds)}건: {missing_vds[:8]}")
    for corridor in corridors:
        missing_links = [link for link in corridor["links"] if link not in shapes]
        if missing_links:
            print(f"    구간 {corridor['corr_id']} 링크 미추출 "
                  f"{len(missing_links)}/{len(corridor['links'])}: {missing_links[:4]}")

    # 네트워크 실제 범위
    all_points = [point for points in shapes.values() for point in points]
    if all_points:
        x_values = [point[0] for point in all_points]
        y_values = [point[1] for point in all_points]
        lat_min, lon_min = utm_to_latlon(min(x_values), min(y_values), args.zone)
        lat_max, lon_max = utm_to_latlon(max(x_values), max(y_values), args.zone)
        print(f"\n    추출 좌표 UTM x {min(x_values):.0f}~{max(x_values):.0f}  "
              f"y {min(y_values):.0f}~{max(y_values):.0f}")
        print(f"    위경도  위도 {lat_min:.6f}~{lat_max:.6f}  경도 {lon_min:.6f}~{lon_max:.6f}")

    # ── 3단계  VDS ↔ 구간 최단거리
    corridor_shapes = {corridor["corr_id"]: [shapes[link] for link in corridor["links"]
                                             if link in shapes]
                       for corridor in corridors}
    corridor_by_id = {corridor["corr_id"]: corridor for corridor in corridors}

    output_rows = []
    for row in vds_rows:
        points = shapes.get(row["edge_id"])
        record = {
            "vds_id": row["vds_id"], "gu": row["gu"], "in_net": int(row["in_net"]),
            "link_id": row["link_id"], "edge_id": row["edge_id"],
            "std_link_id": row["std_link_id"],
            "utm_x": "", "utm_y": "", "lat": "", "lon": "", "edge_len_m": "",
            "on_corridor": "", "nearest_corr": "", "corr_size": "",
            "corr_split": "", "dist_m": "",
        }
        if points:
            center_x, center_y = centroid(points)
            lat, lon = utm_to_latlon(center_x, center_y, args.zone)
            record.update(utm_x=f"{center_x:.1f}", utm_y=f"{center_y:.1f}",
                          lat=f"{lat:.6f}", lon=f"{lon:.6f}",
                          edge_len_m=f"{polyline_length(points):.1f}")
            # 직접 위치 여부
            for corridor in corridors:
                if row["edge_id"] in set(corridor["links_both"].split()):
                    record["on_corridor"] = corridor["corr_id"]
                    break
            # 최단거리
            nearest, nearest_distance = None, float("inf")
            for corridor_id, polylines in corridor_shapes.items():
                if not polylines:
                    continue
                distance = point_shapes_distance((center_x, center_y), polylines)
                if distance < nearest_distance:
                    nearest, nearest_distance = corridor_id, distance
            if nearest:
                record.update(nearest_corr=nearest,
                              corr_size=corridor_by_id[nearest]["size_class"],
                              corr_split=corridor_by_id[nearest]["split_location"],
                              dist_m=f"{nearest_distance:.0f}")
        output_rows.append(record)

    output_rows.sort(key=lambda item: (-item["in_net"],
                                       float(item["dist_m"]) if item["dist_m"] else 9e9))
    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"\n[완료] {args.out}")

    # 구간 위경도 (지도 확인용)
    corridor_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "corridors_latlon.csv")
    with io.open(corridor_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corr_id", "size_class", "split_location", "length_m",
                         "vol_share_one", "n_links_found", "lat", "lon",
                         "lat_min", "lat_max", "lon_min", "lon_max"])
        for corridor in corridors:
            polylines = corridor_shapes[corridor["corr_id"]]
            if not polylines:
                writer.writerow([corridor["corr_id"], corridor["size_class"], corridor["split_location"],
                                 corridor["length_m"], corridor["vol_share_one"], 0,
                                 "", "", "", "", "", ""])
                continue
            points = [point for polyline in polylines for point in polyline]
            center_x, center_y = centroid(points)
            lat, lon = utm_to_latlon(center_x, center_y, args.zone)
            latlons = [utm_to_latlon(point[0], point[1], args.zone) for point in points]
            writer.writerow([corridor["corr_id"], corridor["size_class"], corridor["split_location"],
                             corridor["length_m"], corridor["vol_share_one"], len(polylines),
                             f"{lat:.6f}", f"{lon:.6f}",
                             f"{min(latlon[0] for latlon in latlons):.6f}",
                             f"{max(latlon[0] for latlon in latlons):.6f}",
                             f"{min(latlon[1] for latlon in latlons):.6f}",
                             f"{max(latlon[1] for latlon in latlons):.6f}"])
    print(f"[완료] {corridor_path}")

    # 요약 출력
    print("\n    네트워크 내 VDS — 최근접 통제 구간 (가까운 순)")
    print(f"      {'VDS':11s} {'구':5s} {'lat':10s} {'lon':11s} "
          f"{'구간':5s} {'등급':4s} {'분할':6s} {'거리m':>7s}  직접")
    for row in output_rows:
        if row["in_net"] and row["dist_m"]:
            print(f"      {row['vds_id']:11s} {row['gu']:5s} {row['lat']:10s} "
                  f"{row['lon']:11s} {row['nearest_corr']:5s} {row['corr_size']:4s} "
                  f"{row['corr_split']:6s} {row['dist_m']:>7s}  "
                  f"{'★' + row['on_corridor'] if row['on_corridor'] else ''}")


if __name__ == "__main__":
    main()