# -*- coding: utf-8 -*-
"""
C37 통제가 각 VDS 지점의 통행량에 만드는 변화를 측정해 실측 대조 지점을 고른다.

배경
  실제 사건(천변도시고속화도로 통제) 기간에 자료를 얻을 수 있는 VDS 는
  0017 / 0018 / 0023 이고 C37 에서 3.9~5.5 km 떨어져 있다. 그 거리에서
  통제 효과가 실측 잡음(평일 간 변동 ±10%)을 넘는지를 추정이 아니라
  시뮬레이션 결과로 확인한다.

  통제 런은 같은 route(수요) 를 쓰는 무통제 런과 짝지어 비교해야 한다.
    Scenario_228(R000) ↔ Scenario_0     Scenario_231(R003) ↔ Scenario_3
    Scenario_229(R001) ↔ Scenario_1     Scenario_232(R004) ↔ Scenario_4
    Scenario_230(R002) ↔ Scenario_2     Scenario_233(R005) ↔ Scenario_5
  짝은 manifest 의 route_id 로 찾으므로, 이 번호 체계를 가진 manifest_v4_fixed.csv
  를 기본으로 쓴다.

입력
  --dir       시나리오별 PeriodicOutput CSV 폴더
  --manifest  시나리오 목록 (corr_id, direction, route_id, is_control,
              onset_interval, release_interval 열을 쓴다)
  --vds       VDS 좌표 표 (in_net, edge_id, vds_id, lat, lon, gu 열을 쓴다)

처리 순서
  1. manifest 에서 corr_id 가 C37 인 통제 시나리오를 고르고(--direction 으로
     단방향·양방향 필터), route_id 가 같은 무통제 시나리오를 짝으로 붙인다.
  2. 네트워크 안의 VDS 지점마다 C37 중심 좌표로부터의 대원 거리를 구한다.
  3. 짝마다 07:00~10:00 PeriodicOutput 을 읽어 VDS 링크의 VehPassed 합을
     전 구간과 통제 활성 구간(onset_interval ~ release_interval)으로 나눠 모은다.
  4. VDS 지점별로 모든 C37 런을 합친 무통제·통제 통행량과 변화율을 계산하고,
     잡음 문턱(--noise) 을 넘는 지점을 실측 대조 후보로 표시한다.
  5. VDS 지점을 C37 과의 거리대(1 km 단위)로 묶어 효과가 몇 km 까지 미치는지 본다.
  6. 통제기간 자료가 있는 세 지점에서 효과가 문턱을 넘는지 판정한다.

출력 (--outdir 아래, --direction 이 all 이 아니면 파일명 끝에 _<방향> 이 붙는다)
  c37_vds_effect.csv     VDS 지점별 무통제·통제 통행량과 전 구간·활성 구간 변화율
  c37_distance_bins.csv  거리대별 지점 수, 무통제·통제 통행량, 변화율
"""

import argparse
import collections
import csv
import io
import math
import os
import re

import numpy as np
import pandas as pd

import config
from common.file_io import read_text_any_encoding

ANALYSIS_BEGIN, ANALYSIS_END, INTERVAL_SECONDS = 25200, 36000, 600
C37_LATLON = (36.377597, 127.411353)      # 사용자가 클릭한 통제 구간 중심


def read_csv_records(path):
    """인코딩과 구분자를 모르는 CSV 를 읽어 행 사전 목록으로 돌려준다.

    첫 줄에 쉼표, 탭, 세미콜론 중 가장 많이 나온 문자를 구분자로 쓰고,
    셋 다 없으면 쉼표로 본다.
    """
    text = read_text_any_encoding(path)
    first_line = text.split("\n", 1)[0]
    separator = max((",", "\t", ";"), key=first_line.count)
    separator = separator if first_line.count(separator) else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=separator))


def haversine_distance(point_a, point_b):
    """두 위경도 점 사이의 대원 거리(m)를 haversine 공식으로 계산한다.

    각 점은 위도, 경도 순서의 도 단위 값 쌍이다.
    """
    earth_radius = 6371000.0
    lat_a, lat_b = math.radians(point_a[0]), math.radians(point_b[0])
    delta_lat, delta_lon = lat_b - lat_a, math.radians(point_b[1] - point_a[1])
    half_chord = (math.sin(delta_lat / 2) ** 2
                  + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2)
    return 2 * earth_radius * math.asin(math.sqrt(half_chord))


def load_periodic_frame(path):
    """PeriodicOutput CSV 에서 07:00~10:00 링크 행의 VehPassed, AverageSpeed 를 읽는다.

    "simulation" 집계 행은 빼고, intervalbegin, roadID, VehPassed, AverageSpeed
    열만 가진 DataFrame 을 돌려준다.
    """
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID", "VehPassed",
                                       "AverageSpeed"],
                        dtype={"roadID": str}, low_memory=False)
    frame = frame[(frame.roadID != "simulation") & (frame.intervalbegin >= ANALYSIS_BEGIN)
                  & (frame.intervalbegin < ANALYSIS_END)]
    return frame


def find_scenario_file(directory, scenario_number):
    """폴더에서 시나리오 번호가 scenario_number 인 PeriodicOutput 파일 경로를 찾는다.

    파일명에서 "_PeriodicOutput.csv" 를 뗀 나머지의 마지막 숫자를 시나리오 번호로 본다.
    파일명 순으로 처음 맞는 경로를 돌려주고, 없으면 None 을 돌려준다.
    """
    for file_name in sorted(os.listdir(directory)):
        if not file_name.endswith("PeriodicOutput.csv"):
            continue
        numbers = re.findall(r"\d+", re.sub(r"_PeriodicOutput\.csv$", "", file_name))
        if numbers and int(numbers[-1]) == scenario_number:
            return os.path.join(directory, file_name)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=config.SCENARIO_DIR)
    parser.add_argument("--manifest", default=config.data_path("manifest_v4_fixed.csv"))
    parser.add_argument("--vds", default=config.data_path("vds_coords.csv"))
    parser.add_argument("--noise", type=float, default=5.0, help="실측 잡음 문턱(%%)")
    parser.add_argument("--direction", choices=["all", "단방향", "양방향"], default="all",
                        help="실제 사건은 상행 단방향이었으므로 '단방향' 으로 두면 "
                             "실측과 대응되는 예측치가 나온다")
    parser.add_argument("--outdir", default=config.OUTPUT_ROOT)
    args = parser.parse_args()

    manifest = {row["scenario_id"]: row for row in read_csv_records(args.manifest)}
    c37_scenarios = [scenario_id for scenario_id, row in manifest.items()
                     if row.get("corr_id") == "C37"]
    c37_scenarios.sort(key=lambda scenario_id: int(scenario_id.split("_")[1]))
    if args.direction != "all":
        c37_scenarios = [scenario_id for scenario_id in c37_scenarios
                         if manifest[scenario_id].get("direction") == args.direction]
        if not c37_scenarios:
            raise SystemExit(f"direction={args.direction} 인 C37 시나리오가 없습니다.")
    if not c37_scenarios:
        raise SystemExit("manifest 에 C37 이 없습니다.")
    base_scenario_of = {}
    for scenario_id in c37_scenarios:
        route_id = manifest[scenario_id]["route_id"]
        base_candidates = [candidate_id for candidate_id, row in manifest.items()
                           if row["is_control"] == "0" and row["route_id"] == route_id]
        if base_candidates:
            base_scenario_of[scenario_id] = base_candidates[0]
    print(f"[1] C37 시나리오 {len(c37_scenarios)}개  (방향 필터: {args.direction})")
    if args.direction == "단방향":
        print(f"    실제 사건(상행 단방향 통제)과 대응되는 조건임")
    elif args.direction == "all":
        print(f"    단방향·양방향 혼합. 실제 사건과 대조하려면 --direction 단방향")
    for scenario_id in c37_scenarios:
        row = manifest[scenario_id]
        print(f"    {scenario_id:13s} {row['direction']}  onset {row['onset_s']}  "
              f"해제구간 {row['release_interval']}  route {row['route_id']}  "
              f"↔ 무통제 {base_scenario_of.get(scenario_id, '없음')}")

    # ── VDS 매핑
    vds_rows = [row for row in read_csv_records(args.vds)
                if row.get("in_net") == "1" and row.get("edge_id")]
    for row in vds_rows:
        try:
            row["dist_c37"] = haversine_distance(C37_LATLON,
                                                 (float(row["lat"]), float(row["lon"])))
        except (ValueError, TypeError, KeyError):
            row["dist_c37"] = float("nan")
    print(f"\n[2] in-network VDS {len(vds_rows)}개  ·  C37 거리 "
          f"{min(row['dist_c37'] for row in vds_rows):.0f}"
          f"~{max(row['dist_c37'] for row in vds_rows):.0f} m")

    # ── 쌍별 로드
    print(f"\n[3] 시나리오 로드")
    vds_pairs = collections.defaultdict(list)      # (vds_id, 구간) -> [(무통제, 통제)]
    distance_totals = collections.defaultdict(lambda: [0.0, 0.0])   # 거리bin -> [base, ctl]
    link_totals = collections.defaultdict(lambda: [0.0, 0.0])
    for scenario_id in c37_scenarios:
        base_scenario_id = base_scenario_of.get(scenario_id)
        if not base_scenario_id:
            continue
        control_path, base_path = (
            find_scenario_file(args.dir, int(scenario_id.split("_")[1])),
            find_scenario_file(args.dir, int(base_scenario_id.split("_")[1])))
        if not control_path or not base_path:
            print(f"    {scenario_id}: 파일 없음 "
                  f"(통제 {bool(control_path)} / 무통제 {bool(base_path)})")
            continue
        control_frame, base_frame = load_periodic_frame(control_path), load_periodic_frame(base_path)
        onset_interval = int(manifest[scenario_id]["onset_interval"])
        release_interval = int(manifest[scenario_id]["release_interval"])
        active_begin, active_end = (ANALYSIS_BEGIN + onset_interval * INTERVAL_SECONDS,
                                    ANALYSIS_BEGIN + release_interval * INTERVAL_SECONDS)
        for period, (control_part, base_part) in [
                ("all", (control_frame, base_frame)),
                ("act", (control_frame[(control_frame.intervalbegin >= active_begin)
                                       & (control_frame.intervalbegin < active_end)],
                         base_frame[(base_frame.intervalbegin >= active_begin)
                                    & (base_frame.intervalbegin < active_end)]))]:
            control_volume_by_link = control_part.groupby("roadID").VehPassed.sum()
            base_volume_by_link = base_part.groupby("roadID").VehPassed.sum()
            if period == "all":
                for edge in set(control_volume_by_link.index) | set(base_volume_by_link.index):
                    link_totals[edge][0] += float(base_volume_by_link.get(edge, 0.0))
                    link_totals[edge][1] += float(control_volume_by_link.get(edge, 0.0))
            for row in vds_rows:
                edge = row["edge_id"].strip()
                vds_key = (row["vds_id"], period)
                vds_pairs[vds_key].append((float(base_volume_by_link.get(edge, 0.0)),
                                           float(control_volume_by_link.get(edge, 0.0))))
        print(f"    {scenario_id} ↔ {base_scenario_id}  통제구간 {active_begin}~{active_end}  "
              f"링크 {len(control_volume_by_link):,}")

    # ── VDS 지점별
    rows = []
    print(f"\n[4] VDS 지점별 변화율  (C37 통제 6런 합계 기준)")
    print(f"{'VDS':11s} {'거리m':>7s} {'무통제':>9s} {'통제':>9s} {'변화':>9s} "
          f"{'변화%':>8s} │ {'활성구간 변화%':>13s}")
    for row in sorted(vds_rows, key=lambda item: item["dist_c37"]):
        vds_name = row["vds_id"]
        all_pairs = vds_pairs.get((vds_name, "all"), [])
        active_pairs = vds_pairs.get((vds_name, "act"), [])
        if not all_pairs:
            continue
        base_volume = sum(item[0] for item in all_pairs)
        control_volume = sum(item[1] for item in all_pairs)
        base_active = sum(item[0] for item in active_pairs)
        control_active = sum(item[1] for item in active_pairs)
        percent_all = ((control_volume - base_volume) / base_volume * 100
                       if base_volume > 0 else float("nan"))
        percent_active = ((control_active - base_active) / base_active * 100
                          if base_active > 0 else float("nan"))
        flag = ""
        if abs(percent_all) >= args.noise or (percent_active == percent_active
                                              and abs(percent_active) >= args.noise):
            flag = "  ★ 대조 후보"
        if vds_name.startswith(("VDS0017", "VDS0018", "VDS0023")):
            flag += "  [통제기간 자료 확보 가능]"
        print(f"{vds_name:11s} {row['dist_c37']:7.0f} {base_volume:9.0f} {control_volume:9.0f} "
              f"{control_volume-base_volume:+9.0f} "
              f"{percent_all:+8.2f} │ {percent_active:+13.2f}{flag}")
        rows.append(dict(vds_id=vds_name, gu=row.get("gu", ""), edge_id=row["edge_id"],
                         dist_c37_m=round(row["dist_c37"], 0),
                         base_veh=round(base_volume, 1), ctl_veh=round(control_volume, 1),
                         diff_veh=round(control_volume - base_volume, 1),
                         change_pct=round(percent_all, 3),
                         change_pct_active=(None if percent_active != percent_active
                                            else round(percent_active, 3)),
                         event_data_available=int(vds_name.startswith(
                             ("VDS0017", "VDS0018", "VDS0023")))))

    # ── 거리대별 (전 링크)
    print(f"\n[5] 효과의 공간 범위 — 전 링크를 C37 거리로 구간화")
    print(f"    (VDS 가 아닌 네트워크 전체 링크. 좌표는 VDS 지점만 있으므로")
    print(f"     여기서는 VDS 지점만으로 근사한다)")
    distance_bins = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000),
                     (4000, 5000), (5000, 99999)]
    band_rows = []
    print(f"    {'거리대':>12s} {'지점':>4s} {'무통제':>10s} {'통제':>10s} {'변화%':>8s}")
    for low, high in distance_bins:
        selected = [row for row in rows if low <= row["dist_c37_m"] < high]
        if not selected:
            continue
        base_volume = sum(item["base_veh"] for item in selected)
        control_volume = sum(item["ctl_veh"] for item in selected)
        band_percent = ((control_volume - base_volume) / base_volume * 100
                        if base_volume > 0 else float("nan"))
        label = f"{low//1000}~{high//1000}km" if high < 99999 else f"{low//1000}km+"
        print(f"    {label:>12s} {len(selected):4d} {base_volume:10.0f} "
              f"{control_volume:10.0f} {band_percent:+8.2f}")
        band_rows.append(dict(band=label, n_vds=len(selected), base_veh=round(base_volume, 1),
                              ctl_veh=round(control_volume, 1),
                              change_pct=round(band_percent, 3)))

    # ── 판정
    candidates = [row for row in rows if abs(row["change_pct"] or 0) >= args.noise
                  or abs(row["change_pct_active"] or 0) >= args.noise]
    event_rows = [row for row in rows if row["event_data_available"]]
    print(f"\n[6] 판정  (잡음 문턱 ±{args.noise:.0f}%)")
    print(f"    문턱 초과 지점 {len(candidates)}/{len(rows)}개")
    if candidates:
        print(f"      {' '.join(row['vds_id'] for row in candidates)}")
    print(f"\n    통제기간 자료 확보 가능한 3지점")
    any_detectable = False
    for row in event_rows:
        detectable = (abs(row["change_pct"] or 0) >= args.noise
                      or abs(row["change_pct_active"] or 0) >= args.noise)
        any_detectable |= detectable
        print(f"      {row['vds_id']:11s} {row['dist_c37_m']:6.0f}m  "
              f"전구간 {row['change_pct']:+7.2f}%  활성 "
              f"{row['change_pct_active'] if row['change_pct_active'] is not None else float('nan'):+7.2f}%"
              f"  {'실측 대조 가능' if detectable else '잡음에 묻힘'}")
    print()
    if any_detectable:
        print("    → 이 지점들로 실측 대조가 성립함. 통제 전/중 VDS 자료를 받으면 됨.")
    else:
        print("    → 세 지점 모두 문턱 미만. 실측 대조로는 판별 불가.")
        if candidates:
            print(f"      대신 {candidates[0]['vds_id']}({candidates[0]['dist_c37_m']:.0f}m) 등의")
            print(f"      통제기간 자료를 구할 수 있는지 문의할 것.")

    os.makedirs(args.outdir, exist_ok=True)
    suffix = "" if args.direction == "all" else f"_{args.direction}"
    for file_name, out_rows in [(f"c37_vds_effect{suffix}.csv", rows),
                                (f"c37_distance_bins{suffix}.csv", band_rows)]:
        if out_rows:
            out_path = os.path.join(args.outdir, file_name)
            with io.open(out_path, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
                writer.writeheader()
                writer.writerows(out_rows)
            print(f"\n    {out_path}  {len(out_rows)}행")


if __name__ == "__main__":
    main()
