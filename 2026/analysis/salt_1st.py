# -*- coding: utf-8 -*-
"""
SALT PeriodicOutput 분석 (1차): 우회 증가 검정과 방향축 검정.

배경
  실측 대조 대상 VDS(대학로·둔산대로·한밭대로)는 통제 도로가 아니라 우회 간선에
  있다. 따라서 실측에서 기대하는 부호는 증가(+)다. 반면 인수인계 문서에 기록된 시뮬
  감쇠 곡선은 모든 거리대에서 음수다. 이 스크립트는 그 불일치가 실재하는지,
  즉 SALT 가 통제 시 우회 증가를 만드는지를 기존 시뮬 출력만으로 판정한다.

입력
  --dir       : 시나리오별 PeriodicOutput CSV 가 있는 폴더.
                파일명 끝의 "_<번호>_PeriodicOutput.csv" 로 시나리오 번호를 읽는다.
  --manifest  : 시나리오 목록. 통제 여부, route_id, 통제 구간(corr_id), 방향,
                규모 등급, 개시·해제 인터벌, train/val 구분을 읽는다.
                옛 시나리오 번호 체계를 쓰므로 DATA_ROOT 의 manifest.csv 가 기본값이다.
  --corridors : 구간별 통제 링크 목록 (links_one = 단방향, links_both = 양방향).
  --vds2link  : VDS 와 링크(edge_id) 대응표.
  --nodeids   : 그래프 노드 순서 = 링크 id 목록. VDS 링크가 그래프에 있는지 거르는 데 쓴다.
  --limit     : 0 이 아니면 앞에서부터 그 개수의 통제 시나리오만 처리한다 (동작 확인용).

처리 순서
  1. 첫 PeriodicOutput 파일의 roadID 순서로 링크 색인을 만든다.
  2. 무통제 시나리오(route 마다 1개, 약 90개)를 모두 메모리에 올린다 (약 160 MB).
  3. 통제 시나리오(약 216개)를 하나씩 읽어 같은 route 의 무통제 시나리오와 차분한다.
     메모리에는 1개씩만 올리므로 최대 사용량은 약 200 MB 다.
     활성 국면은 onset_interval 부터 release_interval 직전까지이며, 해제가 없거나
     학습 구간(07:00~10:00) 밖이면 10:00 에서 자른다.
     A. 우회 증가 검정
        통제 링크 자체(자명하게 감소)를 뺀 나머지 링크의 VehPassed 차분에서
        증가 총량·감소 총량과 증가·감소 링크 수를 센다. 링크 증감 판정은
        활성 국면 전체를 합산한 뒤 --eps 임계를 적용한다 (셀 단위로 세면
        인터벌 수만큼 부풀려지기 때문). 회수율 = 증가 총량 / |통제 링크에서 사라진 양|.
     B. 방향축 검정
        C05·C06·C11·C17 의 VDS 양방향 쌍 링크에서, 단방향 통제 시
        evacuation 대상에 포함되지 않은 반대 방향 링크가 얼마나 반응하는지
        인터벌별로 기록한다.
     C. 상위 변동 링크
        시나리오별 증가·감소 상위 --topn 링크. 우회 경로 식별용.
  4. D. 무통제 기저 시계열
     그래프에 있는 VDS 링크에 대해 무통제 시나리오 전체의 인터벌별 평균·표준편차를
     구한다. 실측 대조(GEH)에 쓴다.
  5. 콘솔에 우회 증가 검정 요약(증가·감소 링크 수, 총량, 회수율의 중위값)을 출력한다.
     회수율이 0 에 가까우면 SALT 는 우회 증가를 만들지 않는 것이며,
     우회 간선 VDS 와의 정량 대조는 부호가 반대로 나온다.

출력 (--outdir)
  A_diversion_summary.csv : 통제 시나리오별 우회 증가 검정 요약
  B_direction_test.csv    : 방향축 쌍 링크의 인터벌별 무통제·통제 값
  C_top_links.csv         : 시나리오별 증가·감소 상위 링크
  D_vds_baseline.csv      : VDS 링크의 무통제 기저 시계열 통계
"""

import argparse
import csv
import io
import os
import sys
import time

import numpy as np

import config
from common.file_io import build_link_index, find_scenario_files, read_periodic


SIMULATION_BEGIN, INTERVAL_SECONDS = 25200, 600    # 시뮬 시작 시각, 인터벌 길이
SIMULATION_INTERVALS = 24                          # 25200~39600 → 24개 인터벌
TRAIN_INTERVALS = 18                               # 학습 구간 0~17 (07:00~10:00)

# 방향축 검정 대상 — VDS 양방향 쌍이 놓인 구간
DIRECTION_PAIRS = {
    "C05": ("VDS0089_N", "-564108423", "VDS0089_S", "564108423"),
    "C06": ("VDS0093", "-563101624", "VDS0094", "563101624"),
    "C11": ("VDS0017_E", "563103329", "VDS0017_W", "-563103329"),
    "C17": ("VDS0030", "-564108317", "VDS0031", "564108317"),
}


# ─────────────────────────────────────────────────────────────
def load_manifest(path):
    """manifest CSV 를 읽어 시나리오 행 목록을 돌려준다.

    scenario_id 가 빈 행은 버린다. 각 행에 시나리오 번호(num)를 더하고,
    is_control 은 bool, onset_interval·release_interval 은 정수로 바꾼다.
    """
    with io.open(path, encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("scenario_id")]
    for row in rows:
        row["num"] = int(row["scenario_id"].split("_")[1])
        row["is_control"] = row["is_control"] == "1"
        row["onset_interval"] = int(row["onset_interval"])
        row["release_interval"] = int(row["release_interval"])
    return rows


# ─────────────────────────────────────────────────────────────
def main():
    """인자를 읽고 우회 증가·방향축 검정을 수행해 결과 CSV 를 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="scenarios 폴더")
    parser.add_argument("--manifest", default=config.data_path("manifest.csv"))
    parser.add_argument("--corridors", default=config.data_path("corridors.csv"))
    parser.add_argument("--vds2link", default=config.data_path("vds2stdlink.csv"))
    parser.add_argument("--nodeids", default=config.NODE_IDS_PATH)
    parser.add_argument("--outdir", default=config.output_path("analysis_out"))
    parser.add_argument("--limit", type=int, default=0, help="통제 시나리오 처리 개수 제한")
    parser.add_argument("--topn", type=int, default=30, help="상위 변동 링크 개수")
    parser.add_argument("--eps", type=float, default=0.5,
                        help="증감 판정 임계 (VehPassed, 대/인터벌)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start_time = time.time()

    scenario_files = find_scenario_files(args.dir)
    print(f"[준비] PeriodicOutput 파일 {len(scenario_files)}개 발견")
    if not scenario_files:
        sys.exit("파일 없음. --dir 확인")

    manifest = load_manifest(args.manifest)
    baseline_of_route = {row["route_id"]: row["num"]
                         for row in manifest if not row["is_control"]}
    control_rows = [row for row in manifest if row["is_control"]]
    print(f"[준비] 무통제 {len(baseline_of_route)}개 / 통제 {len(control_rows)}개")

    link_index, link_ids = build_link_index(scenario_files[min(scenario_files)])
    n_links = len(link_index)
    print(f"[준비] 보고 링크 {n_links}개")

    # 구간별 통제 링크
    with io.open(args.corridors, encoding="utf-8-sig") as handle:
        corridors = {row["corr_id"]: row for row in csv.DictReader(handle) if row.get("corr_id")}

    # ── 무통제 상주 적재
    baseline_numbers = sorted(set(baseline_of_route.values()))
    print(f"\n[1] 무통제 {len(baseline_numbers)}개 적재 중 ...")
    baselines = {}
    for k, scenario_number in enumerate(baseline_numbers):
        if scenario_number not in scenario_files:
            print(f"    [!] Scenario_{scenario_number} 파일 없음")
            continue
        baselines[scenario_number] = read_periodic(scenario_files[scenario_number], link_index)
        if (k + 1) % 15 == 0:
            print(f"    {k+1}/{len(baseline_numbers)}  ({time.time()-start_time:.0f}s)")
    memory_mb = sum(value.nbytes for value in baselines.values()) / 1e6
    print(f"[1] 완료. 메모리 {memory_mb:.0f} MB")

    # ── 통제 스트리밍
    selected_controls = control_rows[: args.limit] if args.limit else control_rows
    print(f"\n[2] 통제 {len(selected_controls)}개 처리 중 ...")

    summary_rows = []       # 시나리오별 요약
    top_link_rows = []      # 상위 변동 링크
    direction_rows = []     # 방향축 검정

    # 방향축 대상 링크의 색인
    direction_targets = {}
    for corridor_id, (vds_a, link_a, vds_b, link_b) in DIRECTION_PAIRS.items():
        if link_a in link_index and link_b in link_index:
            direction_targets[corridor_id] = (vds_a, link_a, link_index[link_a],
                                              vds_b, link_b, link_index[link_b])
        else:
            print(f"    [!] {corridor_id} 방향축 링크 미보고: "
                  f"{link_a if link_a not in link_index else ''} "
                  f"{link_b if link_b not in link_index else ''}")

    for k, row in enumerate(selected_controls):
        scenario_number = row["num"]
        baseline_number = baseline_of_route.get(row["route_id"])
        if scenario_number not in scenario_files or baseline_number not in baselines:
            continue

        current = read_periodic(scenario_files[scenario_number], link_index)
        delta = current - baselines[baseline_number]

        onset = max(0, row["onset_interval"])
        release = row["release_interval"]
        release = TRAIN_INTERVALS if release < 0 or release > TRAIN_INTERVALS else release
        if release <= onset:
            release = TRAIN_INTERVALS
        active_window = slice(onset, release)       # 활성 국면

        delta_veh = delta[:, active_window, 0]      # VehPassed 차분
        baseline_veh = baselines[baseline_number][:, active_window, 0]

        # 통제 링크 자체는 제외 (자명하게 감소)
        control_links = (set(corridors[row["corr_id"]]["links_both"].split())
                         if row["corr_id"] in corridors else set())
        outside_control = np.ones(n_links, dtype=bool)
        for control_link in control_links:
            if control_link in link_index:
                outside_control[link_index[control_link]] = False

        delta_outside = delta_veh[outside_control]
        sum_positive = float(delta_outside[delta_outside > 0].sum())
        sum_negative = float(delta_outside[delta_outside < 0].sum())
        # 링크 단위 증감 판정 — 활성 국면 전체를 합산한 뒤 임계 적용.
        # (셀 단위로 세면 인터벌 수만큼 부풀려짐)
        link_totals = delta_outside.sum(axis=1)
        n_links_up = int((link_totals > args.eps).sum())
        n_links_down = int((link_totals < -args.eps).sum())

        # 통제 링크에서 사라진 통행량
        control_link_delta = (float(delta_veh[~outside_control].sum())
                              if (~outside_control).any() else 0.0)

        summary_rows.append({
            "scenario_id": row["scenario_id"], "corr_id": row["corr_id"],
            "direction": row["direction"], "size_class": row["size_class"],
            "split": row["split_location"],
            "onset_interval": onset, "release_interval": release,
            "n_active_int": release - onset,
            "base_total_veh": f"{float(baseline_veh[outside_control].sum()):.0f}",
            "ctl_link_delta": f"{control_link_delta:.1f}",
            "sum_pos": f"{sum_positive:.1f}", "sum_neg": f"{sum_negative:.1f}",
            "net_delta": f"{sum_positive + sum_negative:.1f}",
            "n_link_up": n_links_up, "n_link_down": n_links_down,
            # 회수율: 통제 링크에서 사라진 양 대비 다른 링크에서 늘어난 양
            "recovery_pct": f"{(sum_positive / abs(control_link_delta) * 100) if control_link_delta < 0 else float('nan'):.1f}",
        })

        # 상위 변동 링크
        outside_rows = np.where(outside_control)[0]
        for sign, order in (("up", np.argsort(-link_totals)), ("down", np.argsort(link_totals))):
            for j in order[: args.topn]:
                value = float(link_totals[j])
                if (sign == "up" and value <= args.eps) or (sign == "down" and value >= -args.eps):
                    break
                link_row = outside_rows[j]
                top_link_rows.append({
                    "scenario_id": row["scenario_id"], "corr_id": row["corr_id"],
                    "direction": row["direction"], "sign": sign,
                    "link_id": link_ids[link_row],
                    "delta_veh": f"{value:.1f}",
                    "base_veh": f"{float(baseline_veh[j].sum()):.1f}",
                    "pct": f"{(value / float(baseline_veh[j].sum()) * 100) if baseline_veh[j].sum() > 0 else float('nan'):.1f}",
                })

        # 방향축 검정 — 해당 구간일 때만
        if row["corr_id"] in direction_targets:
            vds_a, link_a, row_a, vds_b, link_b, row_b = direction_targets[row["corr_id"]]
            for pair_vds_id, link_id, link_row in ((vds_a, link_a, row_a), (vds_b, link_b, row_b)):
                in_evacuation = link_id in (corridors[row["corr_id"]]["links_one"].split()
                                            if row["direction"] == "단방향"
                                            else corridors[row["corr_id"]]["links_both"].split())
                for interval in range(SIMULATION_INTERVALS):
                    direction_rows.append({
                        "scenario_id": row["scenario_id"], "corr_id": row["corr_id"],
                        "direction": row["direction"], "vds_id": pair_vds_id, "link_id": link_id,
                        "in_evacuation": int(in_evacuation),
                        "interval": interval,
                        "phase": ("사전" if interval < onset else
                                  "활성" if interval < release else "해제후"),
                        "base_veh": f"{baselines[baseline_number][link_row, interval, 0]:.2f}",
                        "ctl_veh": f"{current[link_row, interval, 0]:.2f}",
                        "base_spd": f"{baselines[baseline_number][link_row, interval, 1]:.2f}",
                        "ctl_spd": f"{current[link_row, interval, 1]:.2f}",
                        "base_q": f"{baselines[baseline_number][link_row, interval, 2]:.2f}",
                        "ctl_q": f"{current[link_row, interval, 2]:.2f}",
                    })

        if (k + 1) % 20 == 0:
            print(f"    {k+1}/{len(selected_controls)}  ({time.time()-start_time:.0f}s)")

    # ── 무통제 기저 시계열 (VDS 링크)
    print("\n[3] VDS 링크 무통제 기저 시계열 추출 ...")
    node_ids = {str(node_id).strip()
                for node_id in np.load(args.nodeids, allow_pickle=True).ravel().tolist()}
    with io.open(args.vds2link, encoding="utf-8-sig") as handle:
        vds_link_table = [row for row in csv.DictReader(handle) if row.get("vds_id")]
    vds_links = [(row["vds_id"], row["edge_id"].strip()) for row in vds_link_table
                 if row["edge_id"].strip() in node_ids and row["edge_id"].strip() in link_index]
    print(f"    대상 VDS 링크 {len(vds_links)}개")

    vds_rows = []
    for vds_id, link_id in vds_links:
        link_row = link_index[link_id]
        for interval in range(SIMULATION_INTERVALS):
            # 무통제 런 x 특성
            run_values = np.array([baselines[run_number][link_row, interval, :]
                                   for run_number in baselines])
            vds_rows.append({
                "vds_id": vds_id, "link_id": link_id, "interval": interval,
                "time": time.strftime("%H:%M", time.gmtime(SIMULATION_BEGIN + interval * INTERVAL_SECONDS)),
                "veh_mean": f"{run_values[:, 0].mean():.3f}",
                "veh_std": f"{run_values[:, 0].std():.3f}",
                "spd_mean": f"{run_values[:, 1].mean():.2f}",
                "spd_std": f"{run_values[:, 1].std():.2f}",
                "q_mean": f"{run_values[:, 2].mean():.2f}",
                "n_runs": len(baselines),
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

    print(f"\n[4] 저장 → {args.outdir}")
    write_csv("A_diversion_summary.csv", summary_rows)
    write_csv("B_direction_test.csv", direction_rows)
    write_csv("C_top_links.csv", top_link_rows)
    write_csv("D_vds_baseline.csv", vds_rows)

    # ── 콘솔 요약
    if summary_rows:
        positive_sums = np.array([float(summary["sum_pos"]) for summary in summary_rows])
        negative_sums = np.array([float(summary["sum_neg"]) for summary in summary_rows])
        links_up = np.array([summary["n_link_up"] for summary in summary_rows])
        links_down = np.array([summary["n_link_down"] for summary in summary_rows])
        recovery_rates = np.array([float(summary["recovery_pct"]) for summary in summary_rows])
        print("\n  ── 우회 증가 검정 요약 (활성 국면, 통제 링크 제외) ──")
        print(f"    증가 링크 수   중위 {np.median(links_up):.0f}   최대 {links_up.max()}")
        print(f"    감소 링크 수   중위 {np.median(links_down):.0f}   최대 {links_down.max()}")
        print(f"    증가 총량      중위 {np.median(positive_sums):.0f} 대")
        print(f"    감소 총량      중위 {np.median(negative_sums):.0f} 대")
        print(f"    회수율         중위 {np.nanmedian(recovery_rates):.1f} %")
        print("\n    회수율이 0에 가까우면 SALT는 우회 증가를 만들지 않는 것이며,")
        print("    우회 간선 VDS와의 정량 대조는 부호가 반대로 나옴.")

    print(f"\n[완료] {time.time()-start_time:.0f}초")


if __name__ == "__main__":
    main()