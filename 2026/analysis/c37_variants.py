# -*- coding: utf-8 -*-
"""
C37 통제 런을 진단한다. 통제가 성립했는지와 과대 차단이 있는지를 링크 단위로 판별한다.

배경
  C37(천변고속화도로) 통제 시나리오를 여러 변형으로 돌렸을 때, 어느 변형이
  실제 사건에서 관측된 VDS0089 이중차분(상행 −2.46%, 하행 +6.81%, 순효과
  −9.27%p)에 가까운지, 그리고 통제가 본선을 실제로 막았는지 확인한다.

판정 기준 (2026-08-26 개정)
  과대 차단의 지표는 '어느 링크가' 가 아니라 '얼마나 멀리' 다.
    · 통제 회랑에 급전받는 인접 이면도로가 무너지는 것은 물리적으로 옳다.
      564115957 은 471 m · 1차로 · 60 km/h 인데 무통제에서 1.48 km/h 로
      정체돼 있다. 대안 경로라면 통제 시 늘어야 하는데 줄었으므로
      회랑에 종속된 링크다. 따라서 "병행 간선 −20% 이내" 기준은 폐기했다.
    · 반면 수 km 떨어진 링크가 무너지면 그것은 과대 차단이다.
      --far 로 지정한 원거리 지점으로 판정한다.

  주의 — 순효과를 실측에 맞추려고 통제 범위를 조절하면 검증이 아니라 피팅이다.
        통제 범위는 실제 자료로만 정한다.

입력
  --base   무통제 PeriodicOutput CSV
  --run    통제 런. "이름=파일" 형식으로 여러 번 지정한다
  --watch  추가 감시 링크. "edge=설명" 또는 "edge". 음수 부호로 시작하는 링크는
           --watch=-5641... 처럼 등호로 붙여야 argparse 가 옵션으로 오인하지 않는다
  --far    원거리 감시 링크. 기본은 VDS0088, VDS0029, VDS0020 지점 링크

처리 순서
  모든 값은 07:00~10:00 PeriodicOutput 의 링크별 VehPassed 합을 기준으로 한다.
  1. 감시 링크(본선, 진입로, 인접 이면도로, VDS 지점 링크)별로 런마다
     무통제 대비 통행량 변화율을 출력한다.
  2. VDS0089 상행(처리)·하행(대조) 변화율의 차이로 이중차분 순효과를 구하고
     실측 순효과와의 차이를 계산한다.
  3. 판정: 본선 감소가 20% 미만이면 통제 미성립, --far 링크 중 20% 넘게
     줄어든 곳이 있으면 원거리 붕괴로 표시한다. 실측 순효과에 가장 가까운 런도 고른다.
  4. --speed 를 주면 통행량 가중 평균속도로 같은 변화율과 이중차분을 계산한다.
     통행량과 독립인 두 번째 검증 축이다.
  5. --top 이 0 보다 크면 런마다 통행량 감소량 상위 링크를 나열하고,
     통제 대상이 아닌데 50% 넘게 줄어든 링크를 과대 차단 의심으로 표시한다.

출력
  --out CSV  런별 이중차분 결과 (변형, 상행_pct, 하행_pct, 순효과_pctp, 실측대비_pctp,
             본선_pct, 병행간선_pct, 진입로_pct, --speed 를 주면 속도 열 추가)
"""

import argparse
import io
import os

import pandas as pd

import config

ANALYSIS_BEGIN, ANALYSIS_END = 25200, 36000
DID_TREATED_EDGE, DID_COMPARISON_EDGE = "-564108423", "564108423"   # VDS0089 상행 / 하행
MAINLINE_EDGE = "-564101882"
WATCH_LINKS = [(MAINLINE_EDGE, "본선 (통제 대상)"), ("-564108144", "진입로 · 주입 출발지"),
               ("564113817", "북서 간선"), ("564115957", "병행 간선"),
               ("-564115955", "병행 간선 유출"), (DID_TREATED_EDGE, "VDS0089 상행"),
               (DID_COMPARISON_EDGE, "VDS0089 하행")]
OBSERVED_TREATED_PCT, OBSERVED_COMPARISON_PCT = -2.46, 6.81     # 실측 변화율(%)
OBSERVED_DID_PCTP = OBSERVED_TREATED_PCT - OBSERVED_COMPARISON_PCT

# 대전시 자료로 확인된 실제 통제 링크 17개. 상위 목록에서 '통제 대상' 표시용.
CONTROLLED_EDGES = {"-564101868", "-564101882", "-564107238", "-564108144", "-564108206",
                    "-564111849", "-564115913", "-564120280", "564101793", "564101831",
                    "564101835", "564107236", "564107994", "564108142", "564108143",
                    "564111851", "564120277"}
# c37_vds_effect 에서 -74% 로 붕괴한 지점 (VDS0088, 3,658 m). 기본 감시 대상.
WATCH_LINKS.append(("-563103382", "VDS0088 (3.7km)"))


def load_link_volume(path):
    """PeriodicOutput CSV 에서 링크별 07:00~10:00 VehPassed 합을 읽는다.

    "simulation" 집계 행은 빼고, roadID 를 색인으로 하는 Series 를 돌려준다.
    """
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID", "VehPassed"],
                        dtype={"roadID": str}, low_memory=False)
    frame = frame[(frame.roadID != "simulation") & (frame.intervalbegin >= ANALYSIS_BEGIN)
                  & (frame.intervalbegin < ANALYSIS_END)]
    return frame.groupby("roadID").VehPassed.sum()


def load_link_speed(path):
    """링크별 07:00~10:00 통행량 가중 평균 속도를 계산해 roadID 색인 Series 로 돌려준다.

    통행량 합이 0 인 링크는 AverageSpeed 단순 평균으로 채운다.

    단순 평균을 쓰면 통행이 거의 없는 인터벌(자유속도에 가까움)이 혼잡
    인터벌과 같은 무게를 가져 왜곡된다. VDS 실측 쪽 validation/vds_did.py 와 같은
    가중 방식이어야 두 값을 비교할 수 있다.
    """
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID", "VehPassed",
                                       "AverageSpeed"],
                        dtype={"roadID": str}, low_memory=False)
    frame = frame[(frame.roadID != "simulation") & (frame.intervalbegin >= ANALYSIS_BEGIN)
                  & (frame.intervalbegin < ANALYSIS_END)]
    frame["num"] = frame.VehPassed * frame.AverageSpeed
    grouped = frame.groupby("roadID")
    weighted_sum, volume, plain_mean = (grouped.num.sum(), grouped.VehPassed.sum(),
                                        grouped.AverageSpeed.mean())
    return (weighted_sum / volume.where(volume > 0)).fillna(plain_mean)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="무통제 PeriodicOutput")
    parser.add_argument("--run", action="append", default=[],
                        help="이름=파일 형식. 여러 번 지정")
    parser.add_argument("--out", default=config.output_path("c37_variants.csv"))
    parser.add_argument("--watch", action="append", default=[],
                        help="추가 감시 링크. 'edge=설명' 또는 'edge'. 여러 번 지정")
    parser.add_argument("--top", type=int, default=15,
                        help="감소량 상위 N개 링크를 출력 (과대 차단 진단)")
    parser.add_argument("--min-base", type=float, default=500.0,
                        help="상위 목록에 넣을 무통제 통행량 하한")
    parser.add_argument("--speed", action="store_true",
                        help="통행량 가중 평균속도의 변화율·이중차분도 함께 계산")
    parser.add_argument("--far", action="append",
                        default=["-563103382", "564102777", "564116752"],
                        help="원거리 감시 링크. 여기가 -20%% 아래면 과대 차단. "
                             "기본 VDS0088(3.7km)·VDS0029(2.2km)·VDS0020(2.3km)")
    args = parser.parse_args()
    watched_edges = {edge for edge, _ in WATCH_LINKS}
    for watch_spec in args.watch:
        edge, _, description = watch_spec.partition("=")
        edge = edge.strip()
        if edge and edge not in watched_edges:            # 중복 출력 방지
            watched_edges.add(edge)
            WATCH_LINKS.append((edge, (description.strip() or "추가 감시")))

    base_volumes = load_link_volume(args.base)
    run_volumes = {}
    for run_spec in args.run:
        if "=" not in run_spec:
            raise SystemExit(f"--run 형식 오류: {run_spec}  (이름=파일)")
        run_label, run_path = run_spec.split("=", 1)
        if not os.path.exists(run_path):
            print(f"  [!] 없음: {run_path}")
            continue
        run_volumes[run_label] = load_link_volume(run_path)
    if not run_volumes:
        raise SystemExit("읽은 통제 런이 없습니다.")

    print(f"무통제 {os.path.basename(args.base)}  링크 {len(base_volumes):,}  "
          f"총 {base_volumes.sum():,.0f}대\n")

    def volume_change_pct(volumes, edge):
        """통제 런 통행량 volumes 에서 링크 edge 의 무통제 대비 변화율(%)을 돌려준다.

        무통제 통행량이 0 이면 nan 을 돌려준다.
        """
        base_value = float(base_volumes.get(edge, 0))
        control_value = float(volumes.get(edge, 0))
        return (control_value - base_value) / base_value * 100 if base_value > 0 else float("nan")

    # ── 링크별 변화율
    run_names = list(run_volumes)
    print("[1] 링크별 변화율 (%)")
    print(f"  {'엣지':14s} {'설명':20s} {'무통제':>8s} " +
          "".join(f"{run_name:>10s}" for run_name in run_names))
    for edge, description in WATCH_LINKS:
        base_value = float(base_volumes.get(edge, 0))
        if base_value <= 0:
            continue
        print(f"  {edge:14s} {description:20s} {base_value:8,.0f} " +
              "".join(f"{volume_change_pct(run_volumes[run_name], edge):+10.2f}"
                      for run_name in run_names))

    # ── 이중차분
    print(f"\n[2] VDS0089 이중차분")
    print(f"  {'판':8s} {'상행':>9s} {'하행':>9s} {'순효과':>10s} "
          f"{'실측 대비':>10s} {'본선 감소':>10s}")
    rows = []
    for run_name in run_names:
        treated_pct, comparison_pct = (volume_change_pct(run_volumes[run_name], DID_TREATED_EDGE),
                                       volume_change_pct(run_volumes[run_name], DID_COMPARISON_EDGE))
        did_pctp = treated_pct - comparison_pct
        mainline_pct = volume_change_pct(run_volumes[run_name], MAINLINE_EDGE)
        gap_pctp = did_pctp - OBSERVED_DID_PCTP
        print(f"  {run_name:8s} {treated_pct:+9.2f} {comparison_pct:+9.2f} {did_pctp:+10.2f} "
              f"{gap_pctp:+10.2f} {mainline_pct:+10.2f}")
        rows.append(dict(변형=run_name, 상행_pct=round(treated_pct, 2),
                         하행_pct=round(comparison_pct, 2),
                         순효과_pctp=round(did_pctp, 2), 실측대비_pctp=round(gap_pctp, 2),
                         본선_pct=round(mainline_pct, 2),
                         병행간선_pct=round(volume_change_pct(run_volumes[run_name], "564115957"), 2),
                         진입로_pct=round(volume_change_pct(run_volumes[run_name], "-564108144"), 2)))
    print(f"  {'실측':8s} {OBSERVED_TREATED_PCT:+9.2f} {OBSERVED_COMPARISON_PCT:+9.2f} "
          f"{OBSERVED_DID_PCTP:+10.2f} "
          f"{0.0:+10.2f} {'—':>10s}")

    # ── 판정
    #    인접 이면도로의 붕괴는 정상일 수 있으므로 거리로 판정한다. 모듈 docstring 참조.
    print(f"\n[3] 판정")
    far_edges = [edge for edge in (args.far or []) if edge]
    closest = min(rows, key=lambda row: abs(row["실측대비_pctp"]))
    for run_name, result in zip(run_names, rows):
        far_change = {edge: volume_change_pct(run_volumes[run_name], edge) for edge in far_edges
                      if float(base_volumes.get(edge, 0)) > 0}
        collapsed_far = {edge: far_pct for edge, far_pct in far_change.items() if far_pct <= -20}
        verdicts = []
        if result["본선_pct"] > -20:
            verdicts.append("본선 통제 미성립")
        if collapsed_far:
            verdicts.append(f"원거리 붕괴 {sorted(collapsed_far)}")
        print(f"  {result['변형']:8s} 본선 {result['본선_pct']:+7.2f}%   원거리 "
              + " ".join(f"{edge}:{far_pct:+.1f}%" for edge, far_pct in far_change.items())
              + f"  순효과 {result['순효과_pctp']:+7.2f}%p  "
              + ("· ".join(verdicts) if verdicts else "✔ 통제 성립 · 원거리 정상"))
        if not far_change:
            print(f"  {'':8s}[주의] --far 링크가 무통제 자료에 없습니다. 판정 근거 없음")
    print(f"\n  실측 순효과 {OBSERVED_DID_PCTP:+.2f}%p 에 가장 가까운 판: "
          f"{closest['변형']} ({closest['순효과_pctp']:+.2f}%p, 차이 {closest['실측대비_pctp']:+.2f}%p)")
    print(f"  주의 — 순효과를 실측에 맞추려고 통제 범위를 조절하면 검증이 아니라")
    print(f"        피팅이다. 통제 범위는 실제 자료로만 정한다.")

    # ── 속도 — 통행량과 독립인 두 번째 검증 축
    if args.speed:
        base_speed = load_link_speed(args.base)
        run_speeds = {}
        for run_spec in args.run:
            run_label, run_path = run_spec.split("=", 1)
            if os.path.exists(run_path):
                run_speeds[run_label] = load_link_speed(run_path)

        def speed_change_pct(speeds, edge):
            """통제 런 속도 speeds 에서 링크 edge 의 무통제 대비 속도 변화율(%)을 돌려준다.

            무통제 속도가 없거나 0 이면 nan 을 돌려준다.
            """
            base_value = float(base_speed.get(edge, float("nan")))
            control_value = float(speeds.get(edge, float("nan")))
            return ((control_value - base_value) / base_value * 100
                    if base_value == base_value and base_value > 0 else float("nan"))

        print(f"\n[3s] 속도 변화율 (%, 통행량 가중)")
        print(f"  {'엣지':14s} {'설명':20s} {'무통제':>8s} " +
              "".join(f"{run_name:>10s}" for run_name in run_names))
        for edge, description in WATCH_LINKS:
            base_value = float(base_speed.get(edge, float("nan")))
            if base_value != base_value:
                continue
            print(f"  {edge:14s} {description:20s} {base_value:8.1f} " +
                  "".join(f"{speed_change_pct(run_speeds[run_name], edge):+10.2f}"
                          for run_name in run_names if run_name in run_speeds))
        print(f"\n  속도 이중차분 (VDS0089)")
        print(f"  {'판':8s} {'상행%':>9s} {'하행%':>9s} {'순효과%p':>10s}")
        for run_name in run_names:
            if run_name not in run_speeds:
                continue
            treated_pct, comparison_pct = (speed_change_pct(run_speeds[run_name], DID_TREATED_EDGE),
                                           speed_change_pct(run_speeds[run_name], DID_COMPARISON_EDGE))
            print(f"  {run_name:8s} {treated_pct:+9.2f} {comparison_pct:+9.2f} "
                  f"{treated_pct-comparison_pct:+10.2f}")
            for row in rows:
                if row["변형"] == run_name:
                    row["상행_속도_pct"] = round(treated_pct, 2)
                    row["하행_속도_pct"] = round(comparison_pct, 2)
                    row["순효과_속도_pctp"] = round(treated_pct - comparison_pct, 2)
        print(f"\n  → 이 값을 validation/vds_did.py 의 --pred-treat-spd / --pred-ctrl-spd 에 넣으세요.")

    # ── 감소량 상위 링크 — 과대 차단 진단
    #    거리대 집계는 한 링크의 붕괴를 광역 효과로 오독하게 만든다.
    #    실제로 어떤 링크가 무너졌는지 이름으로 보아야 판별된다.
    if args.top > 0:
        print(f"\n[4] 감소량 상위 {args.top}개 링크  (무통제 {args.min_base:,.0f}대 이상)")
        controlled_set = CONTROLLED_EDGES | {MAINLINE_EDGE}
        for run_name in run_names:
            run_volume = run_volumes[run_name]
            candidates = []
            for edge in base_volumes.index:
                base_value = float(base_volumes.get(edge, 0.0))
                if base_value < args.min_base:
                    continue
                control_volume = float(run_volume.get(edge, 0.0))
                candidates.append((control_volume - base_value,
                                   (control_volume - base_value) / base_value * 100.0,
                                   edge, base_value, control_volume))
            candidates.sort()
            print(f"\n  [{run_name}]  {'엣지':16s} {'무통제':>9s} {'통제':>9s} "
                  f"{'변화':>9s} {'변화%':>8s}")
            for difference, change_percent, edge, base_value, control_volume in candidates[:args.top]:
                mark = "  ← 통제 대상" if edge in controlled_set else ""
                print(f"  {'':6s}{edge:16s} {base_value:9,.0f} {control_volume:9,.0f} "
                      f"{difference:+9,.0f} "
                      f"{change_percent:+8.2f}{mark}")
            total_loss = sum(item[0] for item in candidates if item[0] < 0)
            top_loss = sum(item[0] for item in candidates[:args.top])
            print(f"  {'':6s}상위 {args.top}개가 전체 감소량의 "
                  f"{top_loss/total_loss*100 if total_loss else 0:.1f}% "
                  f"({top_loss:,.0f} / {total_loss:,.0f}대)")
            suspicious_links = [item for item in candidates[:args.top]
                                if item[2] not in controlled_set and item[1] <= -50]
            if suspicious_links:
                print(f"  {'':6s}★ 통제 대상이 아닌데 50% 넘게 줄어든 링크 "
                      f"{len(suspicious_links)}개 — 과대 차단 의심")
                print(f"  {'':6s}  {[item[2] for item in suspicious_links]}")

    pd.DataFrame(rows).to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n  저장 {args.out}")


if __name__ == "__main__":
    main()
