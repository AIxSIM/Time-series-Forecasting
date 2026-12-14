"""
학습 전 데이터 점검.

data/loader.py 와 train/train.py 는 manifest 나 CSV 가 어긋나도 오류 없이 틀린 데이터로
학습할 수 있다. 이 스크립트는 그런 상황을 학습 전에 찾아 항목별로 OK / 문제 / 주의를 출력한다.

점검 항목
  1. manifest      : 인코딩·구분자를 자동으로 판별해 읽고, 필수 열, 시나리오 번호 연속성,
                     train/val 분포, 한 구역(corr_id)이 train 과 val 에 걸치지 않는지 본다.
  2. scenarios 폴더 : 파일명에서 scenario_id 를 뽑아 manifest 와 대조한다. 파일이 없는 행이
                     많으면 manifest 버전이 다른 것으로 보고 문제로 판정한다.
  3. delta 커버리지 : 통제 시나리오마다 같은 route 의 무통제 시나리오가 있는지 본다.
  4. 그래프        : node_ids.npy / edge_index.npy 가 있는지, manifest 의 통제 링크(loc_links)가
                     전부 그래프 안에 있는지 보고, ZONE_HOP 기준 학습 링크 수를 계산한다.
  5. 국면 분포      : onset_interval 로 사전·전이·활성 국면 윈도우 수를 미리 센다.
  6. CSV 내용      : 파일마다 분석 구간 인터벌 수, 링크 수, 중복 행을 검사하고 예상 메모리를 낸다.
                     --quick 이면 건너뛴다.

마지막에 실패·주의 목록을 요약하고, 실패가 있으면 종료 코드 1 로 끝난다.
기본 manifest 는 학습과 같은 config.MANIFEST_PATH 다.
"""
import argparse
import collections
import glob
import io
import os
import sys

import numpy as np
import pandas as pd

import config
from data.graph_utils import build_adjacency
from data.loader import scenario_id_from_path

INPUT_STEPS = config.INPUT_STEPS
HORIZON_STEPS = config.HORIZON_STEPS
EXPECTED_INTERVALS = config.N_INTERVALS
OK_MARK = "  OK"
FAIL_MARK = "  ★ 문제"
WARN_MARK = "  ! 주의"
REQUIRED_COLUMNS = {"scenario_id", "is_control", "route_id", "corr_id", "onset_interval",
                    "release_interval", "split_location", "loc_links", "direction"}
SECTION_LINE = "=" * 74


def read_manifest(path):
    """인코딩과 구분자를 자동으로 판별해 manifest 를 읽는다.

    데이터프레임, 판별한 인코딩 이름, 구분자 이름(쉼표·탭·세미콜론)을 돌려준다.
    """
    raw_bytes = io.open(path, "rb").read()
    encoding = None
    text = None
    for candidate in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            text = raw_bytes.decode(candidate)
        except UnicodeDecodeError:
            continue
        encoding = candidate
        break
    if encoding is None:
        text = raw_bytes.decode("latin-1", errors="replace")
        encoding = "latin-1(강제)"
    header = text.split("\n", 1)[0]
    delimiter = max((",", "\t", ";"), key=header.count)
    if header.count(delimiter) == 0:
        delimiter = ","
    delimiter_names = {",": "쉼표", "\t": "탭", ";": "세미콜론"}
    return pd.read_csv(io.StringIO(text), sep=delimiter), encoding, delimiter_names[delimiter]


def scenario_number(scenario_id):
    """"Scenario_<번호>" 에서 번호를 정수로 꺼낸다."""
    return int(str(scenario_id).split("_")[1])


def window_phase(window, onset):
    """윈도우 번호와 개시 인터벌로 사전·전이·활성 국면을 정한다 (train/train.py 와 같은 규칙)."""
    first_step = INPUT_STEPS + window
    last_step = INPUT_STEPS + HORIZON_STEPS - 1 + window
    if last_step < onset:
        return "사전"
    if first_step <= onset <= last_step:
        return "전이"
    return "활성"


def section(number, title):
    print("\n" + SECTION_LINE + f"\n  {number}. {title}\n" + SECTION_LINE)


def parse_args():
    parser = argparse.ArgumentParser(description="학습 전 manifest·CSV·그래프 점검")
    parser.add_argument("--manifest", default=config.MANIFEST_PATH)
    parser.add_argument("--dir", default=config.SCENARIO_DIR)
    parser.add_argument("--node-ids", default=config.NODE_IDS_PATH)
    parser.add_argument("--edge-index", default=config.EDGE_INDEX_PATH)
    parser.add_argument("--quick", action="store_true", help="CSV 내용 검사 생략")
    return parser.parse_args()


def main():
    args = parse_args()
    failures = []
    warnings = []

    def check(condition, message, hard=True):
        """조건 결과를 출력하고, 거짓이면 hard 에 따라 실패 또는 주의 목록에 넣는다."""
        if condition:
            print(f"{OK_MARK}  {message}")
        else:
            print(f"{FAIL_MARK if hard else WARN_MARK}  {message}")
            if hard:
                failures.append(message)
            else:
                warnings.append(message)
        return condition

    # ── 1. manifest
    print(SECTION_LINE + "\n  1. manifest\n" + SECTION_LINE)
    if not os.path.exists(args.manifest):
        print(f"{FAIL_MARK}  {args.manifest} 없음")
        sys.exit(1)
    manifest, encoding, delimiter_name = read_manifest(args.manifest)
    print(f"  {args.manifest}  인코딩 {encoding}  구분자 {delimiter_name}  "
          f"행 {len(manifest)}  열 {len(manifest.columns)}")
    missing_columns = REQUIRED_COLUMNS - set(manifest.columns)
    column_note = f" — 없음: {sorted(missing_columns)}" if missing_columns else ""
    if not check(not missing_columns, f"필수 열 {len(REQUIRED_COLUMNS)}개 존재" + column_note):
        sys.exit(1)
    if encoding != "utf-8-sig" or delimiter_name != "쉼표":
        warnings.append("manifest 가 UTF-8+쉼표가 아님 → train.py 의 pd.read_csv 가 실패할 수 있음")
        print(f"{WARN_MARK}  train/train.py / data/loader.py 의 pd.read_csv 는 이 형식을 못 읽습니다.")
        print(f"        manifest 를 UTF-8+쉼표로 다시 받거나 read_manifest() 를 넣으세요.")

    numbers = sorted(scenario_number(scenario_id) for scenario_id in manifest.scenario_id)
    check(numbers == list(range(min(numbers), max(numbers) + 1)),
          f"시나리오 번호 {min(numbers)}~{max(numbers)} 연속 (결번 없음)")
    n_baseline = int((manifest.is_control == 0).sum())
    n_control = int((manifest.is_control == 1).sum())
    print(f"  무통제 {n_baseline}  통제 {n_control}")
    split_counts = collections.Counter(manifest.split_location)
    print(f"  split {dict(split_counts)}")
    check({"train", "val"} <= set(split_counts), "split_location 에 train/val 모두 존재")
    splits_of_corridor = collections.defaultdict(set)
    for _, row in manifest.iterrows():
        if isinstance(row.corr_id, str) and row.corr_id:
            splits_of_corridor[row.corr_id].add(row.split_location)
    mixed = {corridor: splits for corridor, splits in splits_of_corridor.items() if len(splits) > 1}
    check(not mixed, f"구역이 train/val 양쪽에 걸치지 않음" + (f" — {mixed}" if mixed else ""))
    print(f"  val 구역 {sorted(corridor for corridor, splits in splits_of_corridor.items() if 'val' in splits)}")

    # ── 2. 파일 대조
    section(2, "scenarios 폴더")
    files = sorted(glob.glob(os.path.join(args.dir, config.SCENARIO_GLOB)))
    print(f"  {args.dir}/{config.SCENARIO_GLOB}  {len(files)}개")
    if not check(len(files) > 0, "파일 존재"):
        sys.exit(1)
    file_scenarios = [scenario_id_from_path(path) for path in files]
    duplicated = [scenario_id for scenario_id, count in collections.Counter(file_scenarios).items()
                  if count > 1]
    check(not duplicated, f"파일→시나리오 id 중복 없음" + (f" — {duplicated[:5]}" if duplicated else ""))
    manifest_ids = set(manifest.scenario_id.astype(str))
    unknown = sorted(set(file_scenarios) - manifest_ids)
    without_file = sorted(manifest_ids - set(file_scenarios))
    check(not unknown, f"manifest 에 없는 파일 {len(unknown)}개" + (f" — {unknown[:5]}" if unknown else ""))
    # 파일이 없는 행이 많으면 manifest 버전이 다른 것이다 (옛 manifest.csv 를 쓰는 사고)
    many_missing = len(without_file) > max(5, len(manifest) * 0.05)
    check(not without_file, f"파일이 없는 manifest 행 {len(without_file)}개"
          + (f" — {without_file[:8]}" if without_file else ""), hard=many_missing)
    if many_missing:
        file_numbers = [scenario_number(scenario_id) for scenario_id in file_scenarios]
        print(f"        manifest 번호 {min(numbers)}~{max(numbers)} vs 파일 번호 "
              f"{min(file_numbers)}~{max(file_numbers)}")
        print(f"        → manifest 버전이 다릅니다. config.MANIFEST_PATH 를 확인하세요.")

    # ── 3. delta 산출 가능성
    section(3, "delta 기준(무통제) 커버리지")
    present = set(file_scenarios)
    route_of = dict(zip(manifest.scenario_id.astype(str), manifest.route_id.astype(str)))
    manifest_by_id = manifest.set_index(manifest.scenario_id.astype(str))
    baseline_routes = {route_of[scenario_id] for scenario_id in manifest_ids
                       if int(manifest_by_id.loc[scenario_id, "is_control"]) == 0
                       and scenario_id in present}
    control_routes = {route_of[scenario_id] for scenario_id in manifest_ids
                      if int(manifest_by_id.loc[scenario_id, "is_control"]) == 1
                      and scenario_id in present}
    print(f"  무통제 있는 route {len(baseline_routes)}개  {sorted(baseline_routes)}")
    routes_without_baseline = sorted(control_routes - baseline_routes)
    check(not routes_without_baseline, f"무통제 없는 route {len(routes_without_baseline)}개"
          + (f" — {routes_without_baseline}" if routes_without_baseline else ""))
    n_usable = sum(1 for scenario_id in manifest_ids
                   if int(manifest_by_id.loc[scenario_id, "is_control"]) == 1
                   and scenario_id in present and route_of[scenario_id] in baseline_routes)
    windows_per_scenario = EXPECTED_INTERVALS - INPUT_STEPS - HORIZON_STEPS + 1
    print(f"  학습에 쓰일 통제 시나리오 {n_usable}개  → 윈도우 {n_usable * windows_per_scenario}개 예상")

    # ── 4. 그래프
    section(4, "그래프 / 통제 링크")
    graph_exists = check(os.path.exists(args.node_ids) and os.path.exists(args.edge_index),
                         "node_ids.npy / edge_index.npy 존재")
    n_zone_nodes = None
    node_ids = None
    if graph_exists:
        node_ids = np.load(args.node_ids).astype(str)
        edge_index = np.load(args.edge_index)
        print(f"  노드 {len(node_ids):,}  엣지 {edge_index.shape[1]:,}")
        node_index_of = {node_id: index for index, node_id in enumerate(node_ids)}
        seeds = set()
        links_outside = []
        matched_by_corridor = {}
        for _, row in manifest[manifest.is_control == 1].iterrows():
            links = str(row.loc_links or "").split()
            matched = [link for link in links if link in node_index_of]
            matched_by_corridor[row.corr_id] = (len(matched), len(links))
            seeds |= {node_index_of[link] for link in matched}
            links_outside += [link for link in links if link not in node_index_of]
        check(not links_outside, f"loc_links 가 전부 node_ids 안에 있음"
              + (f" — 밖: {sorted(set(links_outside))[:6]}" if links_outside else ""))
        unmatched_corridors = [corridor for corridor, (n_matched, _) in matched_by_corridor.items()
                               if n_matched == 0]
        check(not unmatched_corridors, f"통제 링크가 하나도 매칭 안 되는 구역"
              + (f" — {unmatched_corridors}" if unmatched_corridors else ""))
        adjacency = build_adjacency(edge_index, len(node_ids))
        reached = set(seeds)
        for _ in range(config.ZONE_HOP):
            reached |= {neighbor for node in reached for neighbor in adjacency[node]}
        n_zone_nodes = len(reached)
        print(f"  ZONE_ONLY({config.ZONE_HOP}홉) 학습 노드 {n_zone_nodes:,} / {len(node_ids):,} "
              f"({n_zone_nodes/len(node_ids)*100:.1f}%)")
        print(f"  → 기존 체크포인트(norm_mean.npy 행 수)와 다르면 학습을 다시 해야 "
              f"infer/predict_event.py 를 쓸 수 있음")

    # ── 5. 국면 분포
    section(5, "국면 분포 예측 (onset_interval 기준)")
    phase_counts = collections.Counter()
    phase_counts_by_corridor = collections.defaultdict(collections.Counter)
    for _, row in manifest[manifest.is_control == 1].iterrows():
        onset = int(row.onset_interval)
        for window in range(windows_per_scenario):
            phase = window_phase(window, onset)
            phase_counts[phase] += 1
            phase_counts_by_corridor[row.corr_id][phase] += 1
    print(f"  전체 {dict(phase_counts)}")
    active_only = [corridor for corridor, counts in phase_counts_by_corridor.items()
                   if set(counts) == {"활성"}]
    if active_only:
        print(f"{WARN_MARK}  전 윈도우가 '활성' 인 구역: {sorted(active_only)}")
        print(f"        onset 이 이르면 사전·전이 국면이 사라집니다. 분석 시 유의.")

    # ── 6. CSV 내용
    if not args.quick:
        section(6, "CSV 내용 검사")
        interval_counts = set()
        link_counts = set()
        files_with_duplicates = []
        empty_files = []
        for position, path in enumerate(files):
            file_name = os.path.basename(path)
            try:
                frame = pd.read_csv(path, usecols=["intervalbegin", "roadID"] + config.FEATURES,
                                    dtype={"roadID": str}, low_memory=False)
            except ValueError as error:
                print(f"{FAIL_MARK}  {file_name} 열 부족: {error}")
                failures.append(f"{file_name} 열 부족")
                continue
            in_window = frame[(frame.roadID != "simulation")
                              & (frame.intervalbegin >= config.ANALYSIS_BEGIN)
                              & (frame.intervalbegin < config.ANALYSIS_END)]
            if in_window.empty:
                empty_files.append(file_name)
                continue
            interval_counts.add(in_window.intervalbegin.nunique())
            link_counts.add(in_window.roadID.nunique())
            if in_window.duplicated(["roadID", "intervalbegin"]).any():
                files_with_duplicates.append(file_name)
            if (position + 1) % 50 == 0:
                print(f"    {position+1}/{len(files)} …", flush=True)
        check(not empty_files, f"분석구간에 데이터 없는 파일 {len(empty_files)}개"
              + (f" — {empty_files[:5]}" if empty_files else ""))
        check(not files_with_duplicates, f"(roadID, intervalbegin) 중복 {len(files_with_duplicates)}개"
              + (f" — {files_with_duplicates[:5]}" if files_with_duplicates else ""))
        check(interval_counts == {EXPECTED_INTERVALS},
              f"인터벌 수 {sorted(interval_counts)} ({EXPECTED_INTERVALS}이어야 함)")
        check(len(link_counts) == 1, f"링크 수 {sorted(link_counts)[:4]} 일관"
              + ("" if len(link_counts) == 1 else " — 파일마다 다름"), hard=False)
        if link_counts and n_zone_nodes:
            n_nodes = len(node_ids)
            # 입력 6채널 x 입력 인터벌 + 정답·무통제 3채널 x 예측 인터벌 x 2, float32
            gigabytes = (n_usable * windows_per_scenario * n_nodes
                         * (INPUT_STEPS * 6 + HORIZON_STEPS * 3 * 2) * 4 / 1e9)
            print(f"  예상 메모리  전체 노드 {n_nodes:,} → 약 {gigabytes:.1f} GB, "
                  f"ZONE_ONLY 후 {n_zone_nodes:,} → 약 {gigabytes * n_zone_nodes / n_nodes:.1f} GB")
            print(f"    (concatenate 직전 피크는 이 값의 약 2배)")
    else:
        print("\n  (--quick: CSV 내용 검사 생략)")

    # ── 요약
    print("\n" + SECTION_LINE)
    if failures:
        print(f"  실패 {len(failures)}건 — 학습 전에 고쳐야 합니다")
        for message in failures:
            print(f"    ★ {message}")
    if warnings:
        print(f"  주의 {len(warnings)}건")
        for message in warnings:
            print(f"    ! {message}")
    if not failures:
        print("  통과 — 학습을 시작해도 됩니다")
        print(f"  사용한 manifest: \"{os.path.basename(args.manifest)}\" "
              f"(config.MANIFEST_PATH 와 같은지 확인)")
    print(SECTION_LINE)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
