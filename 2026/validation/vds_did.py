# -*- coding: utf-8 -*-
"""
VDS 실측 자료로 이중차분(DiD)을 계산해 천변도시고속화도로 통제 효과의 시뮬 예측을 검증한다.

설계
  처리군  VDS0089 상행 (통제 방향)   시뮬 예측 -30.06%
  대조군  VDS0089 하행 (반대 차로)   시뮬 예측  +0.43%
  같은 지점·같은 날이므로 날씨·요일·계절·전반 추세가 상쇄된다.

      Δ_상행 = (통제중 - 통제전) / 통제전
      Δ_하행 = (통제중 - 통제전) / 통제전
      순효과 = Δ_상행 - Δ_하행          시뮬 예측 -30.5%p

입력
  --dir 로 준 폴더 아래 before/ 와 during/ 에 플랫폼에서 받은 원본 파일을 둔다.
  파일명은 "YYYYMMDD_VDS0089_상행_교통량.xls" 형식이고, 특성은 교통량 또는 속도다.
  파일명에서 일자·지점·방향·특성을 읽고, 파일 내용과 교차 확인한다.
  --dir 은 여러 번 줄 수 있어 지점마다 폴더가 나뉘어 있어도 된다.

플랫폼 파일 구조
  확장자는 xls 지만 실제로는 HTML 표다.
  288행(00:00~23:55, 5분) + 요약 2행. 결측은 '-'.
  하루치라 '평균' 과 '중위값' 이 같으므로 '평균' 열을 쓴다.

처리군·대조군 선택자
  같은 지점의 상·하행이 한 VDS ID 로 묶인 곳(VDS0089_N/_S)도 있고, 서로 다른
  VDS ID 두 개가 같은 지점의 반대 차로인 곳(VDS0015 / VDS0016, 62 m)도 있다.
  후자는 방향만으로 가를 수 없으므로 --treat / --ctrl 선택자를 세 형식으로 받는다.
      상행                방향으로 지정 (한 VDS 안에 상·하행이 다 있을 때)
      VDS0015             지점으로 지정
      VDS0015:상행        지점+방향으로 지정

계산 순서
  1. 모든 파일을 읽어 한 표로 모으고 처리군·대조군을 배정한다.
     기본으로 기간별 처리군·대조군 공통 일자만 남긴다 (--no-align-days 로 끔).
  2. --begin~--end 분석 구간의 5분 자료만 남기고 결측 구간을 알린다.
  3. 일자별로 교통량은 합계, 속도는 같은 시각 교통량 가중평균을 낸다.
  4. 군·기간별 일자 중위값으로 변화율을 구하고 처리군 - 대조군 순효과를 계산한다.
  5. 시뮬 예측(--pred-treat, --pred-ctrl, 속도는 --pred-treat-spd, --pred-ctrl-spd)과
     실측을 나란히 놓고, 통제 전 일간 변동으로 순효과의 표준오차와 σ 배수를 추정한다.

판정
  순효과가 표준오차의 2배 이상이면 '유의함', 아니면 '잡음과 구분 어려움' 으로 표시한다.
  시뮬 예측과 실측의 차이(%p)로 시뮬이 통제 효과를 얼마나 재현하는지 본다.

출력 (--outdir, 기본 OUTPUT_ROOT/vds_out)
  vds_tidy.csv     파일에서 읽은 5분 자료 전체 (군·기간 배정 포함)
  vds_daily.csv    군·기간·일자별 분석 구간 교통량 합계와 가중평균 속도
  vds_profile.csv  군·기간·특성·시각별 일자 중위값 (시간대 분포 확인용)
"""

import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd

import config

FILENAME_PATTERN = re.compile(r"(\d{8})_(VDS\d+)_(상행|하행|[NSEW])_(교통량|속도)")


ROW_PATTERN = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
CELL_PATTERN = re.compile(r"<t([hd])([^>]*)>(.*?)</t[hd]>", re.S | re.I)
SPAN_PATTERN = re.compile(r'\b(rowspan|colspan)\s*=\s*"?(\d+)"?', re.I)
TAG_PATTERN = re.compile(r"<[^>]+>")


def parse_html_table(text):
    """HTML 문자열의 첫 표를 lxml / bs4 없이 DataFrame 으로 읽는다.

    rowspan·colspan 을 반영해 셀을 제자리에 채우고, 표가 없으면 None 을 돌려준다.

    플랫폼 파일은 일자·요일 칸에 rowspan="289" 가 걸려 있어서, 단순히
    셀을 순서대로 담으면 2행부터 열이 6개로 밀린다.
    """
    import html as html_module
    raw_rows = []
    for row_html in ROW_PATTERN.findall(text):
        cells = []
        for _, attributes, body in CELL_PATTERN.findall(row_html):
            spans = {span_name.lower(): int(value)
                     for span_name, value in SPAN_PATTERN.findall(attributes)}
            cells.append((html_module.unescape(TAG_PATTERN.sub("", body)).strip(),
                          spans.get("rowspan", 1), spans.get("colspan", 1)))
        if cells:
            raw_rows.append(cells)
    if not raw_rows:
        return None

    header = [cell[0] for cell in raw_rows[0]]
    n_columns = sum(cell[2] for cell in raw_rows[0])
    if len(header) < n_columns:  # 헤더에 colspan 이 있으면 펼친다
        header = [value for value, _, column_span in raw_rows[0] for _ in range(column_span)]
    body, pending = [], {}  # pending: 열 -> [값, 남은 행수]
    for cells in raw_rows[1:]:
        row_values = [None] * n_columns
        for column, entry in pending.items():
            if column < n_columns:
                row_values[column] = entry[0]
        cursor, fresh_columns = 0, set()
        for cell_value, row_span, column_span in cells:
            while cursor < n_columns and row_values[cursor] is not None:
                cursor += 1
            if cursor >= n_columns:
                break
            for offset in range(column_span):
                if cursor + offset < n_columns:
                    row_values[cursor + offset] = cell_value
                    if row_span > 1:
                        pending[cursor + offset] = [cell_value, row_span - 1]
                        fresh_columns.add(cursor + offset)  # 시작 행은 감소시키지 않는다
            cursor += column_span
        for column in list(pending):
            if column in fresh_columns:
                continue
            pending[column][1] -= 1
            if pending[column][1] <= 0:
                del pending[column]
        body.append(["" if value is None else value for value in row_values])
    return pd.DataFrame(body, columns=header)


def hhmm_to_seconds(text):
    """"HH:MM" 문자열을 자정 기준 초로 바꾼다."""
    hours, minutes = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60


def parse_platform_file(path):
    """플랫폼 xls 파일(실제로는 HTML) 하나를 읽어 5분 자료 DataFrame 으로 돌려준다.

    파일명에서 일자·지점·방향·특성을 읽고, 요약행과 결측('-')을 뺀 뒤
    ymd, weekday, vds_id, direction, attr, 시간, sec, value 열만 남긴다.
    (DataFrame, 경고 문자열) 을 돌려주며, 파일명·내용이 어긋나면 경고 문자열에 적고
    읽지 못하면 DataFrame 자리에 None 과 오류 문자열을 돌려준다.
    """
    match = FILENAME_PATTERN.search(os.path.basename(path))
    if not match:
        return None, f"파일명 규칙 불일치: {os.path.basename(path)}"
    ymd, vds_id, direction, attribute = match.groups()
    # charset 선언이 없는 HTML 이 섞일 수 있으므로 직접 디코드해서 넘긴다
    raw_bytes = io.open(path, "rb").read()
    text = None
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            decoded = raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "VDS" in decoded and ("\uc77c\uc790" in decoded or "\ubc29\ud5a5" in decoded):  # 일자/방향
            text = decoded
            break
        if text is None:
            text = decoded
    if text is None:
        text = raw_bytes.decode("latin-1", errors="replace")
    frame = parse_html_table(text)  # 의존성 없는 자체 파서
    if frame is None:
        try:  # 혹시 구조가 다르면 pandas 로 재시도
            frame = pd.read_html(io.StringIO(text))[0]
        except Exception as e:
            return None, f"표를 찾지 못함 {os.path.basename(path)}: {e}"
    required_columns = {"일자", "VDS ID", "방향", "시간", "평균"}
    if not required_columns <= set(frame.columns):
        return None, f"열 부족 {os.path.basename(path)}: {list(frame.columns)}"

    # 요약행 제거 — 시간 열이 HH:MM 형식인 것만
    frame = frame[frame["시간"].astype(str).str.contains(":", na=False)].copy()
    # 내용과 파일명 교차 확인
    content_vds_id = str(frame["VDS ID"].iloc[0]).strip()
    content_direction = str(frame["방향"].iloc[0]).strip()
    content_ymd = re.sub(r"[^0-9]", "", str(frame["일자"].iloc[0]))
    mismatches = []
    if content_vds_id != vds_id:
        mismatches.append(f"지점 파일명 {vds_id} vs 내용 {content_vds_id}")
    if content_direction != direction:
        mismatches.append(f"방향 파일명 {direction} vs 내용 {content_direction}")
    if content_ymd != ymd:
        mismatches.append(f"일자 파일명 {ymd} vs 내용 {content_ymd}")

    frame = frame[frame["평균"].astype(str) != "-"].copy()
    frame["value"] = pd.to_numeric(frame["평균"], errors="coerce")
    frame = frame.dropna(subset=["value"])
    frame["ymd"] = ymd
    frame["vds_id"] = vds_id
    frame["direction"] = direction
    frame["attr"] = attribute
    frame["sec"] = frame["시간"].map(hhmm_to_seconds)
    frame["weekday"] = frame["요일"].iloc[0] if "요일" in frame.columns and len(frame) else ""
    return frame[["ymd", "weekday", "vds_id", "direction", "attr", "시간", "sec",
                  "value"]], (" · ".join(mismatches) if mismatches else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, action="append",
                        help="before/ during/ 를 담은 상위 폴더. 여러 번 지정 가능 "
                             "(지점마다 폴더가 나뉘어 있을 때)")
    parser.add_argument("--begin", default="07:00")
    parser.add_argument("--end", default="10:00", help="미포함")
    parser.add_argument("--treat", default="상행",
                        help="처리군 선택자. '상행' / 'VDS0015' / 'VDS0015:상행'")
    parser.add_argument("--ctrl", default="하행",
                        help="대조군 선택자. 같은 형식")
    # 기본값은 S228(실제 통제 17링크 · 전 시간대)의 VDS0089 예측치.
    # 다른 지점을 볼 때는 반드시 그 지점의 예측치로 바꿔 줄 것.
    parser.add_argument("--pred-treat", type=float, default=-32.31,
                        help="시뮬 예측 처리군 변화율(%%). 기본 VDS0089 상행 S228")
    parser.add_argument("--pred-ctrl", type=float, default=-0.17,
                        help="시뮬 예측 대조군 변화율(%%). 기본 VDS0089 하행 S228")
    parser.add_argument("--pred-treat-spd", type=float, default=None,
                        help="시뮬 예측 처리군 속도 변화율(%%). python -m analysis.c37_variants --speed")
    parser.add_argument("--pred-ctrl-spd", type=float, default=None)
    parser.add_argument("--align-days", dest="align_days", action="store_true",
                        default=True, help="처리군·대조군 공통 일자만 사용 (기본)")
    parser.add_argument("--no-align-days", dest="align_days", action="store_false")
    parser.add_argument("--outdir", default=config.output_path("vds_out"))
    args = parser.parse_args()
    begin_sec, end_sec = hhmm_to_seconds(args.begin), hhmm_to_seconds(args.end)

    # ── 1. 파일 읽기
    print("=" * 76 + "\n  1. 파일 읽기\n" + "=" * 76)
    frames, file_warnings = [], []
    pairs = [(folder, period) for folder in args.dir for period in ("before", "during")]
    for directory, period in pairs:
        pattern = os.path.join(directory, period, "*.xls")
        files = sorted(glob.glob(pattern)) + sorted(glob.glob(pattern + "x"))
        folder_tag = os.path.basename(os.path.normpath(directory))
        print(f"  {folder_tag:16s} {period:7s} {len(files)}개")
        if not files:
            print(f"    [!] {pattern} 에 파일이 없습니다.")
        for file_path in files:
            frame, warning = parse_platform_file(file_path)
            if frame is None:
                print(f"    ★ {warning}")
                continue
            if warning:
                file_warnings.append(f"{os.path.basename(file_path)}: {warning}")
            frame["period"] = period
            frames.append(frame)
    if not frames:
        sys.exit("[중단] 읽은 파일이 없습니다. --dir 아래에 before/ during/ 이 있어야 합니다.")
    data = pd.concat(frames, ignore_index=True)

    # ── 처리군 / 대조군 배정
    #    같은 지점의 상·하행이 쌍인 경우도 있고(VDS0089_N/_S), 서로 다른 VDS ID
    #    두 개가 같은 지점의 반대 차로인 경우도 있다(VDS0015 / VDS0016, 62 m).
    #    후자를 방향만으로는 가를 수 없으므로 선택자를 세 형식으로 받는다.
    def selector_mask(frame, selector):
        """선택자(방향, 지점, 지점:방향)에 맞는 행이면 True 인 불리언 Series 를 돌려준다."""
        text = str(selector).replace("/", ":").strip()
        if ":" in text:
            vds, direction = text.split(":", 1)
            return (frame.vds_id == vds.strip()) & (frame.direction == direction.strip())
        if text.upper().startswith("VDS"):
            return frame.vds_id == text
        return frame.direction == text

    treat_mask, control_mask = selector_mask(data, args.treat), selector_mask(data, args.ctrl)
    if (treat_mask & control_mask).any():
        sys.exit(f"[중단] 처리군('{args.treat}')과 대조군('{args.ctrl}')이 겹칩니다. "
                 f"선택자를 구체화하세요 (예: VDS0015:상행).")
    for arm_name, mask, selector in (("처리군", treat_mask, args.treat),
                                     ("대조군", control_mask, args.ctrl)):
        if not mask.any():
            sys.exit(f"[중단] {arm_name} 선택자 '{selector}' 에 맞는 자료가 없습니다.\n"
                     f"        지점 {sorted(data.vds_id.unique())}  "
                     f"방향 {sorted(data.direction.unique())}")
    data["arm"] = np.where(treat_mask, "처리군", np.where(control_mask, "대조군", ""))
    n_dropped = int((data.arm == "").sum())
    data = data[data.arm != ""].copy()
    print(f"\n  처리군 '{args.treat}' {int(treat_mask.sum()):,}행  ·  "
          f"대조군 '{args.ctrl}' {int(control_mask.sum()):,}행"
          + (f"  ·  미사용 {n_dropped:,}행" if n_dropped else ""))
    for arm in ("처리군", "대조군"):
        group = data[data.arm == arm]
        print(f"    {arm}  지점 {sorted(group.vds_id.unique())}  "
              f"방향 {sorted(group.direction.unique())}")

    # ── 공통 일자로 맞춘다
    #    이중차분은 "같은 날의 두 차로" 를 비교해야 날씨·요일·수요 변동이 상쇄된다.
    #    지점마다 폴더가 다르면 받은 날짜가 어긋날 수 있고, 그러면 처리군과
    #    대조군이 서로 다른 날을 보게 되어 공통 추세가 상쇄되지 않는다.
    #    같은 VDS 안의 상·하행은 원래 같은 날이라 이 단계가 무해하다.
    if args.align_days:
        dropped_rows = 0
        for period in ("before", "during"):
            period_rows = data[data.period == period]
            if not len(period_rows):
                continue
            date_sets = [set(period_rows[period_rows.arm == arm].ymd.unique())
                         for arm in ("처리군", "대조군")]
            common_dates = date_sets[0] & date_sets[1]
            one_sided_dates = (date_sets[0] | date_sets[1]) - common_dates
            if one_sided_dates:
                print(f"\n  [{period}] 한쪽에만 있는 일자 {len(one_sided_dates)}개 제외: "
                      f"{sorted(one_sided_dates)}")
                print(f"        처리군 {len(date_sets[0])}일 · 대조군 {len(date_sets[1])}일 "
                      f"→ 공통 {len(common_dates)}일")
                dropped_rows += int(((data.period == period)
                                     & (~data.ymd.isin(common_dates))).sum())
                data = data[(data.period != period) | (data.ymd.isin(common_dates))].copy()
            if not common_dates:
                sys.exit(f"[중단] {period} 기간에 처리군·대조군 공통 일자가 없습니다.\n"
                         f"        같은 날짜로 다시 받거나 --no-align-days 로 끄세요.")
        if dropped_rows:
            print(f"  공통 일자 정렬로 {dropped_rows:,}행 제외")
    else:
        print(f"\n  [주의] --no-align-days: 처리군·대조군이 서로 다른 날을 볼 수 있습니다.")

    if file_warnings:
        print(f"\n  파일명↔내용 불일치 {len(file_warnings)}건")
        for warning in file_warnings[:6]:
            print(f"    ! {warning}")

    print(f"\n  총 {len(data):,}행  ·  지점 {sorted(data.vds_id.unique())}  "
          f"·  방향 {sorted(data.direction.unique())}  ·  특성 {sorted(data.attr.unique())}")
    days_table = data.groupby(["period", "arm", "attr"]).ymd.nunique().unstack(fill_value=0)
    print(f"\n  조합별 일수")
    print(days_table.to_string())
    day_counts = data.groupby(["period", "arm", "attr"]).ymd.nunique()
    if day_counts.nunique() != 1:
        print(f"  [!] 조합마다 일수가 다릅니다. 누락 확인 필요")

    # ── 2. 분석 구간
    window = data[(data.sec >= begin_sec) & (data.sec < end_sec)].copy()
    expected_slots = (end_sec - begin_sec) // 300
    print(f"\n" + "=" * 76
          + f"\n  2. 분석 구간 {args.begin}~{args.end}  (5분 {expected_slots}개 기대)\n"
          + "=" * 76)
    if not len(window):
        sys.exit(f"[중단] {args.begin}~{args.end} 구간에 자료가 없습니다. "
                 f"자료의 시간 범위를 확인하세요.")
    slot_counts = window.groupby(["period", "arm", "attr", "ymd"]).size()
    print(f"  일자별 구간 수  최소 {slot_counts.min()}  최대 {slot_counts.max()}  "
          f"중위 {int(slot_counts.median())}")
    short_slots = slot_counts[slot_counts < expected_slots]
    if len(short_slots):
        print(f"  [!] 구간이 모자란 파일 {len(short_slots)}건 (결측)")
        for slot_key, values in short_slots.head(8).items():
            print(f"      {slot_key}  {values}/{expected_slots}")

    # ── 3. 일자별 합계 (교통량) / 가중평균 (속도)
    volume_rows = window[window.attr == "교통량"]
    speed_rows = window[window.attr == "속도"]
    daily_volume = volume_rows.groupby(["period", "arm", "ymd"]).value.sum().reset_index()
    daily_volume.rename(columns={"value": "vol"}, inplace=True)
    # 속도는 같은 시각 교통량으로 가중한다. 단순 평균을 쓰면 통행이 거의 없는
    # 5분 칸(자유속도에 가까움)이 혼잡 시간대와 같은 무게를 가져 왜곡된다.
    if len(speed_rows):
        merge_keys = ["period", "arm", "ymd", "sec"]
        # 같은 키에 행이 여러 개면 merge 에서 행이 불어난다. 먼저 합쳐 둔다.
        weight_table = volume_rows.groupby(merge_keys, as_index=False).value.sum().rename(
            columns={"value": "w"})
        merged = speed_rows.groupby(merge_keys, as_index=False).value.mean().merge(
            weight_table, on=merge_keys, how="left")
        merged["w"] = merged["w"].fillna(0.0)
        merged["num"] = merged.value * merged.w
        grouped = merged.groupby(["period", "arm", "ymd"])
        weighted_sum, weight_sum, plain_mean = (grouped.num.sum(), grouped.w.sum(),
                                                grouped.value.mean())
        # pandas 2.2 이전에는 apply(include_groups=) 가 없다. groupby 합으로 계산한다.
        daily_speed = ((weighted_sum / weight_sum.where(weight_sum > 0))
                       .fillna(plain_mean).reset_index(name="speed"))
        daily = daily_volume.merge(daily_speed, on=["period", "arm", "ymd"], how="outer")
    else:
        daily = daily_volume.assign(speed=np.nan)
    daily = daily.sort_values(["arm", "period", "ymd"])

    print(f"\n" + "=" * 76 + "\n  3. 일자별 " + f"{args.begin}~{args.end} 합계\n" + "=" * 76)
    for group_name in sorted(daily.arm.unique()):
        for period in ("before", "during"):
            group = daily[(daily.arm == group_name) & (daily.period == period)]
            if not len(group):
                continue
            values = group.vol.to_numpy()
            q1, q3 = np.percentile(values, [25, 75])
            print(f"  {group_name} {period:7s} n={len(values)}  "
                  f"중위 {np.median(values):8,.0f}  평균 {values.mean():8,.0f}  "
                  f"IQR {q1:,.0f}~{q3:,.0f}  변동 ±{(q3-q1)/2/np.median(values)*100:.1f}%")
            print(f"      일자별 " + "  ".join(f"{row.ymd[4:]}:{row.vol:,.0f}"
                                              for row in group.itertuples()))

    # ── 4. 이중차분
    print(f"\n" + "=" * 76 + "\n  4. 이중차분\n" + "=" * 76)

    def median_of(group_name, period, column="vol"):
        """군 group_name, 기간 period 의 일자별 column 값 중위값을 돌려준다. 자료가 없으면 nan."""
        group = daily[(daily.arm == group_name) & (daily.period == period)][column].dropna()
        return float(np.median(group)) if len(group) else float("nan")

    results = {}
    has_speed = daily["speed"].notna().any() if "speed" in daily.columns else False
    for column, unit in [("vol", "교통량"), ("speed", "속도")]:
        if column == "speed" and not has_speed:
            print(f"\n  [속도] 자료 없음 — 건너뜁니다 (교통량만 받은 경우 정상)")
            continue
        rows = []
        for group_name in ("처리군", "대조군"):
            before, during = (median_of(group_name, "before", column),
                              median_of(group_name, "during", column))
            change_rate = ((during - before) / before * 100
                           if before == before and before > 0 else float("nan"))
            rows.append((group_name, before, during, change_rate))
            results[(column, group_name)] = change_rate
        did = rows[0][3] - rows[1][3]
        results[(column, "did")] = did
        unit_label = "대" if column == "vol" else "km/h"
        print(f"\n  [{unit}]")
        print(f"    {'군':6s} {'통제전':>10s} {'통제중':>10s} {'변화':>10s} {'변화%':>9s}")
        for group_name, before, during, change_rate in rows:
            print(f"    {group_name:6s} {before:10,.1f} {during:10,.1f} "
                  f"{during-before:+10.1f} {change_rate:+9.2f}"
                  f"  ← {group_name}")
        # 속도는 절대 차이도 함께 본다. km/h 는 % 보다 해석이 직접적이다.
        abs_did = (rows[0][2] - rows[0][1]) - (rows[1][2] - rows[1][1])
        print(f"    {'순효과(이중차분)':<18s} {abs_did:+10.1f}{unit_label:>4s} {did:+9.2f}%p")
        results[(column, "did_abs")] = abs_did

    # ── 5. 시뮬 예측과 대조
    print(f"\n" + "=" * 76 + "\n  5. 시뮬레이션 예측과 대조 (교통량)\n" + "=" * 76)
    predicted_did = args.pred_treat - args.pred_ctrl
    print(f"    {'':10s} {'시뮬 예측':>12s} {'실측':>12s} {'차이':>10s}")
    print(f"    {'처리군':10s} {args.pred_treat:+12.2f}% {results[('vol', '처리군')]:+12.2f}% "
          f"{results[('vol', '처리군')] - args.pred_treat:+10.2f}%p")
    print(f"    {'대조군':10s} {args.pred_ctrl:+12.2f}% {results[('vol', '대조군')]:+12.2f}% "
          f"{results[('vol', '대조군')] - args.pred_ctrl:+10.2f}%p")
    print(f"    {'순효과':10s} {predicted_did:+12.2f}%p {results[('vol', 'did')]:+12.2f}%p "
          f"{results[('vol', 'did')] - predicted_did:+10.2f}%p")

    if has_speed and (args.pred_treat_spd is not None or args.pred_ctrl_spd is not None):
        pred_treat_speed, pred_ctrl_speed = (args.pred_treat_spd or 0.0), (args.pred_ctrl_spd or 0.0)
        print(f"\n  [속도]  시뮬 예측과 대조")
        print(f"    {'처리군':10s} {pred_treat_speed:+12.2f}% {results[('speed', '처리군')]:+12.2f}% "
              f"{results[('speed', '처리군')] - pred_treat_speed:+10.2f}%p")
        print(f"    {'대조군':10s} {pred_ctrl_speed:+12.2f}% {results[('speed', '대조군')]:+12.2f}% "
              f"{results[('speed', '대조군')] - pred_ctrl_speed:+10.2f}%p")
        print(f"    {'순효과':10s} {pred_treat_speed-pred_ctrl_speed:+12.2f}%p "
              f"{results[('speed', 'did')]:+12.2f}%p "
              f"{results[('speed', 'did')] - (pred_treat_speed-pred_ctrl_speed):+10.2f}%p")
    elif has_speed:
        print(f"\n  [속도] 실측 순효과 {results[('speed','did')]:+.2f}%p "
              f"({results[('speed','did_abs')]:+.1f} km/h)")
        print(f"         시뮬 예측을 함께 보려면 --pred-treat-spd / --pred-ctrl-spd 를 "
              f"주세요.")
        print(f"         (python -m analysis.c37_variants --speed 로 뽑을 수 있습니다)")

    # 통제 전 일간 변동으로 유의성 판단 — 교통량과 속도를 따로 본다
    print(f"\n  통제 전 일간 변동 (실측 잡음)")
    for column, unit in [("vol", "교통량"), ("speed", "속도")]:
        if column == "speed" and not has_speed:
            continue
        before_treat = (daily[(daily.arm == "처리군") & (daily.period == "before")][column]
                        .dropna().to_numpy())
        before_ctrl = (daily[(daily.arm == "대조군") & (daily.period == "before")][column]
                       .dropna().to_numpy())
        for group_name, values in [("처리군", before_treat), ("대조군", before_ctrl)]:
            if len(values) < 2:
                print(f"    [{unit}] {group_name}  n={len(values)} — 변동 추정 불가 (2일 이상 필요)")
                continue
            variation_pct = values.std(ddof=1) / values.mean() * 100
            stderr_pct = 1.253 * values.std(ddof=1) / np.sqrt(len(values)) / np.median(values) * 100
            print(f"    [{unit}] {group_name}  변동계수 {variation_pct:.1f}%   "
                  f"중위값 표준오차 ±{stderr_pct:.1f}%")
        if len(before_treat) >= 2 and len(before_ctrl) >= 2:
            stderr_treat = (1.253 * before_treat.std(ddof=1) / np.sqrt(len(before_treat))
                            / np.median(before_treat) * 100)
            stderr_ctrl = (1.253 * before_ctrl.std(ddof=1) / np.sqrt(len(before_ctrl))
                           / np.median(before_ctrl) * 100)
            # 두 군의 차 → hypot, 두 기간(before·during) → sqrt(2).
            # during 의 분산은 표본이 적어 before 와 같다고 가정한 근사다.
            stderr_did = float(np.hypot(stderr_treat, stderr_ctrl)) * np.sqrt(2)
            z_score = abs(results[(column, "did")]) / stderr_did if stderr_did > 0 else float("inf")
            print(f"    [{unit}] 순효과 {results[(column,'did')]:+.2f}%p  ·  "
                  f"표준오차 ±{stderr_did:.1f}%p  ·  {z_score:.1f}σ  → "
                  f"{'유의함' if z_score >= 2 else '잡음과 구분 어려움'}")

    # ── 저장
    os.makedirs(args.outdir, exist_ok=True)
    data.to_csv(os.path.join(args.outdir, "vds_tidy.csv"), index=False, encoding="utf-8-sig")
    daily.to_csv(os.path.join(args.outdir, "vds_daily.csv"), index=False, encoding="utf-8-sig")
    profile = (window.groupby(["period", "arm", "attr", "시간"]).value
                 .median().reset_index(name="median"))
    profile.to_csv(os.path.join(args.outdir, "vds_profile.csv"), index=False, encoding="utf-8-sig")
    print(f"\n  저장  {args.outdir}/vds_tidy.csv  vds_daily.csv  vds_profile.csv")


if __name__ == "__main__":
    main()