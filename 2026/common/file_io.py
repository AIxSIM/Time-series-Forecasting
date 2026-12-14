"""
분석·검증 스크립트가 함께 쓰는 파일 읽기 함수.

여러 스크립트에 똑같이 복사돼 있던 함수만 모았다.
  read_text_any_encoding : 인코딩을 모르는 텍스트 파일을 읽는다 (utf-8, cp949 등 순서대로 시도)
  parse_links            : 공백·쉼표로 구분된 링크 id 문자열을 목록으로 바꾼다
  build_link_index       : PeriodicOutput CSV 의 roadID 순서로 링크 색인을 만든다
  find_scenario_files    : 폴더에서 시나리오 번호별 PeriodicOutput 파일을 찾는다
  read_periodic          : PeriodicOutput CSV 를 링크 x 인터벌 x 특성 배열로 읽는다
"""
import io
import os
import re

import numpy as np
import pandas as pd

PERIODIC_FEATURES = ["VehPassed", "AverageSpeed", "WaitingQLength"]
SIMULATION_BEGIN = 25200        # 시뮬 시작 시각 07:00 (초)
INTERVAL_SECONDS = 600          # PeriodicOutput 기록 주기 (초)
SIMULATION_INTERVALS = 24       # 07:00~11:00 인터벌 수


def read_text_any_encoding(path):
    """파일을 읽어 문자열로 돌려준다.

    utf-8-sig, utf-8, cp949, euc-kr 순서로 디코딩을 시도하고,
    모두 실패하면 latin-1 로 깨진 글자를 대체해 읽는다.
    """
    raw_bytes = io.open(path, "rb").read()
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def parse_links(text):
    """링크 id 문자열을 중복 없는 목록으로 바꾼다.

    구분자는 공백, 쉼표, 세미콜론이다. 각 항목 앞의 "edge:" 또는 "edge=" 접두어와
    따옴표는 떼어 내고, 처음 나온 순서를 유지한다.
    """
    links = []
    seen = set()
    for token in re.split(r"[\s,;]+", text.strip()):
        link_id = re.sub(r"^edge\s*[:=]\s*", "", token, flags=re.I).strip().strip('"\'')
        if link_id and link_id not in seen:
            seen.add(link_id)
            links.append(link_id)
    return links


def build_link_index(path):
    """PeriodicOutput CSV 에 처음 나온 roadID 순서로 링크 색인을 만든다.

    "simulation" 행은 링크가 아니므로 뺀다.
    링크 id 에서 행 번호로 가는 사전과 링크 id 목록을 함께 돌려준다.
    """
    frame = pd.read_csv(path, usecols=["roadID"], dtype={"roadID": str})
    link_ids = [road_id for road_id in dict.fromkeys(frame["roadID"].tolist())
                if road_id != "simulation"]
    return {road_id: row for row, road_id in enumerate(link_ids)}, link_ids


def find_scenario_files(directory):
    """폴더에서 시나리오 번호별 PeriodicOutput 파일 경로를 찾는다.

    파일명 끝의 "_<번호>_PeriodicOutput.csv" 에서 번호를 읽고,
    시나리오 번호에서 파일 경로로 가는 사전을 돌려준다.
    """
    pattern = re.compile(r"_(\d+)_PeriodicOutput\.csv$", re.I)
    files = {}
    for file_name in os.listdir(directory):
        match = pattern.search(file_name)
        if match:
            files[int(match.group(1))] = os.path.join(directory, file_name)
    return files


def read_periodic(path, link_index):
    """PeriodicOutput CSV 하나를 링크 x 인터벌 x 특성 float32 배열로 읽는다.

    link_index 는 build_link_index 가 만든 링크 id 에서 행 번호로 가는 사전이다.
    색인에 없는 링크와 07:00~11:00 밖의 행은 버리고, 값이 없는 칸은 0 으로 둔다.
    pandas 1.3 이상이 필요하다 (on_bad_lines 인자).
    """
    frame = pd.read_csv(path, usecols=["intervalbegin", "roadID"] + PERIODIC_FEATURES,
                        dtype={"roadID": str}, engine="c", on_bad_lines="skip")
    frame = frame[frame["roadID"] != "simulation"]
    values = np.zeros((len(link_index), SIMULATION_INTERVALS, len(PERIODIC_FEATURES)),
                      dtype=np.float32)
    interval = ((frame["intervalbegin"].to_numpy() - SIMULATION_BEGIN)
                // INTERVAL_SECONDS).astype(np.int32)
    row_of_link = frame["roadID"].map(link_index)
    valid = ((interval >= 0) & (interval < SIMULATION_INTERVALS)
             & row_of_link.notna().to_numpy())
    rows = row_of_link.fillna(0).to_numpy().astype(np.int32)
    feature_values = np.nan_to_num(frame[PERIODIC_FEATURES].to_numpy(dtype=np.float32), nan=0.0)
    values[rows[valid], interval[valid], :] = feature_values[valid]
    return values
