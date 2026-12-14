"""
SALT edge 파일로 링크 연결 그래프를 만든다.

모델에서는 도로 링크 하나가 그래프의 노드 하나다. 링크 A 가 끝나는 교차로에서
링크 B 가 출발하면(A 의 to 교차로 == B 의 from 교차로) 차가 A 에서 B 로 갈 수 있으므로
A→B 연결을 만든다.

입력  config.EDGE_XML_PATH (2026DJ_edg.xml) 의 <edge id from to> 요소
출력  config.EDGE_INDEX_PATH (edge_index.npy) : 출발 링크 번호와 도착 링크 번호 두 줄짜리 int64 배열
      config.NODE_IDS_PATH (node_ids.npy)     : 링크 번호 순서대로 늘어놓은 링크 id 배열

이 두 파일은 전처리, 학습, 추론이 모두 공유한다. 다시 만들면 링크 순서가 바뀔 수 있으므로
기존 정규화 통계와 체크포인트를 쓸 수 없게 된다.
"""
import os
import xml.etree.ElementTree as ElementTree
from collections import defaultdict

import numpy as np

import config


def read_links(edge_xml_path):
    """edge 파일에서 링크 id 목록과 링크별 시작·끝 교차로를 읽는다.

    id, from, to 중 하나라도 없는 요소는 건너뛴다.
    """
    root = ElementTree.parse(edge_xml_path).getroot()
    link_ids = []
    from_junction = {}
    to_junction = {}
    for edge in root.findall("edge"):
        link_id = edge.get("id")
        start = edge.get("from")
        end = edge.get("to")
        if link_id is None or start is None or end is None:
            continue
        link_ids.append(link_id)
        from_junction[link_id] = start
        to_junction[link_id] = end
    return link_ids, from_junction, to_junction


def build_edge_index(link_ids, from_junction, to_junction):
    """링크가 끝나는 교차로에서 출발하는 모든 링크로 연결을 만든다."""
    links_leaving = defaultdict(list)
    for link_id in link_ids:
        links_leaving[from_junction[link_id]].append(link_id)

    index_of = {link_id: index for index, link_id in enumerate(link_ids)}
    sources = []
    targets = []
    for link_id in link_ids:
        for next_link in links_leaving[to_junction[link_id]]:
            sources.append(index_of[link_id])
            targets.append(index_of[next_link])
    return np.array([sources, targets], dtype=np.int64)


def main():
    if not os.path.exists(config.EDGE_XML_PATH):
        raise FileNotFoundError(f"edge 파일을 못 찾음: {config.EDGE_XML_PATH}")
    print(f"읽는 파일: {config.EDGE_XML_PATH}")
    link_ids, from_junction, to_junction = read_links(config.EDGE_XML_PATH)
    print(f"링크(노드) 수: {len(link_ids)}")

    edge_index = build_edge_index(link_ids, from_junction, to_junction)
    node_ids = np.array(link_ids)
    print(f"엣지(연결) 수: {edge_index.shape[1]}")
    print(f"노드당 평균 연결 수: {edge_index.shape[1] / len(link_ids):.2f}")

    np.save(config.EDGE_INDEX_PATH, edge_index)
    np.save(config.NODE_IDS_PATH, node_ids)
    print(f"\n저장 완료: {config.EDGE_INDEX_PATH}, {config.NODE_IDS_PATH}")


if __name__ == "__main__":
    main()
