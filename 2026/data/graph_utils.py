"""
링크 그래프를 다루는 공통 함수.

전처리(data/loader.py), 학습(train/train.py), 추론(infer/predict_event.py)이
모두 같은 방식으로 홉 거리와 학습 대상 링크 부분집합을 계산하도록 한곳에 모았다.

  build_adjacency      : 무향 인접 리스트를 만든다 (홉 거리 계산용)
  hop_distance         : 시작 링크들로부터 각 링크까지의 홉 거리를 구한다
  expand_by_hops       : 시작 링크들에서 정해진 홉 수만큼 이웃을 넓힌 집합을 구한다
  subset_graph         : 남길 링크만으로 그래프를 잘라 번호를 다시 매긴다
  manifest_rows        : manifest 에서 반복 실행 첫 회차(rep_index 0) 행만 남긴다
"""
import numpy as np
import pandas as pd
import torch


def build_adjacency(edge_index, n_nodes):
    """링크 연결을 양방향으로 넣은 인접 리스트를 만든다."""
    adjacency = [[] for _ in range(n_nodes)]
    for source, target in zip(edge_index[0], edge_index[1]):
        source = int(source)
        target = int(target)
        adjacency[source].append(target)
        adjacency[target].append(source)
    return adjacency


def hop_distance(adjacency, seeds, max_hop):
    """시작 링크들로부터 각 링크까지의 홉 거리 배열을 돌려준다.

    시작 링크는 0, max_hop 안에 닿지 않는 링크는 -1 이다.
    """
    distance = np.full(len(adjacency), -1, dtype=np.int16)
    frontier = list(seeds)
    for seed in frontier:
        distance[seed] = 0
    for hop in range(1, max_hop + 1):
        next_frontier = []
        for node in frontier:
            for neighbor in adjacency[node]:
                if distance[neighbor] < 0:
                    distance[neighbor] = hop
                    next_frontier.append(neighbor)
        frontier = next_frontier
        if not frontier:
            break
    return distance


def expand_by_hops(seeds, edge_index_array, hop):
    """시작 링크들에서 edge_index 방향을 따라 hop 번 이웃을 넓힌 링크 집합을 돌려준다."""
    neighbors = {}
    for source, target in zip(edge_index_array[0], edge_index_array[1]):
        neighbors.setdefault(int(source), set()).add(int(target))
    reached = set(seeds)
    for _ in range(hop):
        reached |= {neighbor for node in reached for neighbor in neighbors.get(node, ())}
    return reached


def subset_graph(keep_nodes, edge_index_array, n_nodes):
    """keep_nodes 에 든 링크만 남긴 그래프를 만든다.

    남길 링크 번호를 정렬한 배열과, 그 순서로 번호를 다시 매긴 edge_index 텐서를 돌려준다.
    양 끝이 모두 남는 연결만 유지한다.
    """
    keep = np.sort(np.fromiter(keep_nodes, dtype=np.int64))
    new_index_of = -np.ones(n_nodes, dtype=np.int64)
    new_index_of[keep] = np.arange(len(keep))
    both_kept = (new_index_of[edge_index_array[0]] >= 0) & (new_index_of[edge_index_array[1]] >= 0)
    new_edge_index = torch.tensor(np.stack([new_index_of[edge_index_array[0][both_kept]],
                                            new_index_of[edge_index_array[1][both_kept]]]),
                                  dtype=torch.long)
    return keep, new_edge_index


def manifest_rows(manifest_path):
    """manifest CSV 를 읽고, rep_index 열이 있으면 첫 회차(0) 행만 남긴다."""
    manifest = pd.read_csv(manifest_path)
    if "rep_index" in manifest.columns:
        manifest = manifest[manifest.rep_index == 0]
    return manifest
