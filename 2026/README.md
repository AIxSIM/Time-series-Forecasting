# Time-series-Forecasting — 2026

## 1. 개요 (Overview)

본 디렉터리는 2026년도 AIxSIM 프로젝트에서 개발한 예외상황 교통상태 변화 예측을 위한 시공간 그래프 기반 대리모델(Surrogate Model) 기술의 연구개발 결과물을 포함한다.

교통 통제와 같은 예외상황이 발생할 경우, 교통량, 평균속도 및 대기행렬 길이 등의 교통상태는 도로 네트워크의 공간적 연결관계와 시간적 변화에 따라 복합적으로 변화한다.

본 기술은 에이전트 기반 교통 시뮬레이션에서 생성된 통제·무통제 시나리오의 합성데이터를 활용하여 교통상태 변화량을 학습하고, STGCN(Spatio-Temporal Graph Convolutional Network) 기반 대리모델을 통해 교통 통제에 따른 시공간적 교통상태 변화를 예측하는 것을 목적으로 한다.

이를 통해 교통 시뮬레이션 기반 예외상황 분석을 보완하고, 다양한 교통 통제 시나리오에 대한 신속한 영향 분석을 지원한다.

## 2. 주요 연구개발 내용 (Key Features)

### 2.1. 시뮬레이션 기반 시공간 학습 데이터 구성

- SALT 교통 시뮬레이션 결과(PeriodicOutput) 기반 학습 데이터 구성
- 도로 링크별 교통량, 평균속도 및 대기행렬 길이의 시계열 데이터 처리
- 도로 네트워크 연결정보 기반 링크 단위 공간 그래프 구축
- 동일 교통수요를 사용하는 통제·무통제 시나리오 매칭
- 슬라이딩 윈도우 기반 시공간 입력 및 예측 데이터 구성
- 학습 데이터 정합성 및 시나리오 구성 검증

### 2.2. 교통 통제 조건 및 변화량 모델링

- 통제 링크 위치 및 도로 네트워크 홉 거리 기반 통제 영향 범위 모델링
- 통제 개시·해제 시점 및 통제 진행 국면의 입력 특성 구성
- 통제·무통제 시나리오 간 교통상태 변화량 산출
- 교통상태 변화량과 통제 조건을 결합한 조건부 예측 데이터 구성
- 교통 통제 영향권 중심의 부분 그래프 구성 및 학습

### 2.3. STGCN 기반 교통상태 변화 예측 대리모델

- 시간 합성곱 기반 교통상태의 시간적 변화 특성 학습
- GCN(Graph Convolutional Network) 또는 GAT(Graph Attention Network) 기반 공간적 교통 특성 학습
- 시공간 특성 융합 기반 다중 시점 교통상태 변화량 예측
- 시간 슬롯 임베딩 및 학습 가능한 잔차 게이트 적용
- 다중 시드 기반 앙상블 학습 및 예측

### 2.4. 모델 학습 및 예측 성능 평가

- 통제 구간 단위 학습·검증 데이터 분할을 통한 데이터 누출 방지
- 학습 데이터 기반 링크별 정규화
- 예측 시점별 및 교통 특성별 MAE, RMSE, Bias 평가
- Persistence 및 Historical Average 기준모델 대비 예측 성능 비교
- 통제 국면 및 영향권에 따른 세부 예측 성능 분석
- SALT 시뮬레이션 대비 대리모델 추론 시간 및 가속비 평가

### 2.5. 시뮬레이션 및 실측 교통데이터 기반 검증

- 교통 통제 시나리오별 시뮬레이션 결과 분석
- 통제 지점으로부터의 공간적 영향 범위 및 거리별 교통상태 변화 분석
- 교통 통제 링크와 네트워크 연결관계의 정합성 검증
- VDS(Vehicle Detection System) 실측 교통데이터 기반 이중차분(Difference-in-Differences) 분석
- 시뮬레이터 재현 오차와 대리모델 근사 오차의 분리 분석
- 신규 통제 시나리오에 대한 학습 영향권 포함 여부 검증

## 3. Repository Structure

```text
2026/
├── README.md
├── config.py
│
├── common/
│   └── file_io.py
│
├── data/
│   ├── build_graph.py
│   ├── graph_utils.py
│   ├── loader.py
│   └── precheck.py
│
├── model/
│   └── stgcn.py
│
├── train/
│   ├── train.py
│   └── backup_run.py
│
├── evaluate/
│   ├── metrics.py
│   └── report.py
│
├── infer/
│   └── predict_event.py
│
├── analysis/
│   ├── salt_1st.py
│   ├── salt_2nd.py
│   ├── real_event.py
│   ├── c37_connections.py
│   ├── c37_variants.py
│   └── c37_vds_effect.py
│
└── validation/
    ├── check_inject_overlap.py
    ├── check_zone_cover.py
    ├── vds_did.py
    └── vds_network_check.py
```

### 주요 디렉터리 및 파일 설명

| Directory / File | Description |
| --- | --- |
| `config.py` | 데이터 경로, 전처리, 모델 구조 및 학습 관련 공통 설정 |
| `common/` | 공통 데이터 및 파일 처리 기능 |
| `data/` | 도로 네트워크 그래프 구축, 학습 데이터 전처리 및 정합성 검증 |
| `model/` | STGCN 기반 시공간 교통상태 변화 예측 모델 |
| `train/` | 모델 학습, 앙상블 구성 및 학습 결과 관리 |
| `evaluate/` | 예측 성능 평가, 기준모델 비교 및 추론 속도 분석 |
| `infer/` | 학습된 대리모델 기반 교통 통제 시나리오 예측 |
| `analysis/` | 교통 시뮬레이션 결과 및 통제 영향 분석 |
| `validation/` | 시뮬레이션 시나리오 정합성 및 실측 교통데이터 기반 검증 |

## 4. Model Configuration

기본 모델 설정은 `config.py`에서 관리한다.

| 항목 | 기본 설정 |
| --- | --- |
| Model Architecture | STGCN |
| Spatial Layer | GCN (GAT 선택 가능) |
| Temporal Layer | Temporal Convolution |
| Graph Node | Road Link |
| Temporal Resolution | 10 minutes |
| Input Window | 60 minutes (6 steps) |
| Prediction Horizon | 30 minutes (3 steps) |
| Prediction Target | Traffic State Difference (Delta) |
| Traffic Features | VehPassed, AverageSpeed, WaitingQLength |
| Control Features | ctl_zone, ctl_active, ctl_phase |
| Hidden Channels | 64 |
| GNN Layers | 2 |
| Training Zone | Control links + 3-hop neighborhood |
| Normalization | Link-wise Normalization |
| Ensemble Size | 3 |

모델은 동일한 교통수요 조건의 통제·무통제 시나리오 간 교통상태 변화량을 기본 학습 대상으로 사용한다. 설정 변경을 통해 교통상태 절대값 기반 예측도 수행할 수 있다.

## 5. Data Requirements

모델 학습 및 추론을 위해 다음과 같은 외부 데이터 및 학습 산출물이 필요하다.

| Data | Description |
| --- | --- |
| `2026DJ_edg.xml` | SALT 도로 네트워크 Edge 정보 |
| `scenarios/*PeriodicOutput.csv` | 시나리오별 교통 시뮬레이션 결과 |
| `manifest_v5.csv` | 시나리오 구성, 통제 조건, 교통수요 및 학습·검증 분할 정보 |
| `edge_index.npy` | 도로 링크 연결 그래프 |
| `node_ids.npy` | 그래프 노드에 대응하는 도로 링크 ID |
| `norm_mean.npy` | 학습 데이터 기반 정규화 평균 |
| `norm_std.npy` | 학습 데이터 기반 정규화 표준편차 |
| `stgcn_*.pt` | 학습된 대리모델 체크포인트 |
| VDS Data | 실측 교통상태 비교 및 검증용 데이터 |

도로 네트워크 그래프는 그래프 구축 모듈에서 생성하며, 정규화 통계와 모델 체크포인트는 모델 학습 과정에서 생성한다.

## 6. Requirements

주요 실행 환경 및 Python 라이브러리는 다음과 같다.

- Python 3.8 or later
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- tqdm

PyTorch 및 PyTorch Geometric은 실행 환경의 CUDA 버전과 호환되는 버전을 사용해야 한다.

## 7. Usage

모든 실행 명령어는 `2026/` 디렉터리를 기준으로 한다.

### 7.1. 실행 환경 설정

```bash
cd 2026

export UNIQ_DATA_ROOT=/path/to/simulation_data
export UNIQ_OUTPUT_ROOT=/path/to/output
```

데이터 경로 및 모델 관련 설정은 `config.py`에서 변경할 수 있다.

### 7.2. 도로 네트워크 그래프 구축

```bash
python -m data.build_graph
```

도로 네트워크 Edge 정보를 기반으로 `edge_index.npy`와 `node_ids.npy`를 생성한다.

기존 학습 모델을 사용하는 경우 학습 당시의 그래프 및 노드 순서를 유지해야 한다.

### 7.3. 학습 데이터 사전 검증

```bash
python -m data.precheck
```

시나리오 목록, 통제·무통제 시나리오 매칭, 도로 네트워크 그래프 및 학습 데이터의 정합성을 검증한다.

### 7.4. 대리모델 학습 및 평가

```bash
python -m train.train
```

설정에 따른 STGCN 모델 학습 및 앙상블 구성을 수행하며, 학습 종료 후 예측 성능 및 추론 속도를 평가한다.

### 7.5. 교통 통제 시나리오 예측

```bash
python -m infer.predict_event --help
```

학습된 모델을 사용하여 교통 통제 시나리오의 교통상태 변화량을 예측하고, SALT 시뮬레이션 결과와 비교한다.

### 7.6. 학습 결과 백업

```bash
python -m train.backup_run --tag experiment_01
```

학습된 모델, 정규화 통계 및 성능 평가 결과를 백업한다.

## 8. Outputs

모델 학습 및 평가 결과는 `UNIQ_OUTPUT_ROOT`에 저장된다.

| Output | Description |
| --- | --- |
| `stgcn_*.pt` | 학습된 모델 체크포인트 |
| `norm_mean.npy`, `norm_std.npy` | 학습 데이터 기반 정규화 통계 |
| `training_log.csv` | 모델 학습 이력 |
| `metrics_*.csv` | 모델 예측 성능 및 기준모델 비교 결과 |
| `change_rate*.csv` | 교통 통제에 따른 교통상태 변화율 분석 결과 |
| `speed_bench_*.csv` | 대리모델 추론 시간 및 가속비 평가 결과 |
| `pred_out/` | 개별 교통 통제 시나리오에 대한 예측 및 분석 결과 |
| `runs_backup/` | 학습 및 평가 산출물 백업 |

## 9. Applications

본 기술은 다음과 같은 예외상황 교통 분석 및 시뮬레이션 응용에 활용할 수 있다.

- 도로 통제에 따른 시공간 교통상태 변화 예측
- 교통 통제 시나리오별 영향 범위 및 변화량 분석
- 교통 시뮬레이션 기반 예외상황 신속 분석
- 합성데이터 기반 교통상황 예측 모델 개발
- 교통 시뮬레이션 및 AI 대리모델의 연계 활용

## License

See [LICENSE](../LICENSE) for details.
