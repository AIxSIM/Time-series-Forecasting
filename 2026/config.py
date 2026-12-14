"""
프로젝트 공통 설정.

데이터 경로, 전처리 상수, 모델 구조, 학습 하이퍼파라미터를 이 파일 한 곳에서 정한다.
data/loader.py, train/train.py, infer/predict_event.py 가 모두 여기 값을 읽으므로
학습과 추론의 전처리가 서로 어긋나지 않는다.

경로
  DATA_ROOT   : 시뮬레이션 결과, manifest, 그래프 파일이 있는 폴더.
                환경변수 UNIQ_DATA_ROOT 로 바꿀 수 있다.
  OUTPUT_ROOT : 학습 산출물(체크포인트, 정규화 통계, 지표 CSV)을 쓰는 폴더.
                환경변수 UNIQ_OUTPUT_ROOT 로 바꿀 수 있고, 기본값은 DATA_ROOT 다.
"""
import os

# ── 경로 ─────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("UNIQ_DATA_ROOT",
                           "/home/hbh/project_UNIQ2/uniq-salt/yonggwon")
OUTPUT_ROOT = os.environ.get("UNIQ_OUTPUT_ROOT", DATA_ROOT)


def data_path(name):
    """DATA_ROOT 아래 경로를 만든다."""
    return os.path.join(DATA_ROOT, name)


def output_path(name):
    """OUTPUT_ROOT 아래 경로를 만든다."""
    return os.path.join(OUTPUT_ROOT, name)


SCENARIO_DIR = data_path("scenarios")            # 시나리오별 PeriodicOutput CSV 폴더
SCENARIO_GLOB = "*PeriodicOutput.csv"            # manifest 등 다른 CSV 가 섞이지 않도록 한정
EDGE_XML_PATH = data_path("2026DJ_edg.xml")       # 그래프를 만들 SALT edge 파일
EDGE_INDEX_PATH = data_path("edge_index.npy")     # 링크 연결 그래프 (data/build_graph.py 출력)
NODE_IDS_PATH = data_path("node_ids.npy")         # 그래프 노드 순서 = 링크 id 목록

# 시나리오 목록. 통제 링크, 개시·해제 시각, 무통제 짝(route_id), train/val 구분이 들어 있다.
# 231건 재편에서 229·230 의 route_id 가 바뀌었으므로 옛 manifest 를 쓰면
# delta 의 무통제 짝이 틀려 정답 자체가 오염된다.
MANIFEST_PATH = data_path("manifest_v5.csv")

NORM_MEAN_PATH = output_path("norm_mean.npy")      # 링크별 정규화 평균 (train 이 저장, infer 가 사용)
NORM_STD_PATH = output_path("norm_std.npy")        # 링크별 정규화 표준편차
TRAINING_LOG_PATH = output_path("training_log.csv")

# ── 전처리 ───────────────────────────────────────────────────────
# 분석 구간. 시뮬은 07:00~11:00 (25200~39600초) 이지만 10:00 이후에는 신규 출발이
# 없어 네트워크가 비워지기만 한다. 그 구간을 넣으면 모델이 "시간이 지나면
# 교통량이 사라진다"를 배우므로 10:00 에서 자른다.
ANALYSIS_BEGIN = 25200      # 07:00 (초)
ANALYSIS_END = 36000        # 10:00 (초, 미포함)

INTERVAL_MINUTES = 10       # PeriodicOutput 기록 주기
INPUT_MINUTES = 60          # 입력으로 보는 과거 길이
HORIZON_MINUTES = 30        # 예측할 미래 길이
INPUT_STEPS = INPUT_MINUTES // INTERVAL_MINUTES        # 입력 인터벌 수
HORIZON_STEPS = HORIZON_MINUTES // INTERVAL_MINUTES    # 예측 인터벌 수
INTERVAL_SECONDS = INTERVAL_MINUTES * 60
N_INTERVALS = (ANALYSIS_END - ANALYSIS_BEGIN) // INTERVAL_SECONDS

# 예측 대상 교통 특성 (PeriodicOutput CSV 의 열 이름)
FEATURES = ["VehPassed", "AverageSpeed", "WaitingQLength"]

# 입력 전용 통제 조건. event.xml 로 지정한 값이므로 시뮬레이터도 아는 정보이고,
# 예측 대상이 아니라 조건으로만 주어진다.
#   ctl_zone   : 통제 링크로부터의 홉 거리 감쇠 exp(-d). d 가 CONTROL_MAX_HOP 를 넘으면 0
#   ctl_active : 그 시각에 통제가 걸려 있으면 ctl_zone, 아니면 0
#   ctl_phase  : 통제 개시 시점 기준 상대 시간 (음수는 개시 전), ctl_zone 가중
CONTROL_FEATURES = ["ctl_zone", "ctl_active", "ctl_phase"]
USE_CONTROL_FEATURES = True     # False 면 통제 조건 없이 순수 예측 과제가 된다
CONTROL_MAX_HOP = 3             # 통제 영향권으로 볼 홉 수
CONTROL_PHASE_SCALE = 6         # ctl_phase 정규화 척도(인터벌 수). 6 = 60분

# 예측 대상 정식화
#   "abs"   : 교통량 절대값을 맞힌다. 모델 용량 대부분이 평상시 재현에 쓰인다.
#   "delta" : 같은 route 의 무통제 시나리오와의 차이를 맞힌다. 통제가 만든 변화량만
#             학습 대상이 되므로 대리모델 목적에 맞는다.
TARGET = "delta"

# ── 모델 구조 ────────────────────────────────────────────────────
SPATIAL_LAYER = "gcn"           # 공간 계층 종류. "gcn" 또는 "gat"
HIDDEN_CHANNELS = 64            # 공간 계층 출력 채널. 16 이면 과소적합했다
TEMPORAL_CHANNELS = 64          # 시간 합성곱 출력 채널
GNN_LAYERS = 2                  # 공간 계층 수 = 정보가 전달되는 홉 수 (over-smoothing 때문에 2)
DROPOUT = 0.1                   # 공간 계층 사이 dropout. 0 이면 사용 안 함
NODE_EMBEDDING_DIM = 0          # 링크 정체성 임베딩 차원. 0 이면 사용 안 함
SLOT_EMBEDDING_DIM = 8          # 시간 슬롯(하루 중 몇 번째 창인지) 임베딩 차원. 0 이면 사용 안 함
ZERO_INIT_OUTPUT = True         # 출력층을 0 으로 초기화해 학습 시작점을 링크 평균으로 둔다
RESIDUAL_GATE = True            # 출력 = alpha * 마지막 관측 + 모델 출력. alpha 는 0 에서 시작해 학습된다
SYMMETRIC_GRAPH = True          # 그래프를 무향으로 대칭화할지


def checkpoint_path(seed):
    """시드별 체크포인트 파일 경로."""
    return output_path("stgcn_%s_s%d.pt" % (SPATIAL_LAYER, seed))


# ── 학습 ─────────────────────────────────────────────────────────
EPOCHS = 300
LEARNING_RATE = 0.0001          # 차분 과제는 값 범위가 좁아 0.01 이면 초반에 지나친다
WEIGHT_DECAY = 1e-4             # L2 정규화
ENSEMBLE_SIZE = 3               # 시드를 바꿔 이만큼 학습하고 예측을 평균한다. 1 이면 단일 모델
BATCH_SIZE = 8                  # 노드가 많아 크게 잡으면 GPU 메모리가 부족하다
PATIENCE = 12                   # val 이 이만큼 개선 없으면 조기 종료
EVAL_EVERY = 1                  # 몇 에폭마다 val 을 잴지
LOG_EVERY = 10                  # 몇 에폭마다 진행 요약을 한 줄 남길지
PREDICT_CHUNK = 32              # 추론 시 한 번에 넣을 샘플 수
SEED = 0

# 정규화
#   "global" : 전 링크 공통 z-score. 링크별 수준 차이가 사라져 성능이 크게 떨어진다.
#   "link"   : 링크마다 자기 평균과 표준편차로 정규화한다.
NORMALIZATION = "link"
STD_FLOOR_QUANTILE = 0.25       # 링크별 std 하한 = 전체 링크 std 분포의 이 분위수

# 통제 영향권 링크만 남기고 학습할지. 전체 링크 중 통제 영향은 6% 남짓에만
# 나타나므로, 영향권만 남기면 손실이 통제 반응에 집중된다.
ZONE_ONLY = True
ZONE_HOP = 3                    # 학습 대상으로 남길 홉 수 (전 시나리오 통제 링크의 합집합 기준)
INFLUENCE_HOP = 2               # 평가 분해에서 통제 영향권으로 볼 홉 수

# 통제 개시 전 출력을 0 으로 강제할지. 시험 결과 전 지표가 소폭 나빠져 끈다.
PRE_ONSET_GATE = False

# ── 평가 ─────────────────────────────────────────────────────────
# 변화율 계산에서 분모(무통제 값)가 이 값보다 작은 셀은 제외한다.
# 통행이 거의 없는 링크에서 비율이 발산하기 때문이다.
RATE_MIN_BASE = {"VehPassed": 5.0,
                 "AverageSpeed": 1.0,
                 "WaitingQLength": 20.0}

SPEED_BENCH = True              # 추론 속도와 SALT 대비 가속비를 측정할지
SIM_MINUTES_PER_RUN = 15        # SALT 1런 실측 소요 시간(분). 가속비 계산 기준
SPEED_REPEAT = 50               # 속도 측정 반복 횟수 (중위값 사용)
SPEED_BATCH_SIZES = [1, 8, 32]  # 속도를 잴 배치 크기
