"""
예측 성능 지표와 기준선 예측기.

train/train.py 가 STGCN 예측을 두 기준선과 비교할 때 쓴다.

기준선
  persistence (직전값 유지)   : 입력의 마지막 값을 미래 모든 인터벌에 그대로 쓴다.
                                이것을 못 이기면 모델이 배운 것이 없다고 본다.
  historical average (시간대 평균) : train 분할에서 시간대 x 링크 x 특성 평균표를 만들어 쓴다.
                                "아무 일도 없었다면 이랬을 값" 이다. 이것을 못 이기면
                                모델이 통제 상황을 반영하지 못한다는 뜻이다.

지표
  예측 인터벌(10/20/30분 뒤)별, 특성별 MAE, RMSE, bias 와
  기준선 대비 개선율(skill = 1 - 모델 MAE / 기준선 MAE)을 계산한다.

배열 축 순서
  이 모듈은 샘플, 인터벌, 링크, 특성 순서를 쓴다. train/train.py 는
  샘플, 링크, 인터벌, 특성 순서라서 넘기기 전에 축을 바꾼다(to_eval_layout).
  groups 는 샘플별 시나리오 번호이고, 같은 시나리오의 윈도우는 시간 순서대로
  한 칸 간격으로 놓여 있어야 한다.

직접 실행하면 합성 데이터로 출력 형식을 확인한다.
"""
import csv

import numpy as np

import config

FEATURES = tuple(config.FEATURES)


# ── 기준선 1: 직전값 유지 ───────────────────────────────────────
def persistence_forecast(inputs, horizon_steps):
    """입력의 마지막 인터벌 값을 horizon_steps 번 반복한 예측을 돌려준다."""
    last_value = inputs[:, -1]
    return np.repeat(last_value[:, None, ...], horizon_steps, axis=1)


# ── 기준선 2: 시간대 평균 ───────────────────────────────────────
def infer_slots(groups, input_steps):
    """각 윈도우의 첫 예측 인터벌이 시나리오 안에서 몇 번째 인터벌인지 복원한다.

    모든 시나리오가 같은 시뮬레이션 시간 창을 쓰므로 이 번호가 곧 시간대다.
    같은 groups 값의 윈도우가 시간 순서대로 한 칸 간격으로 놓여 있다고 가정한다.
    """
    groups = np.asarray(groups)
    slots = np.empty(len(groups), dtype=int)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        slots[indices] = np.arange(len(indices)) + input_steps
    return slots


def fit_historical_average(train_targets, train_slots, n_slots):
    """train 분할의 정답으로 시간대 x 링크 x 특성 평균표를 만든다.

    관측이 없던 시간대 칸은 그 링크의 전 시간대 평균으로 채운다.
    val 데이터를 넣으면 누출이므로 train 분할만 넣어야 한다.
    """
    train_targets = np.asarray(train_targets, dtype=float)
    _, horizon_steps, n_nodes, n_features = train_targets.shape
    sums = np.zeros((n_slots, n_nodes, n_features))
    counts = np.zeros((n_slots, n_nodes, n_features))

    for horizon in range(horizon_steps):
        slot = np.clip(train_slots + horizon, 0, n_slots - 1)
        values = train_targets[:, horizon]
        finite = np.isfinite(values)
        np.add.at(sums, slot, np.where(finite, values, 0.0))
        np.add.at(counts, slot, finite.astype(float))

    with np.errstate(invalid="ignore", divide="ignore"):
        table = sums / counts

    link_mean = np.nanmean(table, axis=0)
    link_mean = np.where(np.isfinite(link_mean), link_mean, 0.0)
    table = np.where(np.isfinite(table), table, link_mean[None, ...])
    return table


def historical_average_forecast(table, slots, horizon_steps):
    """평균표에서 각 윈도우의 예측 인터벌에 해당하는 값을 꺼낸다."""
    n_slots = table.shape[0]
    slot_index = np.clip(np.asarray(slots)[:, None] + np.arange(horizon_steps)[None, :],
                         0, n_slots - 1)
    return table[slot_index]


# ── 지표 ─────────────────────────────────────────────────────────
def metrics_by_horizon(y_true, y_pred, feature_names=FEATURES, link_mask=None,
                       interval_minutes=10):
    """예측 인터벌별, 특성별 MAE, RMSE, bias 를 계산한다.

    link_mask 를 주면 True 인 링크만 평가한다.
    한 (예측 인터벌, 특성) 조합이 한 행인 dict 목록을 돌려준다.
    horizon 이 0 인 행은 모든 예측 인터벌을 합친 결과다.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("shape 불일치: %s vs %s" % (y_true.shape, y_pred.shape))

    _, horizon_steps, _, n_features = y_true.shape
    if link_mask is not None:
        link_mask = np.asarray(link_mask, dtype=bool)
        y_true = y_true[:, :, link_mask]
        y_pred = y_pred[:, :, link_mask]

    names = (list(feature_names)[:n_features]
             + ["f%d" % index for index in range(len(feature_names), n_features)])
    rows = []

    def one_row(truth, prediction, horizon_label, minutes, feature_name):
        finite = np.isfinite(truth) & np.isfinite(prediction)
        n_cells = int(finite.sum())
        if n_cells == 0:
            return dict(horizon=horizon_label, minutes=minutes, feature=feature_name,
                        n=0, mae=np.nan, rmse=np.nan, bias=np.nan, mean_true=np.nan)
        error = prediction[finite] - truth[finite]
        return dict(
            horizon=horizon_label, minutes=minutes, feature=feature_name, n=n_cells,
            mae=float(np.mean(np.abs(error))),
            rmse=float(np.sqrt(np.mean(error ** 2))),
            bias=float(np.mean(error)),              # 부호로 과대/과소 예측을 본다
            mean_true=float(np.mean(truth[finite])),  # 오차 크기를 가늠할 기준
        )

    for feature in range(n_features):
        for horizon in range(horizon_steps):
            rows.append(one_row(y_true[:, horizon, :, feature], y_pred[:, horizon, :, feature],
                                horizon + 1, (horizon + 1) * interval_minutes, names[feature]))
        rows.append(one_row(y_true[..., feature], y_pred[..., feature], 0, 0, names[feature]))
    return rows


def skill_score(model_rows, baseline_rows):
    """기준선 대비 개선율 1 - 모델 MAE / 기준선 MAE 를 행마다 계산한다.

    0 보다 크면 기준선보다 낫고, 0 이하면 기준선만 못하다.
    """
    def row_key(row):
        return (row["feature"], row["horizon"])

    baseline_mae = {row_key(row): row["mae"] for row in baseline_rows}
    scores = []
    for row in model_rows:
        base = baseline_mae.get(row_key(row), np.nan)
        if not np.isfinite(base) or base == 0:
            skill = np.nan
        else:
            skill = 1.0 - row["mae"] / base
        scores.append(dict(feature=row["feature"], horizon=row["horizon"],
                           minutes=row["minutes"], mae=row["mae"], baseline_mae=base,
                           skill=skill))
    return scores


# ── 출력 ─────────────────────────────────────────────────────────
def print_table(rows, title=None, columns=None):
    """dict 목록을 열 너비를 맞춘 표로 출력한다."""
    if title:
        print("\n" + title)
        print("-" * max(len(title), 64))
    if not rows:
        print("(비어 있음)")
        return
    columns = columns or list(rows[0].keys())
    widths = {column: max(len(str(column)), *(len(_format_value(row.get(column))) for row in rows))
              for column in columns}
    print("  ".join(str(column).rjust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(_format_value(row.get(column)).rjust(widths[column]) for column in columns))


def _format_value(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        if not np.isfinite(value):
            return "nan"
        return "%.3f" % value
    return str(value)


def write_csv(rows, path):
    """dict 목록을 utf-8-sig CSV 로 저장한다."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", path)


def evaluate_all(val_inputs, val_targets, model_predictions, train_inputs, train_targets,
                 train_groups, val_groups, input_steps, feature_names=FEATURES,
                 link_mask=None, n_slots=None):
    """모델과 기준선 2종을 한 번에 평가해 표를 출력하고, 모델별 지표 행 목록을 돌려준다.

    반환값은 "persistence", "hist_avg", "STGCN" 을 키로 하는 dict 다.
    """
    horizon_steps = val_targets.shape[1]

    train_slots = infer_slots(train_groups, input_steps)
    val_slots = infer_slots(val_groups, input_steps)
    if n_slots is None:
        n_slots = int(max(train_slots.max(), val_slots.max())) + horizon_steps + 1

    predictions = {
        "persistence": persistence_forecast(val_inputs, horizon_steps),
        "hist_avg": historical_average_forecast(
            fit_historical_average(train_targets, train_slots, n_slots), val_slots, horizon_steps),
        "STGCN": model_predictions,
    }

    results = {}
    for name, prediction in predictions.items():
        rows = metrics_by_horizon(val_targets, prediction, feature_names, link_mask)
        results[name] = rows
        print_table([row for row in rows if row["horizon"] != 0],
                    "[%s] 지평선별 지표" % name,
                    columns=["feature", "horizon", "minutes", "mae", "rmse", "bias", "mean_true"])

    print_table(skill_score(results["STGCN"], results["persistence"]),
                "STGCN vs 직전값 유지 (skill > 0 이면 개선)",
                columns=["feature", "horizon", "minutes", "mae", "baseline_mae", "skill"])
    print_table(skill_score(results["STGCN"], results["hist_avg"]),
                "STGCN vs 시간대 평균 (skill <= 0 이면 통제 상황 미반영 의심)",
                columns=["feature", "horizon", "minutes", "mae", "baseline_mae", "skill"])
    return results


def main():
    """합성 데이터로 evaluate_all 의 출력 형식을 확인한다."""
    generator = np.random.default_rng(0)
    n_nodes, n_features, input_steps, horizon_steps = 40, 3, 6, 3
    n_scenarios, n_windows = 8, 12

    inputs = []
    targets = []
    groups = []
    n_steps = n_windows + input_steps + horizon_steps
    time_of_day = np.sin(np.arange(n_steps)[:, None, None] / 3.0) * 8
    for scenario in range(n_scenarios):
        level = generator.uniform(20, 45, size=(1, n_nodes, n_features))
        random_walk = np.cumsum(generator.normal(0, 1.2, size=(n_steps, n_nodes, n_features)),
                                axis=0)
        series = np.clip(level + time_of_day + random_walk, 0, None)
        for start in range(n_windows):
            inputs.append(series[start:start + input_steps])
            targets.append(series[start + input_steps:start + input_steps + horizon_steps])
            groups.append(scenario)
    inputs = np.array(inputs)
    targets = np.array(targets)
    groups = np.array(groups)

    train_mask = np.isin(groups, range(6))
    val_mask = np.isin(groups, [6, 7])
    fake_prediction = targets[val_mask] + generator.normal(0, 2.0, size=targets[val_mask].shape)

    print("X", inputs.shape, " Y", targets.shape, " groups", groups.shape)
    evaluate_all(inputs[val_mask], targets[val_mask], fake_prediction,
                 inputs[train_mask], targets[train_mask],
                 groups[train_mask], groups[val_mask], input_steps)


if __name__ == "__main__":
    main()
