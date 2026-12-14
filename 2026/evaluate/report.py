"""
학습된 STGCN 앙상블의 성능 보고.

train/train.py 가 학습을 마친 뒤 report_all() 을 호출한다. 모든 값은 val 분할 기준이다.

보고 항목
  1. 기준선 대비 평가   : 예측 인터벌별 MAE/RMSE 를 직전값 유지(persistence),
                         시간대 평균(hist_avg)과 비교하고 H=1 에서 기준선을 이겼는지 판정한다.
                         → metrics_stgcn_gcn.csv, metrics_persistence.csv, metrics_hist_avg.csv
  2. 국면·영향권 분해   : 전체 평균에서는 쉬운 사전 국면이 전이·활성 국면의 오차를 가리므로
                         국면별, 영향권 안팎별로 MAE 와 상대 MAE(%)를 나눠 본다.
                         train 과 val MAE 격차로 과소·과대적합도 본다.
                         → metrics_breakdown_gcn.csv
  3. 변화율            : 예측한 변화량을 무통제 값으로 나눠 "통제로 몇 % 변했는가" 로 바꾸고
                         SALT 정답과 비교한다. 국면 x 영향권, 규모 x 방향, 시나리오별로 낸다.
                         → change_rate_gcn.csv, change_rate_by_scenario_gcn.csv
  4. 추론 속도         : 배치 크기별 샘플당 추론 시간을 재서 SALT 1런 대비 가속비를 계산한다.
                         → speed_bench_gcn.csv

파일은 모두 config.OUTPUT_ROOT 에 저장한다.
"""
import platform
import time

import numpy as np
import pandas as pd
import torch

import config
from data.graph_utils import manifest_rows
from evaluate import metrics

PHASES = ["사전", "전이", "활성"]
SIZE_LABELS = {"sml": "소", "mid": "중", "lrg": "대"}


# ── 예측 ─────────────────────────────────────────────────────────
@torch.no_grad()
def predict_denorm(model, inputs, slots, future_mask, data, chunk=config.PREDICT_CHUNK):
    """정규화된 입력으로 예측하고 원단위로 되돌린 numpy 배열을 돌려준다."""
    model.eval()
    outputs = []
    for start in range(0, inputs.shape[0], chunk):
        end = start + chunk
        mask_batch = None
        if future_mask is not None:
            mask_batch = future_mask[start:end].to(data.device)
        prediction = model(inputs[start:end].to(data.device), data.edge_index,
                           slots[start:end].to(data.device), mask_batch)
        prediction = prediction * data.std_tensor + data.mean_tensor
        outputs.append(prediction.cpu().numpy())
    model.train()
    return np.concatenate(outputs, axis=0)


def predict_ensemble(models, inputs, slots, future_mask, data):
    """모델별 원단위 예측의 평균을 돌려준다."""
    total = None
    for model in models:
        prediction = predict_denorm(model, inputs, slots, future_mask, data)
        total = prediction if total is None else total + prediction
    return total / len(models)


def to_eval_layout(values):
    """샘플, 링크, 인터벌, 특성 순서를 evaluate/metrics.py 의 샘플, 인터벌, 링크, 특성 순서로 바꾼다."""
    return np.transpose(values, (0, 2, 1, 3))


# ── 1. 기준선 대비 평가 ─────────────────────────────────────────
def report_baselines(data, models, val_prediction):
    """앙상블 효과, 지평선별 지표, 기준선 대비 개선율과 H=1 판정을 출력하고 CSV 로 저장한다."""
    print("\n=== 기준선 대비 / 지평선별 평가 ===")
    features = config.FEATURES
    val_targets_raw = data.targets[data.val_mask]
    if config.ENSEMBLE_SIZE > 1:
        single_prediction = predict_denorm(models[0], data.val_inputs, data.val_slots,
                                           data.val_future_mask, data)
        single_mae = np.abs(single_prediction - val_targets_raw).mean(axis=(0, 1, 2))
        ensemble_mae = np.abs(val_prediction - val_targets_raw).mean(axis=(0, 1, 2))
        print("앙상블 효과 (val MAE)")
        for index, name in enumerate(features):
            print(f"  {name:16s} 단일 {single_mae[index]:8.3f} → 앙상블 {ensemble_mae[index]:8.3f}  "
                  f"({(1 - ensemble_mae[index]/single_mae[index])*100:+.1f}%)")

    # metrics.py 는 입력으로 persistence 를 만들므로 교통 채널만 넘긴다.
    # 통제 조건까지 넘기면 기준선 채널 수가 정답과 맞지 않는다.
    out_features = data.out_features
    val_inputs_eval = to_eval_layout(data.inputs[data.val_mask][..., :out_features])
    val_targets_eval = to_eval_layout(val_targets_raw)
    val_prediction_eval = to_eval_layout(val_prediction)
    train_inputs_eval = to_eval_layout(data.inputs[data.train_mask][..., :out_features])
    train_targets_eval = to_eval_layout(data.targets[data.train_mask])

    train_groups = data.groups[data.train_mask]
    val_groups = data.groups[data.val_mask]

    val_slots = metrics.infer_slots(val_groups, config.INPUT_STEPS)
    _, windows_per_scenario = np.unique(val_groups, return_counts=True)
    print(f"val 시간대 슬롯 범위: {val_slots.min()} ~ {val_slots.max()} "
          f"(시나리오당 윈도우 {windows_per_scenario.min()}~{windows_per_scenario.max()}개)")
    if windows_per_scenario.min() != windows_per_scenario.max():
        print("  ⚠ 시나리오마다 윈도우 수가 다릅니다. 시간 창이 동일한지 확인하세요.")
    n_intervals = int(windows_per_scenario.max()) + config.INPUT_STEPS + config.HORIZON_STEPS - 1
    print(f"  → 시나리오당 인터벌 {n_intervals}개로 추정")
    if n_intervals > 18:
        print(f"  ⚠ 분석 구간은 07:00-10:00 (18인터벌) 이어야 합니다. "
              f"10:00 이후는 신규 출발이 없는 배출 구간이므로 "
              f"data/loader.py 에서 잘라내세요. (현재 윈도우 {windows_per_scenario.max()} → 10 이 되어야 함)")

    results = metrics.evaluate_all(
        val_inputs_eval, val_targets_eval, val_prediction_eval,
        train_inputs_eval, train_targets_eval,
        train_groups, val_groups, input_steps=config.INPUT_STEPS, feature_names=features,
    )
    metrics.write_csv(results["STGCN"],
                      config.output_path(f"metrics_stgcn_{config.SPATIAL_LAYER}.csv"))
    metrics.write_csv(results["persistence"], config.output_path("metrics_persistence.csv"))
    metrics.write_csv(results["hist_avg"], config.output_path("metrics_hist_avg.csv"))

    model_mae = {row["feature"]: row["mae"] for row in results["STGCN"] if row["horizon"] == 1}
    persistence_mae = {row["feature"]: row["mae"]
                       for row in results["persistence"] if row["horizon"] == 1}
    historical_mae = {row["feature"]: row["mae"]
                      for row in results["hist_avg"] if row["horizon"] == 1}
    print("\n[기준선 대비 개선율]  (skill 을 % 로 환산)")
    for name in features:
        if name not in model_mae:
            continue
        if persistence_mae.get(name):
            versus_persistence = (1 - model_mae[name] / persistence_mae[name]) * 100
        else:
            versus_persistence = float("nan")
        if historical_mae.get(name):
            versus_historical = (1 - model_mae[name] / historical_mae[name]) * 100
        else:
            versus_historical = float("nan")
        print(f"  {name:16s} vs 직전값유지 {versus_persistence:+6.1f}%   "
              f"vs 시간대평균 {versus_historical:+6.1f}%")

    print("\n[H=1 판정]")
    for name in features:
        if name not in model_mae:
            continue
        flags = []
        if model_mae[name] >= persistence_mae.get(name, np.inf):
            flags.append("직전값 유지에 미달 → 학습 점검 필요")
        if model_mae[name] >= historical_mae.get(name, np.inf):
            flags.append("시간대 평균에 미달 → 통제 상황 미반영 의심")
        verdict = "  ⚠ " + " · ".join(flags) if flags else "  OK"
        print(f"  {name:16s} MAE {model_mae[name]:.3f}  "
              f"(persistence {persistence_mae.get(name, float('nan')):.3f} / "
              f"hist_avg {historical_mae.get(name, float('nan')):.3f})" + verdict)


# ── 2. 국면·영향권 분해 ─────────────────────────────────────────
def select_cells(prediction, truth, sample_mask=None, link_mask=None):
    """샘플 마스크와 링크 마스크로 예측과 정답을 같이 자른다."""
    if sample_mask is not None:
        prediction = prediction[sample_mask]
        truth = truth[sample_mask]
    if link_mask is not None:
        prediction = prediction[:, link_mask]
        truth = truth[:, link_mask]
    return prediction, truth


def mae_by(prediction, truth, sample_mask=None, link_mask=None):
    """고른 셀의 특성별 MAE. 고른 셀이 없으면 None."""
    prediction, truth = select_cells(prediction, truth, sample_mask, link_mask)
    if prediction.size == 0:
        return None
    return np.abs(prediction - truth).mean(axis=(0, 1, 2))


def relative_mae_by(prediction, truth, sample_mask=None, link_mask=None):
    """상대 MAE(%) = MAE / 정답의 평균 절대값 x 100.

    차분 예측이라 정답 평균이 0 근처여서 보통의 MAPE 는 발산한다. 분모를 |정답| 평균으로
    두면 "변화량 크기 대비 몇 % 틀리는가" 로 읽힌다. 통제 개시 전처럼 정답이 거의 0 이라
    분모가 RATE_MIN_BASE 의 5% 이하이면 비율이 무의미하므로 NaN 으로 둔다.
    """
    prediction, truth = select_cells(prediction, truth, sample_mask, link_mask)
    if prediction.size == 0:
        return None
    numerator = np.abs(prediction - truth).mean(axis=(0, 1, 2))
    denominator = np.abs(truth).mean(axis=(0, 1, 2))
    threshold = np.array([config.RATE_MIN_BASE.get(name, 0.0) * 0.05 for name in config.FEATURES],
                         dtype=float)
    return numerator / np.where(denominator > threshold, denominator, np.nan) * 100.0


def make_persistence(val_inputs_raw, out_features):
    """마지막 입력 인터벌의 교통 특성을 예측 인터벌 수만큼 반복한 기준선 예측."""
    return np.repeat(val_inputs_raw[:, :, -1:, :out_features], config.HORIZON_STEPS, axis=2)


def make_hist_avg(train_slots, train_targets_raw, val_slots, n_slots):
    """train 정답으로 절대 인터벌 x 링크 x 특성 평균을 만들고 val 윈도우 위치에 채운 기준선 예측.

    슬롯 s 인 윈도우의 예측은 인터벌 s+INPUT_STEPS 부터 HORIZON_STEPS 칸을 덮는다.
    """
    input_steps = config.INPUT_STEPS
    horizon_steps = config.HORIZON_STEPS
    n_steps = n_slots + input_steps + horizon_steps
    sums = np.zeros((n_steps, train_targets_raw.shape[1], train_targets_raw.shape[3]),
                    dtype=np.float64)
    counts = np.zeros(n_steps, dtype=np.int64)
    for sample, slot in enumerate(train_slots):
        for horizon in range(horizon_steps):
            sums[slot + input_steps + horizon] += train_targets_raw[sample, :, horizon, :]
            counts[slot + input_steps + horizon] += 1
    counts = np.maximum(counts, 1)
    average = (sums / counts[:, None, None]).astype(np.float32)
    forecast = np.empty((len(val_slots), train_targets_raw.shape[1], horizon_steps,
                         train_targets_raw.shape[3]), dtype=np.float32)
    for sample, slot in enumerate(val_slots):
        for horizon in range(horizon_steps):
            forecast[sample, :, horizon, :] = average[slot + input_steps + horizon]
    return forecast


def print_breakdown(title, cuts, predictions, truth, rows):
    """cuts 의 각 구분마다 모델별 MAE 와 상대 MAE 를 출력하고 rows 에 추가한다.

    cuts 는 (라벨, 샘플 마스크, 링크 마스크, 샘플 수) 목록이다.
    """
    features = config.FEATURES
    print(f"\n[{title}]")
    label_width = max(len(cut[0]) for cut in cuts)
    print(" " * (label_width + 20) + "  ".join(f"{name[:12]:>16}" for name in features))
    print(" " * (label_width + 20) + "  ".join(f"{'MAE (상대%)':>16}" for _ in features))
    for label, sample_mask, link_mask, n_samples in cuts:
        for model_name, prediction in predictions.items():
            mae = mae_by(prediction, truth, sample_mask=sample_mask, link_mask=link_mask)
            relative = relative_mae_by(prediction, truth, sample_mask=sample_mask,
                                       link_mask=link_mask)
            if mae is None:
                continue
            if model_name == "STGCN":
                tag = f"{label:<{label_width}} n={n_samples:<5d}"
            else:
                tag = " " * (label_width + 8)
            cells = []
            for index in range(len(features)):
                if np.isfinite(relative[index]):
                    cells.append(f"{mae[index]:8.3f} ({relative[index]:5.1f}%)")
                else:
                    cells.append(f"{mae[index]:8.3f} (    —)")
            print(f"{tag}{model_name:<12s}" + "  ".join(cells))
            row = dict(구분=title, 값=label, 모델=model_name, n=int(n_samples))
            for index, name in enumerate(features):
                row[name] = float(mae[index])
            for index, name in enumerate(features):
                row[f"{name}_상대%"] = float(relative[index])
            rows.append(row)
        print()


def report_breakdown(data, models, val_prediction):
    """국면별, 영향권별 MAE 와 train/val 격차를 출력하고 metrics_breakdown_*.csv 로 저장한다."""
    features = config.FEATURES
    val_truth = data.targets[data.val_mask]
    predictions = {
        "STGCN": val_prediction,
        "persistence": make_persistence(data.inputs[data.val_mask], data.out_features),
        "hist_avg": make_hist_avg(data.slots[data.train_mask], data.targets[data.train_mask],
                                  data.slots[data.val_mask], data.n_slots),
    }
    rows = []
    influence_mask = data.influence_mask
    val_regime = data.regime[data.val_mask] if data.regime is not None else None

    if val_regime is not None:
        cuts = [(phase, val_regime == phase, None, int((val_regime == phase).sum()))
                for phase in PHASES if (val_regime == phase).sum() > 0]
        if cuts:
            print_breakdown("국면별 MAE", cuts, predictions, val_truth, rows)
    else:
        print("\n  manifest.csv 가 없어 국면 분해를 건너뜁니다.")

    if influence_mask is not None:
        print_breakdown("영향권별 MAE",
                        [("영향권 내", None, influence_mask, int(influence_mask.sum())),
                         ("영향권 밖", None, ~influence_mask, int((~influence_mask).sum()))],
                        predictions, val_truth, rows)
        if val_regime is not None:
            cuts = [(f"{phase}·영향권내", val_regime == phase, influence_mask,
                     int((val_regime == phase).sum()))
                    for phase in PHASES if (val_regime == phase).sum() > 0]
            if cuts:
                print_breakdown("국면 x 영향권 MAE", cuts, predictions, val_truth, rows)
    else:
        print("  통제 링크 정보가 없어 영향권 분해를 건너뜁니다.")

    # 과소적합/과대적합 판별용 train-val 격차
    print("\n[train vs val MAE]  (격차가 작으면 데이터보다 모델 표현력이 병목)")
    train_prediction = predict_ensemble(models, data.train_inputs, data.train_slots,
                                        data.train_future_mask, data)
    train_truth = data.targets[data.train_mask]
    train_mae = mae_by(train_prediction, train_truth)
    val_mae = mae_by(val_prediction, val_truth)
    train_relative = relative_mae_by(train_prediction, train_truth)
    val_relative = relative_mae_by(val_prediction, val_truth)
    feature_range = range(len(features))
    print(" " * 14 + "  ".join(f"{name[:12]:>16}" for name in features))
    print(f"  {'train':<12s}" + "  ".join(f"{train_mae[index]:8.3f} ({train_relative[index]:5.1f}%)"
                                          for index in feature_range))
    print(f"  {'val':<12s}" + "  ".join(f"{val_mae[index]:8.3f} ({val_relative[index]:5.1f}%)"
                                        for index in feature_range))
    print(f"  {'격차':<12s}" + "  ".join(f"{(val_mae[index]/train_mae[index]-1)*100:15.1f}%"
                                       for index in feature_range))
    train_row = dict(구분="train_val", 값="train", 모델="STGCN", n=int(data.train_inputs.shape[0]))
    for index, name in enumerate(features):
        train_row[name] = float(train_mae[index])
    rows.append(train_row)
    val_row = dict(구분="train_val", 값="val", 모델="STGCN", n=int(data.val_inputs.shape[0]))
    for index, name in enumerate(features):
        val_row[name] = float(val_mae[index])
    rows.append(val_row)

    if rows:
        file_name = f"metrics_breakdown_{config.SPATIAL_LAYER}.csv"
        pd.DataFrame(rows).to_csv(config.output_path(file_name), index=False, encoding="utf-8-sig")
        print(f"\n분해 결과 저장: {file_name}")


# ── 3. 변화율 ────────────────────────────────────────────────────
def change_rate(delta, baseline, feature_index, sample_mask=None, link_mask=None):
    """변화율(%) = 변화량 합 / 무통제 값 합 x 100. 변화율과 사용한 셀 수를 돌려준다.

    셀마다 나눈 비율의 평균이 아니라 합계의 비율을 쓴다. 셀마다 나누면 분모가 작은
    링크에서 값이 발산해 평균이 왜곡되기 때문이다. 무통제 값이 RATE_MIN_BASE 미만인
    셀은 뺀다. 남는 셀이 없으면 (None, 0) 이다.
    """
    delta = delta[..., feature_index]
    baseline = baseline[..., feature_index]
    if sample_mask is not None:
        delta = delta[sample_mask]
        baseline = baseline[sample_mask]
    if link_mask is not None:
        delta = delta[:, link_mask]
        baseline = baseline[:, link_mask]
    threshold = config.RATE_MIN_BASE.get(config.FEATURES[feature_index], 0.0)
    usable = baseline >= threshold
    if usable.sum() == 0:
        return None, 0
    return float(delta[usable].sum() / baseline[usable].sum() * 100.0), int(usable.sum())


def print_rate_block(title, cuts, val_truth, val_prediction, val_baselines, rate_rows):
    """cuts 의 각 구분마다 SALT 정답과 모델 예측의 변화율을 출력하고 rate_rows 에 추가한다.

    cuts 는 (라벨, 샘플 마스크, 링크 마스크) 목록이다.
    """
    features = config.FEATURES
    print(f"\n[{title}]")
    label_width = max(len(cut[0]) for cut in cuts)
    print(" " * (label_width + 3) + "  ".join(f"{name[:12]:>24}" for name in features))
    print(" " * (label_width + 3) + "  ".join(f"{'실측 / 예측 (셀수)':>24}" for _ in features))
    for label, sample_mask, link_mask in cuts:
        cells = []
        record = dict(구분=title, 값=label)
        for index, name in enumerate(features):
            true_rate, n_cells = change_rate(val_truth, val_baselines, index, sample_mask, link_mask)
            predicted_rate, _ = change_rate(val_prediction, val_baselines, index,
                                            sample_mask, link_mask)
            if true_rate is None:
                cells.append(f"{'—':>24}")
                continue
            cells.append(f"{true_rate:+8.2f}% /{predicted_rate:+8.2f}% ({n_cells//1000}k)")
            record[f"{name}_실측%"] = round(true_rate, 3)
            record[f"{name}_예측%"] = round(predicted_rate, 3)
            record[f"{name}_오차%p"] = round(predicted_rate - true_rate, 3)
        print(f"  {label:<{label_width}} " + "  ".join(cells))
        rate_rows.append(record)


def report_change_rate(data, val_prediction):
    """무통제 대비 변화율을 국면 x 영향권, 규모 x 방향, 시나리오별로 출력하고 CSV 로 저장한다."""
    if data.baselines is None or np.abs(data.baselines).max() == 0:
        print("\n변화율 산출 생략 — TARGET='delta' 로 로드해야 무통제 기준값이 확보됩니다.")
        return
    features = config.FEATURES
    val_baselines = data.baselines[data.val_mask]
    val_truth = data.targets[data.val_mask]
    influence_mask = data.influence_mask
    print("\n" + "=" * 72)
    print("통제 전(무통제) 대비 변화율 (%)")
    print("=" * 72)
    print("  음수 = 감소. SALT 는 통제 구역 차량을 텔레포트로 제거하고 전 에이전트가")
    print("  통제를 반영해 재라우팅하므로 통제 구역·인접부는 통행량이 감소한다.")
    print(f"  분모 하한: {config.RATE_MIN_BASE}")
    rate_rows = []

    if data.regime is not None and influence_mask is not None:
        val_regime = data.regime[data.val_mask]
        cuts = [(f"{phase}·영향권내", val_regime == phase, influence_mask)
                for phase in PHASES if (val_regime == phase).sum()]
        cuts += [(f"{phase}·영향권밖", val_regime == phase, ~influence_mask)
                 for phase in PHASES if (val_regime == phase).sum()]
        if cuts:
            print_rate_block("국면 x 영향권", cuts, val_truth, val_prediction, val_baselines,
                             rate_rows)

    # 규모 x 방향 (활성 국면, 영향권 내): 보고서 본문용 핵심 표
    if data.manifest_path and data.regime is not None and influence_mask is not None:
        manifest = manifest_rows(data.manifest_path)
        scenario_ids = manifest.scenario_id.astype(str)
        size_of = dict(zip(scenario_ids, manifest.size_class))
        direction_of = dict(zip(scenario_ids, manifest.direction))
        corridor_of = dict(zip(scenario_ids, manifest.corr_id))
        val_groups = data.groups[data.val_mask]
        active = data.regime[data.val_mask] == "활성"
        cuts = []
        for size in ["lrg", "mid", "sml"]:
            for direction in ["단방향", "양방향"]:
                mask = np.array([active[sample]
                                 and size_of.get(data.scenario_names[val_groups[sample]]) == size
                                 and direction_of.get(data.scenario_names[val_groups[sample]]) == direction
                                 for sample in range(len(val_groups))])
                if mask.sum():
                    cuts.append((f"{SIZE_LABELS[size]}·{direction}", mask, influence_mask))
        if cuts:
            print_rate_block("규모 x 방향 (활성 국면, 영향권 내)", cuts, val_truth, val_prediction,
                             val_baselines, rate_rows)

        # 시나리오별: 보고서 부록용
        scenario_rows = []
        for group in np.unique(val_groups):
            scenario_id = data.scenario_names[group]
            mask = (val_groups == group) & active
            if mask.sum() == 0:
                continue
            record = dict(scenario_id=scenario_id, corr_id=corridor_of.get(scenario_id, ""),
                          size_class=size_of.get(scenario_id), direction=direction_of.get(scenario_id),
                          n_window=int(mask.sum()))
            for index, name in enumerate(features):
                true_rate, _ = change_rate(val_truth, val_baselines, index, mask, influence_mask)
                predicted_rate, _ = change_rate(val_prediction, val_baselines, index, mask,
                                                influence_mask)
                record[f"{name}_실측%"] = None if true_rate is None else round(true_rate, 3)
                record[f"{name}_예측%"] = None if predicted_rate is None else round(predicted_rate, 3)
            scenario_rows.append(record)
        if scenario_rows:
            file_name = f"change_rate_by_scenario_{config.SPATIAL_LAYER}.csv"
            pd.DataFrame(scenario_rows).to_csv(config.output_path(file_name),
                                               index=False, encoding="utf-8-sig")
            print(f"\n시나리오별 변화율 저장: {file_name} ({len(scenario_rows)}개)")

    if rate_rows:
        file_name = f"change_rate_{config.SPATIAL_LAYER}.csv"
        pd.DataFrame(rate_rows).to_csv(config.output_path(file_name),
                                       index=False, encoding="utf-8-sig")
        print(f"변화율 요약 저장: {file_name}")


# ── 4. 추론 속도 ─────────────────────────────────────────────────
def benchmark(models, batch_size, data, repeat=config.SPEED_REPEAT):
    """배치 batch_size 로 repeat 회 추론해 샘플당 소요(ms)의 중위값, 5%, 95% 값을 돌려준다.

    앙상블은 모델 수만큼 차례로 추론하므로 그 비용까지 포함한다.
    GPU 는 비동기로 실행되므로 synchronize 로 실제 완료를 기다린다.
    """
    device = data.device
    n_samples = min(batch_size, data.val_inputs.shape[0])
    input_batch = data.val_inputs[:n_samples].to(device)
    slot_batch = data.val_slots[:n_samples].to(device)
    mask_batch = None
    if data.val_future_mask is not None:
        mask_batch = data.val_future_mask[:n_samples].to(device)
    for model in models:
        model.eval()

    def run_once():
        with torch.no_grad():
            for model in models:
                model(input_batch, data.edge_index, slot_batch, mask_batch)

    for _ in range(5):          # 워밍업. 첫 호출에는 커널 준비 비용이 들어간다
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    milliseconds = []
    for _ in range(repeat):
        start = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        milliseconds.append((time.perf_counter() - start) / n_samples * 1000.0)
    for model in models:
        model.train()
    return (float(np.median(milliseconds)), float(np.percentile(milliseconds, 5)),
            float(np.percentile(milliseconds, 95)))


def report_speed(data, models, n_parameters):
    """배치 크기별 추론 시간과 SALT 대비 가속비를 출력하고 speed_bench_*.csv 로 저장한다."""
    device = data.device
    print("\n" + "=" * 72)
    print("추론 속도 및 가속비")
    print("=" * 72)
    if device.type == "cuda":
        device_note = f" ({torch.cuda.get_device_name(0)})"
    else:
        device_note = f" ({platform.processor() or 'CPU'})"
    print(f"  장치 {device.type}" + device_note)
    print(f"  노드 {data.n_nodes:,}  엣지 {data.edge_index.shape[1]:,}  "
          f"앙상블 {len(models)}개  파라미터 {n_parameters:,}")
    print(f"  SALT 1런 기준 {config.SIM_MINUTES_PER_RUN}분, 런당 윈도우 {data.n_slots}개")
    print()

    windows_per_run = data.n_slots
    simulation_ms_per_window = config.SIM_MINUTES_PER_RUN * 60_000.0 / windows_per_run
    speed_rows = []
    print(f"{'배치':>4} {'앙상블':>7} {'샘플당(ms)':>12} {'5~95%':>16} "
          f"{'런당(ms)':>11} {'가속비':>12}")
    print("-" * 72)
    ensemble_tag = f"{len(models)}개"
    for batch_size in config.SPEED_BATCH_SIZES:
        if batch_size > data.val_inputs.shape[0]:
            continue
        for tag, model_list in [("단일", models[:1]), (ensemble_tag, models)]:
            if tag == ensemble_tag and len(models) == 1:
                continue
            median, low, high = benchmark(model_list, batch_size, data)
            per_run = median * windows_per_run
            speedup = simulation_ms_per_window / median
            print(f"{batch_size:>4} {tag:>7} {median:>12.3f} {f'{low:.2f}~{high:.2f}':>16} "
                  f"{per_run:>11.1f} {speedup:>11,.0f}배")
            speed_rows.append(dict(device=device.type, batch=batch_size, ensemble=len(model_list),
                                   ms_per_sample=round(median, 4),
                                   ms_p5=round(low, 4), ms_p95=round(high, 4),
                                   ms_per_run=round(per_run, 2),
                                   sim_min_per_run=config.SIM_MINUTES_PER_RUN,
                                   speedup=round(speedup, 1)))
    print("-" * 72)
    if not speed_rows:
        return
    best = max(speed_rows, key=lambda row: row["speedup"])
    print(f"\n요약 — 배치 {best['batch']}, 앙상블 {best['ensemble']}개 기준")
    print(f"  SALT 1런  {config.SIM_MINUTES_PER_RUN}분 = {config.SIM_MINUTES_PER_RUN*60:.0f}초")
    print(f"  대리모델  {best['ms_per_run']:.1f} ms  ({best['ms_per_run']/1000:.4f}초)")
    print(f"  가속비    약 {best['speedup']:,.0f}배")
    n_manifest = len(data.manifest_ids)
    full_seconds = best["ms_per_run"] * n_manifest / 1000
    print(f"\n  참고 — 전체 {n_manifest} 시나리오 예측 {full_seconds:.1f}초 "
          f"(SALT 재실행 시 {n_manifest*config.SIM_MINUTES_PER_RUN/60:.1f}시간)")
    file_name = f"speed_bench_{config.SPATIAL_LAYER}.csv"
    pd.DataFrame(speed_rows).to_csv(config.output_path(file_name), index=False, encoding="utf-8-sig")
    print(f"\n속도 측정 저장: {file_name}")
    print("\n  주의 — 대리모델 추론에는 입력 6칸(과거 60분)의 교통 상태가 필요하다.")
    print("  완전한 대체가 아니라 '관측된 상태로부터 통제 효과를 즉시 산출'하는 용도다.")


def report_all(data, models, n_parameters):
    """학습 후 보고 4종을 차례로 실행한다."""
    val_prediction = predict_ensemble(models, data.val_inputs, data.val_slots,
                                      data.val_future_mask, data)
    report_baselines(data, models, val_prediction)
    report_breakdown(data, models, val_prediction)
    report_change_rate(data, val_prediction)
    if config.SPEED_BENCH:
        report_speed(data, models, n_parameters)
