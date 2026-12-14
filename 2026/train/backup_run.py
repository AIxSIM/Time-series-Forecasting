"""
학습 산출물 백업과 복원.

train/train.py 는 실행할 때마다 config.OUTPUT_ROOT 의 아래 파일을 덮어쓴다.
부분집합 실험 등을 돌리면 검증이 끝난 최종 모델과 보고서 수치의 원본이 사라지므로,
실험 전에 이 스크립트로 보관해 둔다.

  stgcn_*.pt               시드별 체크포인트 (앙상블)
  norm_mean.npy / std.npy  정규화 통계. 학습 집합이 바뀌면 값이 달라진다
  metrics_*.csv            기준선 대비 성능과 국면·영향권 분해
  change_rate*.csv         변화율
  speed_bench_*.csv        추론 속도와 가속비
  training_log.csv         학습 곡선
  pred_out/                infer/predict_event.py 결과 폴더

동작
  --tag <이름>            : 위 파일을 OUTPUT_ROOT/runs_backup/<이름>/ 에 복사하고, 파일별 크기와
                           MD5 를 _manifest.json 에 적은 뒤 바로 대조해 무결성을 확인한다.
                           같은 이름이 있으면 <이름>_1, <이름>_2 … 로 저장한다.
  --tag <이름> --restore  : 보관본을 OUTPUT_ROOT 로 되돌리고 MD5 를 대조한다.
  --list                  : 보관된 백업의 시각, 파일 수, 메모를 보여 준다.
  --note                  : 백업에 남길 메모.

shutil.copytree 의 dirs_exist_ok 때문에 Python 3.8 이상이 필요하다.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import time

import config

FILE_PATTERNS = ["stgcn_*.pt", "norm_mean.npy", "norm_std.npy",
                 "metrics_*.csv", "change_rate*.csv", "speed_bench_*.csv",
                 "training_log.csv"]
FOLDERS = ["pred_out"]
BACKUP_ROOT = config.output_path("runs_backup")
MANIFEST_NAME = "_manifest.json"


def md5_of(path, chunk_size=1 << 20):
    """파일의 MD5 해시 문자열."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def collect_files():
    """OUTPUT_ROOT 에서 백업 대상 파일 경로를 모아 정렬해 돌려준다."""
    paths = []
    for pattern in FILE_PATTERNS:
        paths += [path for path in glob.glob(config.output_path(pattern)) if os.path.isfile(path)]
    return sorted(set(paths))


def integrity_text(mismatched):
    if not mismatched:
        return "전부 일치  ✔"
    return "불일치 " + str(mismatched) + "  ★"


def backup(tag, note):
    """산출물을 BACKUP_ROOT/tag 에 복사하고 _manifest.json 을 쓴 뒤 무결성을 확인한다."""
    destination = os.path.join(BACKUP_ROOT, tag)
    files = collect_files()
    if not files:
        raise SystemExit(f"[중단] 백업할 파일이 없습니다. {config.OUTPUT_ROOT} 에 학습 산출물이 있는지 확인하세요.")
    if os.path.exists(destination):
        suffix = 1
        while os.path.exists(f"{destination}_{suffix}"):
            suffix += 1
        print(f"  [주의] {destination} 가 이미 있어 {destination}_{suffix} 로 저장합니다.")
        destination = f"{destination}_{suffix}"
    os.makedirs(destination, exist_ok=True)

    record = {"tag": os.path.basename(destination), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "note": note, "files": {}}
    total_bytes = 0
    for path in files:
        shutil.copy2(path, os.path.join(destination, os.path.basename(path)))
        size = os.path.getsize(path)
        record["files"][os.path.basename(path)] = {"size": size, "md5": md5_of(path)}
        total_bytes += size
    for folder in FOLDERS:
        source_folder = config.output_path(folder)
        if os.path.isdir(source_folder):
            shutil.copytree(source_folder, os.path.join(destination, folder), dirs_exist_ok=True)
            n_files = sum(len(names) for _, _, names in os.walk(source_folder))
            record["files"][folder + "/"] = {"n_files": n_files}
            print(f"    {folder}/  {n_files}개 파일")
    with io.open(os.path.join(destination, MANIFEST_NAME), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, indent=2))

    print(f"\n[백업] {destination}   파일 {len(files)}개  {total_bytes/1e6:.1f} MB")
    for path in files:
        print(f"    {os.path.basename(path)}")
    mismatched = [path for path in files
                  if md5_of(path) != md5_of(os.path.join(destination, os.path.basename(path)))]
    print(f"\n  무결성 확인: {integrity_text(mismatched)}")
    return destination


def restore(tag):
    """BACKUP_ROOT/tag 의 파일을 OUTPUT_ROOT 로 되돌리고 기록된 MD5 와 대조한다."""
    source = os.path.join(BACKUP_ROOT, tag)
    if not os.path.isdir(source):
        raise SystemExit(f"[중단] {source} 가 없습니다.  --list 로 확인하세요.")
    manifest_path = os.path.join(source, MANIFEST_NAME)
    record = {}
    if os.path.exists(manifest_path):
        record = json.load(io.open(manifest_path, encoding="utf-8"))
    print(f"[복원] {source}  ({record.get('time', '?')})  {record.get('note', '')}")
    n_restored = 0
    for name in sorted(os.listdir(source)):
        path = os.path.join(source, name)
        if name == MANIFEST_NAME:
            continue
        if os.path.isdir(path):
            shutil.copytree(path, config.output_path(name), dirs_exist_ok=True)
            print(f"    {name}/")
            continue
        shutil.copy2(path, config.output_path(name))
        n_restored += 1
        print(f"    {name}")
    print(f"\n  {n_restored}개 파일 복원 완료")
    mismatched = [name for name, info in record.get("files", {}).items()
                  if "md5" in info and os.path.exists(config.output_path(name))
                  and md5_of(config.output_path(name)) != info["md5"]]
    print(f"  무결성 확인: {integrity_text(mismatched)}")


def list_backups():
    """보관된 백업의 태그, 시각, 파일 수, 메모를 출력한다."""
    if not os.path.isdir(BACKUP_ROOT):
        print("보관된 백업이 없습니다.")
        return
    print(f"{'태그':22s} {'시각':21s} {'파일':>5s}  비고")
    for tag in sorted(os.listdir(BACKUP_ROOT)):
        folder = os.path.join(BACKUP_ROOT, tag)
        if not os.path.isdir(folder):
            continue
        manifest_path = os.path.join(folder, MANIFEST_NAME)
        record = {}
        if os.path.exists(manifest_path):
            record = json.load(io.open(manifest_path, encoding="utf-8"))
        print(f"{tag:22s} {record.get('time', '?'):21s} "
              f"{len(record.get('files', {})):5d}  {record.get('note', '')}")


def main():
    parser = argparse.ArgumentParser(description="학습 산출물 백업·복원")
    parser.add_argument("--tag", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        list_backups()
        return
    if not args.tag:
        raise SystemExit("--tag 를 주세요.")
    os.makedirs(BACKUP_ROOT, exist_ok=True)
    if args.restore:
        restore(args.tag)
    else:
        backup(args.tag, args.note)


if __name__ == "__main__":
    main()
