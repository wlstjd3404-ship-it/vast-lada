import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import gdown
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DOWNLOAD_DIR = DATA_DIR / "download"
WORK_DIR = DATA_DIR / "work"
OUTPUT_DIR = DATA_DIR / "output"

LADA_DIR = Path("/workspace/lada")
MODEL_DIR = LADA_DIR / "model_weights"

DET_MODEL_NAME = "v4-accurate"
REST_MODEL_NAME = "basicvsrpp-v1.2"

DET_MODEL_FILE = "lada_mosaic_detection_model_v4_accurate.pt"
REST_MODEL_FILE = "lada_mosaic_restoration_model_generic_v1.2.pth"

def print_stage(number, title):
    print()
    print("=" * 60)
    print(f"{number}단계: {title}")
    print("=" * 60)

def run_checked(command, **kwargs):
    print("$", " ".join(str(x) for x in command))
    return subprocess.run(command, check=True, **kwargs)

def prepare_directories(clean=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if clean:
        shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)
        shutil.rmtree(WORK_DIR, ignore_errors=True)
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

def download_drive_folder(url, clean=False):
    print(f"공유 폴더: {url}")

    references = list(DOWNLOAD_DIR.rglob("References.txt"))
    if not clean and references and any(DOWNLOAD_DIR.glob("target_*.mp4")):
        print(f"✔ 기존 다운로드 폴더 재사용 (다운로드 건너뜀): {DOWNLOAD_DIR}")
        references_file = references[0]
        input_dir = references_file.parent
        print(f"입력 폴더: {input_dir}")
        print(f"References.txt: {references_file}")
        return input_dir, references_file

    # clean이거나 기존 파일이 없을 때 다운로드 실행
    shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    result = gdown.download_folder(
        url=url,
        output=str(DOWNLOAD_DIR),
        quiet=False,
        use_cookies=False,
        remaining_ok=True,
    )

    if not result:
        raise RuntimeError(
            "Google Drive 폴더 다운로드 실패. "
            "폴더 권한이 '링크가 있는 모든 사용자'인지 확인하세요."
        )

    references = list(DOWNLOAD_DIR.rglob("References.txt"))

    if not references:
        raise FileNotFoundError(
            f"다운로드 폴더에서 References.txt를 찾을 수 없습니다: {DOWNLOAD_DIR}"
        )

    if len(references) > 1:
        raise RuntimeError(
            "References.txt가 여러 개 발견되었습니다:\n"
            + "\n".join(str(x) for x in references)
        )

    references_file = references[0]
    input_dir = references_file.parent

    print(f"입력 폴더: {input_dir}")
    print(f"References.txt: {references_file}")

    return input_dir, references_file

def parse_references(references_file):
    meta = {}
    sections = []
    gap_files = []
    merge_order = []
    mode = None

    with references_file.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()

            if not line:
                continue

            if line in ("[META]", "[SECTIONS]", "[GAP_FILES]", "[MERGE_ORDER]"):
                mode = line
                continue

            if mode == "[META]":
                key, separator, value = line.partition("=")
                if separator:
                    meta[key.strip()] = value.strip()

            elif mode == "[SECTIONS]":
                parts = line.split("|")

                if len(parts) < 7:
                    raise ValueError(f"잘못된 SECTIONS 항목: {line}")

                sections.append(
                    {
                        "index": parts[0],
                        "start": parts[1],
                        "end": parts[2],
                        "file": parts[3],
                        "size": int(parts[4]),
                        "frames": int(parts[5]),
                        "status": parts[6],
                        "restored_frames": (
                            int(parts[7])
                            if len(parts) >= 8 and parts[7].isdigit()
                            else None
                        ),
                    }
                )

            elif mode == "[GAP_FILES]":
                gap_files.append(line)

            elif mode == "[MERGE_ORDER]":
                merge_order.append(line)

    if not sections:
        raise RuntimeError("References.txt에 [SECTIONS] 항목이 없습니다.")

    print(f"코덱: {meta.get('codec', 'unknown')}")
    print(f"FPS: {meta.get('fps', 'unknown')}")
    print(f"해상도: {meta.get('resolution', 'unknown')}")
    print(f"복원 구간: {len(sections)}개")

    return meta, sections, gap_files, merge_order

def get_video_info(path, fast=True):
    """영상 파일의 프레임 수 및 스트림 정보 반환 (fast=True 시 메타데이터 즉시 반환)"""
    if fast:
        command = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames,r_frame_rate,avg_frame_rate,duration",
            "-of", "json",
            str(path),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(result.stdout)
            streams = data.get("streams", [])
            if streams:
                stream = streams[0]
                frame_value = stream.get("nb_frames")
                if frame_value and frame_value != "N/A" and str(frame_value).isdigit() and int(frame_value) > 0:
                    return {"frames": int(frame_value), "stream": stream}

                fps_raw = (
                    stream.get("avg_frame_rate")
                    or stream.get("r_frame_rate")
                    or "30/1"
                )
                if "/" in fps_raw:
                    num, den = fps_raw.split("/")
                    fps = float(num) / max(float(den), 1.0)
                else:
                    fps = float(fps_raw)
                duration = float(stream.get("duration") or 0)
                if duration > 0:
                    return {"frames": int(round(fps * duration)), "stream": stream}
        except Exception:
            pass

    # fallback (필요 시 전수 카운팅)
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,nb_frames,r_frame_rate,avg_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    if not streams:
        raise RuntimeError(f"영상 스트림을 찾을 수 없습니다: {path}")

    stream = streams[0]

    frame_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frame_value and frame_value != "N/A":
        frame_count = int(frame_value)
    else:
        fps_raw = (
            stream.get("avg_frame_rate")
            or stream.get("r_frame_rate")
            or "30/1"
        )
        numerator, denominator = fps_raw.split("/")
        fps = float(numerator) / max(float(denominator), 1.0)
        duration = float(stream.get("duration") or 0)
        frame_count = int(round(fps * duration))

    return {
        "frames": frame_count,
        "stream": stream,
    }

def verify_input_files(input_dir, sections):
    failures = []

    for section in sections:
        target = input_dir / section["file"]

        if not target.is_file():
            failures.append(f"{section['file']}: 파일 없음")
            print(f"✘ {section['file']}: 파일 없음")
            continue

        expected_size = section["size"]
        expected_frames = section["frames"]

        actual_size = target.stat().st_size
        actual_frames = get_video_info(target, fast=True)["frames"]

        size_ok = actual_size == expected_size
        frames_ok = actual_frames == expected_frames

        print(f"{'✔' if size_ok and frames_ok else '✘'} {section['file']}")
        print(
            f"  크기: 예상 {expected_size} / 실제 {actual_size} / "
            f"{'OK' if size_ok else 'FAIL'}"
        )
        print(
            f"  프레임: 예상 {expected_frames} / 실제 {actual_frames} / "
            f"{'OK' if frames_ok else 'FAIL'}"
        )

        if not size_ok or not frames_ok:
            failures.append(
                f"{section['file']}: "
                f"크기 {expected_size}->{actual_size}, "
                f"프레임 {expected_frames}->{actual_frames}"
            )

    if failures:
        raise RuntimeError(
            "입력 파일 검증 실패:\n- " + "\n- ".join(failures)
        )

def download_models():
    files = [
        DET_MODEL_FILE,
        REST_MODEL_FILE,
    ]

    for filename in files:
        destination = MODEL_DIR / filename

        if destination.is_file() and destination.stat().st_size > 0:
            print(f"이미 존재: {destination}")
            continue

        print(f"모델 다운로드: {filename}")

        cached_file = hf_hub_download(
            repo_id="ladaapp/lada",
            filename=filename,
        )

        shutil.copy2(cached_file, destination)
        print(f"저장 완료: {destination}")

def detect_encoder(meta):
    original_codec = meta.get("codec", "h264").lower()
    original_bitrate = meta.get("bitrate", "").strip()

    if original_codec in ("hevc", "h265"):
        gpu_encoder = "hevc_nvenc"
        cpu_encoder = "libx265"
    else:
        gpu_encoder = "h264_nvenc"
        cpu_encoder = "libx264"

    test = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=256x256:d=0.2",
            "-c:v",
            gpu_encoder,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    )

    if test.returncode == 0:
        encoder = gpu_encoder
        options = [
            "-preset", "p7",
            "-tune", "hq",
            "-rc", "vbr",
        ]

        if original_bitrate.isdigit():
            bitrate = int(original_bitrate)
            options += [
                "-b:v", str(bitrate),
                "-maxrate", str(int(bitrate * 1.5)),
                "-bufsize", str(bitrate * 2),
            ]
        else:
            options += [
                "-cq", "18",
                "-b:v", "0",
            ]
    else:
        encoder = cpu_encoder
        options = [
            "-preset", "veryslow",
            "-crf", "18",
        ]

    color_options = [
        ("color_space", "-colorspace"),
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
    ]

    for metadata_key, ffmpeg_option in color_options:
        value = meta.get(metadata_key, "").strip()

        if value and value.lower() != "unknown":
            options += [ffmpeg_option, value]

    option_string = " ".join(options)

    print(f"인코더: {encoder}")
    print(f"인코더 옵션: {option_string}")

    return encoder, option_string

def run_lada_with_progress(command, total_frames):
    environment = os.environ.copy()
    environment["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"
    environment["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        command,
        cwd=str(LADA_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=environment,
        bufsize=1,
    )

    frame_pattern = re.compile(r"\((\d+)f\)")
    speed_pattern = re.compile(r"Speed:\s*([\d.]+)fps", re.IGNORECASE)

    recent_lines = []
    last_percent = -1

    def read_stderr():
        nonlocal last_percent

        for raw_line in process.stderr:
            line = raw_line.strip()

            if not line:
                continue

            recent_lines.append(line)
            if len(recent_lines) > 50:
                recent_lines.pop(0)

            frame_match = frame_pattern.search(line)
            speed_match = speed_pattern.search(line)

            if frame_match:
                completed = int(frame_match.group(1))
                percent = (
                    min(int(completed / total_frames * 100), 100)
                    if total_frames > 0
                    else 0
                )

                if percent != last_percent:
                    speed_text = ""
                    remaining_text = ""

                    if speed_match:
                        speed = float(speed_match.group(1))
                        speed_text = f" | {speed:.2f}fps"

                        if speed > 0 and total_frames > completed:
                            remaining_seconds = int(
                                (total_frames - completed) / speed
                            )
                            remaining_text = (
                                f" | 잔여 "
                                f"{remaining_seconds // 60}분 "
                                f"{remaining_seconds % 60}초"
                            )

                    blocks = percent // 5
                    bar = "█" * blocks + "░" * (20 - blocks)

                    print(
                        f"\r[{bar}] {percent}% "
                        f"({completed}/{total_frames}f)"
                        f"{speed_text}{remaining_text}    ",
                        end="",
                        flush=True,
                    )

                    last_percent = percent

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()

    return_code = process.wait()
    reader.join()
    print()

    if return_code != 0:
        print("\nLADA 마지막 로그:")
        for line in recent_lines:
            print(line)

    return return_code

def update_reference_status(
    references_file,
    section_index,
    status,
    restored_frames=None,
):
    lines = references_file.read_text(encoding="utf-8-sig").splitlines()
    updated = []

    for line in lines:
        stripped = line.strip()
        parts = stripped.split("|")

        if len(parts) >= 7 and parts[0] == str(section_index):
            parts[6] = status

            if restored_frames is not None:
                if len(parts) == 7:
                    parts.append(str(restored_frames))
                else:
                    parts[7] = str(restored_frames)

            updated.append("|".join(parts))
        else:
            updated.append(line)

    references_file.write_text(
        "\n".join(updated) + "\n",
        encoding="utf-8",
    )

def restore_sections(
    input_dir,
    references_file,
    sections,
    encoder,
    encoder_options,
):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"

    for section in sections:
        index = int(section["index"])
        source_name = section["file"]

        source_file = input_dir / source_name
        local_source = WORK_DIR / f"target_{index}.mp4"
        lada_result = WORK_DIR / f"restored_{index}_video.mp4"
        merged_result = WORK_DIR / f"restored_{index}.mp4"
        final_result = OUTPUT_DIR / f"restored_{index}.mp4"

        print()
        print(
            f"구간 {index}: "
            f"{section['start']} ~ {section['end']} / {source_name}"
        )

        if final_result.is_file() and final_result.stat().st_size > 0:
            final_frames = get_video_info(final_result, fast=True)["frames"]

            if final_frames == section["frames"]:
                print(f"이미 완료됨: {final_result.name}")
                update_reference_status(
                    references_file,
                    index,
                    "done",
                    final_frames,
                )
                continue

            print("기존 결과 프레임 불일치 → 다시 처리")
            final_result.unlink()

        for temporary_file in (local_source, lada_result, merged_result):
            temporary_file.unlink(missing_ok=True)

        print("입력 파일 작업 디스크로 복사")
        shutil.copy2(source_file, local_source)

        total_frames = get_video_info(local_source, fast=True)["frames"]
        print(f"총 프레임: {total_frames}")

        command = [
            "lada-cli",
            "--input", str(local_source),
            "--output", str(lada_result),
            "--device", "cuda",
            "--mosaic-detection-model", DET_MODEL_NAME,
            "--mosaic-restoration-model", REST_MODEL_NAME,
            "--no-detect-face-mosaics",
            "--max-clip-length", "5000",
            "--encoder", encoder,
            "--encoder-options", encoder_options,
        ]

        return_code = run_lada_with_progress(command, total_frames)

        if (
            return_code != 0
            or not lada_result.is_file()
            or lada_result.stat().st_size == 0
        ):
            raise RuntimeError(f"구간 {index} LADA 복원 실패")

        print("원본 오디오 병합")

        run_checked(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(lada_result),
                "-i",
                str(local_source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c",
                "copy",
                "-muxdelay",
                "0",
                str(merged_result),
            ]
        )

        restored_frames = get_video_info(merged_result, fast=True)["frames"]

        if restored_frames != total_frames:
            raise RuntimeError(
                f"구간 {index} 결과 프레임 불일치: "
                f"원본 {total_frames}, 결과 {restored_frames}"
            )

        shutil.move(str(merged_result), str(final_result))

        update_reference_status(
            references_file,
            index,
            "done",
            restored_frames,
        )

        shutil.copy2(
            references_file,
            OUTPUT_DIR / "References.txt",
        )

        local_source.unlink(missing_ok=True)
        lada_result.unlink(missing_ok=True)

        print(f"완료: {final_result}")

def create_result_zip(references_file):
    shutil.copy2(references_file, OUTPUT_DIR / "References.txt")

    zip_path = DATA_DIR / "restored_results.zip"
    temporary_zip = DATA_DIR / "restored_results.tmp.zip"

    temporary_zip.unlink(missing_ok=True)

    with zipfile.ZipFile(
        temporary_zip,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as archive:
        for file in sorted(OUTPUT_DIR.iterdir()):
            if file.is_file():
                archive.write(file, arcname=file.name)
                print(f"ZIP 추가: {file.name}")

    temporary_zip.replace(zip_path)

    print(f"ZIP 생성 완료: {zip_path}")
    return zip_path

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--drive-url",
        required=True,
        help="공개 Google Drive 폴더 공유 링크",
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="기존 다운로드·작업·결과 파일을 전부 삭제하고 시작",
    )

    return parser.parse_args()

def main():
    args = parse_arguments()

    if not LADA_DIR.is_dir():
        raise RuntimeError(
            f"LADA가 설치되지 않았습니다: {LADA_DIR}\n"
            "run.sh로 실행하세요."
        )

    print_stage(1, "디렉터리 준비")
    prepare_directories(clean=args.clean)

    print_stage(2, "Google Drive 공개 폴더 다운로드")
    input_dir, references_file = download_drive_folder(args.drive_url, clean=args.clean)

    print_stage(3, "References.txt 분석")
    meta, sections, _, _ = parse_references(references_file)

    print_stage(4, "입력 파일 검증")
    verify_input_files(input_dir, sections)

    print_stage(5, "LADA 모델 준비")
    download_models()

    print_stage(6, "인코더 선택")
    encoder, encoder_options = detect_encoder(meta)

    print_stage(7, "모자이크 복원")
    restore_sections(
        input_dir=input_dir,
        references_file=references_file,
        sections=sections,
        encoder=encoder,
        encoder_options=encoder_options,
    )

    print_stage(8, "다운로드용 ZIP 생성")
    zip_path = create_result_zip(references_file)

    print()
    print("=" * 60)
    print("모든 작업 완료")
    print(f"개별 결과: {OUTPUT_DIR}")
    print(f"다운로드 ZIP: {zip_path}")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n사용자가 작업을 중단했습니다.")
        sys.exit(130)
    except Exception as error:
        print()
        print("=" * 60)
        print("작업 실패")
        print(str(error))
        print("=" * 60)
        raise