import gc
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
from pathlib import Path

import gdown
import gradio as gr
import torch


# =============================================================================
# 기본 설정
# =============================================================================

DEFAULT_DRIVE_URL = (
    "https://drive.google.com/drive/folders/"
    "1QgXEonnGwE1Z-SmxzNuvvdJg8YoqR5TV?usp=drive_link"
)

WORKSPACE = Path("/workspace")
JOBS_DIR = WORKSPACE / "jobs"
LADA_DIR = Path(os.environ.get("LADA_DIR", "/workspace/lada"))

JOBS_DIR.mkdir(parents=True, exist_ok=True)

PROCESS_LOCK = threading.Lock()

DETECTION_MODELS = [
    "v4-accurate",
    "v3.1-fast",
    "v2",
]

RESTORATION_MODELS = [
    "basicvsrpp-v1.2",
    "deepmosaics",
]


# =============================================================================
# 공통 유틸리티
# =============================================================================

def add_log(logs: list[str], message: str) -> str:
    print(message, flush=True)
    logs.append(message)
    return "\n".join(logs)


def clear_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_video_info(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-select_streams", "v:0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    try:
        return json.loads(result.stdout)["streams"][0]
    except (json.JSONDecodeError, KeyError, IndexError):
        raise RuntimeError(
            f"ffprobe로 영상 정보를 읽지 못했습니다: {path.name}"
        )


def get_frame_count(path: Path) -> int:
    info = get_video_info(path)

    fps_raw = info.get("r_frame_rate", "30/1")

    try:
        numerator, denominator = map(int, fps_raw.split("/"))
        fps = numerator / denominator if denominator else 30.0
    except (ValueError, ZeroDivisionError):
        fps = 30.0

    duration = float(info.get("duration", 0) or 0)
    nb_frames = info.get("nb_frames")

    if nb_frames:
        return int(nb_frames)

    return int(round(fps * duration))


# =============================================================================
# Google Drive 다운로드
# =============================================================================

def download_drive_folder(
    drive_url: str,
    download_dir: Path,
) -> list[str]:
    download_dir.mkdir(parents=True, exist_ok=True)

    download_options = {
        "url": drive_url,
        "output": str(download_dir),
        "quiet": False,
        "use_cookies": False,
    }

    try:
        supported_parameters = inspect.signature(
            gdown.download_folder
        ).parameters

        if "remaining_ok" in supported_parameters:
            download_options["remaining_ok"] = True
    except (TypeError, ValueError):
        pass

    result = gdown.download_folder(**download_options)

    if not result:
        raise RuntimeError(
            "Google Drive 폴더를 다운로드하지 못했습니다. "
            "폴더 공유 권한을 '링크가 있는 모든 사용자'로 설정하세요."
        )

    return result


def find_reference_file(download_dir: Path) -> Path:
    matches = [
        path
        for path in download_dir.rglob("*")
        if path.is_file() and path.name.lower() == "references.txt"
    ]

    if not matches:
        raise FileNotFoundError(
            "Google Drive 폴더에서 References.txt를 찾지 못했습니다."
        )

    return sorted(matches)[0]


def find_video_file(base_dir: Path, filename: str) -> Path:
    normalized_name = filename.replace("\\", "/").strip()
    direct_path = base_dir / normalized_name

    if direct_path.is_file():
        return direct_path

    target_name = Path(normalized_name).name.lower()

    matches = [
        path
        for path in base_dir.rglob("*")
        if path.is_file() and path.name.lower() == target_name
    ]

    if matches:
        return sorted(matches)[0]

    return direct_path


# =============================================================================
# References.txt 파싱 및 갱신
# =============================================================================

SECTION_HEADERS = (
    "[META]",
    "[SECTIONS]",
    "[GAP_FILES]",
    "[MERGE_ORDER]",
)


def parse_references(reference_file: Path) -> tuple[dict, list[dict]]:
    meta: dict[str, str] = {}
    sections: list[dict] = []
    mode = None

    with reference_file.open("r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line in SECTION_HEADERS:
                mode = line
                continue

            if mode == "[META]":
                key, _, value = line.partition("=")
                meta[key.strip()] = value.strip()

            elif mode == "[SECTIONS]":
                parts = line.split("|")

                if len(parts) < 7:
                    continue

                sections.append(
                    {
                        "index": parts[0].strip(),
                        "start": parts[1].strip(),
                        "end": parts[2].strip(),
                        "file": parts[3].strip(),
                        "size": int(parts[4]),
                        "frames": int(parts[5]),
                        "status": parts[6].strip(),
                    }
                )

    if not sections:
        raise ValueError(
            "References.txt의 [SECTIONS]에서 복원 구간을 찾지 못했습니다."
        )

    return meta, sections


def update_references(
    reference_file: Path,
    index: int,
    status: str,
    restored_frames: int | None = None,
):
    with reference_file.open("r", encoding="utf-8-sig") as file:
        lines = file.readlines()

    with reference_file.open("w", encoding="utf-8", newline="\n") as file:
        for line in lines:
            stripped = line.strip()
            parts = stripped.split("|")

            if len(parts) >= 7 and parts[0].strip() == str(index):
                parts[6] = status

                if restored_frames is not None:
                    if len(parts) == 7:
                        parts.append(str(restored_frames))
                    else:
                        parts[7] = str(restored_frames)

                file.write("|".join(parts) + "\n")
            else:
                file.write(line)


# =============================================================================
# 인코더 설정
# =============================================================================

def has_nvenc() -> bool:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-f", "lavfi",
            "-i", "nullsrc=s=256x256:d=1",
            "-c:v", "hevc_nvenc",
            "-f", "null", "-",
        ],
        capture_output=True,
    )

    return result.returncode == 0


def build_encoder_options(
    meta: dict,
    quality_mode: str,
    crf_value: int,
) -> tuple[str, str]:
    original_codec = (meta.get("codec") or "h264").lower()
    original_bitrate = (meta.get("bitrate") or "").strip()

    if has_nvenc():
        encoder = (
            "hevc_nvenc"
            if original_codec == "hevc"
            else "h264_nvenc"
        )

        options = ["-preset", "p7", "-tune", "hq", "-rc", "vbr"]
    else:
        encoder = (
            "libx265"
            if original_codec == "hevc"
            else "libx264"
        )

        options = ["-preset", "veryslow"]

    use_bitrate = (
        quality_mode == "원본 비트레이트 유지"
        and original_bitrate.isdigit()
    )

    if use_bitrate:
        bitrate = int(original_bitrate)

        options += [
            "-b:v", str(bitrate),
            "-maxrate", str(int(bitrate * 1.5)),
            "-bufsize", str(bitrate * 2),
        ]
    else:
        options += ["-crf", str(int(crf_value))]

    for key, flag in (
        ("color_space", "-colorspace"),
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
    ):
        value = (meta.get(key) or "").strip()

        if value and value != "unknown":
            options += [flag, value]

    return encoder, " ".join(options)


# =============================================================================
# LADA 실행 및 진행률 파싱
# =============================================================================

FRAME_PATTERN = re.compile(r"\((\d+)f\)")
SPEED_PATTERN = re.compile(r"Speed:\s*([\d.]+)fps")


def run_lada(
    command: list[str],
    env: dict,
    total_frames: int,
    on_progress,
) -> int:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        bufsize=1,
    )

    error_lines: list[str] = []

    def read_stderr():
        last_percent = -1

        for line in process.stderr:
            line = line.strip()

            if not line:
                continue

            lowered = line.lower()

            if any(
                keyword in lowered
                for keyword in (
                    "error",
                    "traceback",
                    "exception",
                    "failed",
                )
            ):
                error_lines.append(line)
                print(f"  ⚠️  {line}", flush=True)

            frame_match = FRAME_PATTERN.search(line)
            speed_match = SPEED_PATTERN.search(line)

            if not frame_match:
                continue

            done = int(frame_match.group(1))

            percent = (
                min(int(done / total_frames * 100), 100)
                if total_frames > 0
                else 0
            )

            if percent == last_percent:
                continue

            last_percent = percent

            speed = (
                float(speed_match.group(1))
                if speed_match
                else None
            )

            on_progress(done, percent, speed)

    thread = threading.Thread(target=read_stderr, daemon=True)
    thread.start()

    for _ in process.stdout:
        pass

    thread.join()
    process.wait()

    if process.returncode != 0 and error_lines:
        print("\n".join(error_lines[-10:]), flush=True)

    return process.returncode


# =============================================================================
# 모자이크 복원
# =============================================================================

def remove_mosaic(
    drive_url: str,
    detection_model: str,
    restoration_model: str,
    detect_face_mosaics: bool,
    max_clip_length: int,
    quality_mode: str,
    crf_value: int,
    verify_uploads: bool,
    progress=gr.Progress(track_tqdm=False),
):
    logs: list[str] = []

    if not drive_url or not drive_url.strip():
        return None, None, "Google Drive 폴더 URL을 입력하세요."

    if not PROCESS_LOCK.acquire(blocking=False):
        return (
            None,
            None,
            "현재 다른 복원 작업이 실행 중입니다. "
            "기존 작업이 끝난 후 다시 실행하세요.",
        )

    job_id = uuid.uuid4().hex

    job_dir = JOBS_DIR / job_id
    download_dir = job_dir / "drive"
    work_dir = job_dir / "work"
    restored_dir = job_dir / "restored"

    try:
        for directory in (job_dir, work_dir, restored_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # ---------------------------------------------------------------------
        # 1. Google Drive 폴더 다운로드
        # ---------------------------------------------------------------------

        progress(0.01, desc="Google Drive 폴더 다운로드 중")

        add_log(logs, "=" * 60)
        add_log(logs, "▶ 1단계: Google Drive 폴더 다운로드")
        add_log(logs, "=" * 60)
        add_log(logs, f"URL: {drive_url.strip()}")

        download_drive_folder(
            drive_url=drive_url.strip(),
            download_dir=download_dir,
        )

        add_log(logs, "✅ 다운로드 완료")

        # ---------------------------------------------------------------------
        # 2. References.txt 파싱
        # ---------------------------------------------------------------------

        progress(0.04, desc="References.txt 파싱 중")

        add_log(logs, "")
        add_log(logs, "=" * 60)
        add_log(logs, "▶ 2단계: References.txt 파싱")
        add_log(logs, "=" * 60)

        reference_file = find_reference_file(download_dir)
        meta, sections = parse_references(reference_file)

        add_log(logs, f"✅ References.txt: {reference_file.name}")
        add_log(
            logs,
            "✔ 메타데이터: "
            f"{meta.get('codec', '?')} / "
            f"{meta.get('fps', '?')}fps / "
            f"{meta.get('resolution', '?')}",
        )
        add_log(logs, f"✔ 복원 구간: {len(sections)}개")

        # ---------------------------------------------------------------------
        # 3. 업로드 파일 검증
        # ---------------------------------------------------------------------

        progress(0.07, desc="업로드 파일 검증 중")

        add_log(logs, "")
        add_log(logs, "=" * 60)
        add_log(logs, "▶ 3단계: 업로드 파일 검증")
        add_log(logs, "=" * 60)

        base_dir = reference_file.parent
        damaged: list[str] = []

        for section in sections:
            target_path = find_video_file(base_dir, section["file"])
            section["path"] = target_path

            if not target_path.is_file():
                add_log(logs, f"  ✘ {section['file']} → 파일 없음")
                damaged.append(f"{section['file']} (파일 없음)")
                continue

            if not verify_uploads:
                add_log(logs, f"  · {section['file']} (검증 생략)")
                continue

            actual_size = target_path.stat().st_size
            actual_frames = get_frame_count(target_path)

            size_ok = actual_size == section["size"]
            frames_ok = actual_frames == section["frames"]

            status = "✔" if (size_ok and frames_ok) else "✘"

            add_log(logs, f"  {status} {section['file']}")
            add_log(
                logs,
                f"      크기   - 예상 {section['size']} / "
                f"실제 {actual_size} / "
                f"{'OK' if size_ok else 'FAIL'}",
            )
            add_log(
                logs,
                f"      프레임 - 예상 {section['frames']} / "
                f"실제 {actual_frames} / "
                f"{'OK' if frames_ok else 'FAIL'}",
            )

            if not size_ok or not frames_ok:
                damaged.append(
                    f"{section['file']} "
                    f"(크기 {section['size']}→{actual_size}, "
                    f"프레임 {section['frames']}→{actual_frames})"
                )

        if damaged:
            add_log(logs, "")
            add_log(logs, "❌ 손상된 파일 감지! 재업로드가 필요합니다.")

            for item in damaged:
                add_log(logs, f"  - {item}")

            add_log(
                logs,
                "손상된 파일을 다시 업로드한 뒤 실행하세요. "
                "검증을 건너뛰려면 '업로드 파일 검증' 체크를 해제하세요.",
            )

            return None, None, "\n".join(logs)

        add_log(logs, "")
        add_log(logs, "✔ 모든 파일 검증 통과 → 복원 작업 시작")

        # ---------------------------------------------------------------------
        # 4. 인코더 설정
        # ---------------------------------------------------------------------

        progress(0.09, desc="인코더 설정 중")

        add_log(logs, "")
        add_log(logs, "=" * 60)
        add_log(logs, "▶ 4단계: 인코더 설정")
        add_log(logs, "=" * 60)

        encoder, encoder_options = build_encoder_options(
            meta=meta,
            quality_mode=quality_mode,
            crf_value=crf_value,
        )

        add_log(logs, f"✔ 인코더: {encoder}")
        add_log(logs, f"✔ 파라미터: {encoder_options}")
        add_log(logs, f"✔ 감지 모델: {detection_model}")
        add_log(logs, f"✔ 복원 모델: {restoration_model}")

        # ---------------------------------------------------------------------
        # 5. 구간별 복원
        # ---------------------------------------------------------------------

        add_log(logs, "")
        add_log(logs, "=" * 60)
        add_log(logs, "▶ 5단계: 구간 복원")
        add_log(logs, "=" * 60)

        total_sections = len(sections)
        completed_files: list[str] = []

        lada_env = os.environ.copy()
        lada_env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"

        for order, section in enumerate(sections, start=1):
            index = int(section["index"])

            local_target = section["path"]
            local_restored = work_dir / f"restored_{index}_video.mp4"
            final_output = restored_dir / f"restored_{index}.mp4"

            section_base = 0.10 + (order - 1) / total_sections * 0.88

            add_log(logs, "")
            add_log(
                logs,
                f"🚀 [구간 {index}] "
                f"{section['start']} ~ {section['end']} "
                f"({order}/{total_sections})",
            )

            if final_output.is_file() and final_output.stat().st_size > 0:
                add_log(logs, "⏭️  이미 완료 → 스킵")
                completed_files.append(str(final_output))
                continue

            total_frames = get_frame_count(local_target)
            add_log(logs, f"  총 {total_frames}프레임")

            command = [
                str(LADA_DIR / ".venv" / "bin" / "lada-cli"),
                "--input", str(local_target),
                "--output", str(local_restored),
                "--device", "cuda",
                "--mosaic-detection-model", detection_model,
                "--mosaic-restoration-model", restoration_model,
                "--max-clip-length", str(int(max_clip_length)),
                "--encoder", encoder,
                "--encoder-options", encoder_options,
            ]

            if not detect_face_mosaics:
                command.append("--no-detect-face-mosaics")

            if not Path(command[0]).is_file():
                command[0] = "lada-cli"

            progress(section_base, desc=f"구간 {index} 복원 중")

            def on_progress(done, percent, speed, index=index, base=section_base):
                fraction = (done / total_frames) if total_frames else 0

                remaining = ""

                if speed and total_frames > 0:
                    remaining_seconds = (total_frames - done) / speed
                    remaining = (
                        f" | 잔여 "
                        f"{int(remaining_seconds // 60)}분 "
                        f"{int(remaining_seconds % 60)}초"
                    )

                speed_text = f" | {speed}fps" if speed else ""

                progress(
                    min(base + fraction * (0.88 / total_sections), 0.98),
                    desc=(
                        f"구간 {index} 복원 {percent}% "
                        f"({done}/{total_frames}f{speed_text}{remaining})"
                    ),
                )

            return_code = run_lada(
                command=command,
                env=lada_env,
                total_frames=total_frames,
                on_progress=on_progress,
            )

            restore_failed = (
                return_code != 0
                or not local_restored.is_file()
                or local_restored.stat().st_size == 0
            )

            if restore_failed:
                add_log(logs, f"❌ 구간 {index} 복원 실패 (코드 {return_code})")

                update_references(reference_file, index, "failed")

                return (
                    None,
                    str(reference_file),
                    "\n".join(logs),
                )

            add_log(logs, "  🔊 오디오 병합 중")

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(local_restored),
                    "-i", str(local_target),
                    "-map", "0:v:0",
                    "-map", "1:a:0?",
                    "-c", "copy",
                    "-muxdelay", "0",
                    str(final_output),
                ],
                check=True,
            )

            restored_frames = get_frame_count(final_output)

            add_log(logs, f"  복원 프레임수: {restored_frames}")

            update_references(
                reference_file,
                index,
                "done",
                restored_frames,
            )

            local_restored.unlink(missing_ok=True)

            completed_files.append(str(final_output))

            add_log(
                logs,
                f"✅ [구간 {index}] 완료 → {final_output.name}",
            )

            clear_memory()

        progress(1.0, desc="모든 구간 복원 완료")

        add_log(logs, "")
        add_log(logs, "=" * 60)
        add_log(logs, "✅ 모든 구간 복원 완료!")
        add_log(logs, f"📁 복원 파일: {len(completed_files)}개")
        add_log(logs, "=" * 60)
        add_log(
            logs,
            "아래에서 restored_*.mp4 와 갱신된 References.txt 를 "
            "다운로드하세요.",
        )
        add_log(
            logs,
            "다운로드한 References.txt 로 드라이브의 파일을 "
            "덮어쓰면 status 가 반영됩니다.",
        )

        return (
            completed_files,
            str(reference_file),
            "\n".join(logs),
        )

    except Exception as error:
        print(traceback.format_exc(), flush=True)

        add_log(logs, "")
        add_log(logs, "❌ 작업 중 오류가 발생했습니다.")
        add_log(logs, str(error))

        return None, None, "\n".join(logs)

    finally:
        clear_memory()
        PROCESS_LOCK.release()


# =============================================================================
# 웹 UI
# =============================================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
}

#main-title {
    text-align: center;
    margin-bottom: 10px;
}

#description {
    text-align: center;
    color: #666;
    margin-bottom: 24px;
}

#run-button {
    min-height: 52px;
    font-size: 18px;
    font-weight: bold;
}

#log-box textarea {
    font-family: monospace !important;
    font-size: 13px !important;
}
"""


with gr.Blocks(
    title="LADA 모자이크 제거",
    css=CUSTOM_CSS,
    delete_cache=(86400, 86400),
) as demo:
    gr.Markdown(
        """
# LADA 모자이크 제거
        """,
        elem_id="main-title",
    )

    gr.Markdown(
        """
Google Drive 공개 폴더의 구간 영상을 다운로드하여  
Vast.ai GPU로 모자이크를 복원하고 restored_*.mp4 를 만듭니다.
        """,
        elem_id="description",
    )

    with gr.Accordion(
        "Google Drive 폴더 구성 방법",
        open=False,
    ):
        gr.Markdown(
            """
Google Drive 폴더의 공유 권한을  
**링크가 있는 모든 사용자 → 뷰어**로 설정하세요.

폴더 예시:

```text
References.txt
target_1.mp4
target_2.mp4
```

`References.txt` 예시:

```text
[META]
codec=hevc
fps=29.97
resolution=1920x1080
bitrate=8000000
color_space=bt709
color_primaries=bt709
color_transfer=bt709

[SECTIONS]
1|00:01:23|00:05:47|target_1.mp4|123456789|7942|pending
2|00:12:10|00:18:30|target_2.mp4|234567890|11360|pending
```

각 구간 줄의 형식은  
`index|start|end|file|size|frames|status` 입니다.

**주의:** gdown은 폴더 1개당 최대 50개 파일만 다운로드할 수 있습니다.  
대용량 영상은 다운로드에 시간이 오래 걸립니다.
            """
        )

    drive_url = gr.Textbox(
        label="Google Drive 공개 폴더 URL",
        value=DEFAULT_DRIVE_URL,
        lines=2,
        placeholder="Google Drive 폴더 주소를 입력하세요.",
    )

    with gr.Row():
        detection_model = gr.Dropdown(
            label="모자이크 감지 모델",
            choices=DETECTION_MODELS,
            value="v4-accurate",
        )

        restoration_model = gr.Dropdown(
            label="모자이크 복원 모델",
            choices=RESTORATION_MODELS,
            value="basicvsrpp-v1.2",
        )

    with gr.Row():
        max_clip_length = gr.Slider(
            label="최대 클립 길이 (VR은 1000 권장)",
            minimum=100,
            maximum=10000,
            value=5000,
            step=100,
        )

        crf_value = gr.Slider(
            label="CRF (낮을수록 고화질)",
            minimum=12,
            maximum=28,
            value=18,
            step=1,
        )

    with gr.Row():
        quality_mode = gr.Radio(
            label="화질 기준",
            choices=[
                "원본 비트레이트 유지",
                "CRF 사용",
            ],
            value="원본 비트레이트 유지",
        )

    with gr.Row():
        detect_face_mosaics = gr.Checkbox(
            label="얼굴 모자이크도 감지",
            value=False,
        )

        verify_uploads = gr.Checkbox(
            label="업로드 파일 검증 (크기/프레임)",
            value=True,
        )

    run_button = gr.Button(
        "모자이크 제거 시작",
        variant="primary",
        elem_id="run-button",
    )

    gr.Markdown(
        """
복원 중에는 페이지를 닫지 마세요.  
첫 실행에서는 LADA 모델을 다운로드하므로 시간이 더 걸릴 수 있습니다.
        """
    )

    output_videos = gr.File(
        label="복원된 영상 다운로드 (restored_*.mp4)",
        file_count="multiple",
        interactive=False,
    )

    output_reference = gr.File(
        label="갱신된 References.txt 다운로드",
        interactive=False,
    )

    output_log = gr.Textbox(
        label="실행 결과",
        lines=24,
        max_lines=44,
        interactive=False,
        elem_id="log-box",
    )

    run_button.click(
        fn=remove_mosaic,
        inputs=[
            drive_url,
            detection_model,
            restoration_model,
            detect_face_mosaics,
            max_clip_length,
            quality_mode,
            crf_value,
            verify_uploads,
        ],
        outputs=[
            output_videos,
            output_reference,
            output_log,
        ],
        concurrency_limit=1,
    )


# =============================================================================
# 웹서버 실행
# =============================================================================

if __name__ == "__main__":
    print("", flush=True)
    print("=" * 70, flush=True)
    print(" LADA 모자이크 제거 웹서버를 시작합니다.", flush=True)
    print("=" * 70, flush=True)

    print(f"Python: {sys.version}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"CUDA 사용 가능: {torch.cuda.is_available()}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU를 사용할 수 없습니다. "
            "Vast.ai GPU와 PyTorch 환경을 확인하세요."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"PyTorch CUDA: {torch.version.cuda}", flush=True)
    print(f"LADA 경로: {LADA_DIR}", flush=True)

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg를 찾을 수 없습니다.")

    print("", flush=True)
    print("Gradio 로컬 웹서버를 시작합니다.", flush=True)
    print("Cloudflare 공개 주소는 setup.sh에서 생성됩니다.", flush=True)
    print("", flush=True)

    demo.queue(default_concurrency_limit=1)

    server_port = int(
        os.environ.get("GRADIO_SERVER_PORT", "11111")
    )

    demo.launch(
        server_name="0.0.0.0",
        server_port=server_port,
        share=False,
        inbrowser=False,
        show_error=True,
        allowed_paths=[str(JOBS_DIR)],
    )
