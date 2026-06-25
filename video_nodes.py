import io
import json
import os
import shutil
import threading
import time
from datetime import datetime

import numpy as np
import requests
from PIL import Image

from comfy.comfy_types import IO
import folder_paths


API_BASE = "https://img-api.xn--1ys141f4ks.com"
TMPFILES_UPLOAD_URL = "https://tmpfiles.org/api/v1/upload"
NODE_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_FILE = os.path.join(NODE_DIR, "newapi_video_tasks.json")
TASK_LOCK = threading.Lock()

REQUEST_TIMEOUT_SECONDS = 180
DOWNLOAD_TIMEOUT_SECONDS = 300

VEO_IMAGE_TO_VIDEO_MODEL = "gemini-veo-3.1-generate-preview-ref-8s"
MODEL_ALIAS_MAP = {
    "veo-8s-image-to-video": VEO_IMAGE_TO_VIDEO_MODEL,
}

MODEL_OPTIONS = [
    "sora-2",
    "veo-8s-image-to-video",
]

ASPECT_RATIO_OPTIONS = ["16:9", "9:16", "1:1"]
SECONDS_OPTIONS = ["auto", "12", "16", "20"]
SIZE_OPTIONS = ["auto", "1280x720", "720x1280", "1024x1024"]

SORA_SECONDS = ["12", "16", "20"]
VEO_SECONDS = ["8"]

ASPECT_RATIO_TO_SIZE = {
    "16:9": "1280x720",
    "9:16": "720x1280",
    "1:1": "1024x1024",
}

ACTIVE_STATUSES = {
    "queued",
    "created",
    "submitted",
    "running",
    "processing",
    "in_progress",
    "pending",
}
SUCCESS_STATUSES = {"completed", "success", "succeeded", "finished"}
FAILED_STATUSES = {"failed", "error", "cancelled", "failure"}
TERMINAL_STATUSES = SUCCESS_STATUSES | FAILED_STATUSES | {"downloaded"}
RETRIABLE_ERROR_HINTS = (
    "server_error",
    "timeout_error",
    "system under load",
    "submit failed: 408",
    "submit failed: 429",
    "try again later",
    "temporarily unavailable",
    "upstream",
)


def get_api_key(input_key):
    return input_key.strip() if input_key and input_key.strip() else ""


def _read_tasks():
    if not os.path.exists(TASK_FILE):
        return {}
    try:
        with open(TASK_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _write_tasks(tasks):
    with open(TASK_FILE, "w", encoding="utf-8") as handle:
        json.dump(tasks, handle, ensure_ascii=False, indent=2)


def _next_submit_order(tasks):
    orders = [item.get("submit_order", 0) for item in tasks.values() if isinstance(item, dict)]
    return (max(orders) if orders else 0) + 1


def _save_task(task_id, **fields):
    with TASK_LOCK:
        tasks = _read_tasks()
        current = tasks.get(task_id, {})
        if not current:
            current["submit_order"] = _next_submit_order(tasks)
        current.update(fields)
        tasks[task_id] = current
        _write_tasks(tasks)


def _headers(api_key):
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0",
    }


def _safe_json(response):
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _format_error(payload):
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            code = error.get("code")
            if code and message:
                return f"{code}: {message}"
            if message:
                return str(message)
        message = payload.get("message")
        code = payload.get("code")
        if code and message:
            return f"{code}: {message}"
        if message:
            return str(message)
        return json.dumps(payload, ensure_ascii=False)
    return str(payload)


def _collect_image_tensors(*image_inputs):
    tensors = []
    for image in image_inputs:
        if image is None:
            continue
        if getattr(image, "shape", None) is not None and len(image.shape) == 4:
            tensors.append(image[0])
        else:
            tensors.append(image)
    return tensors


def _tensor_to_png_bytes(image_tensor):
    if hasattr(image_tensor, "detach"):
        array = image_tensor.detach().cpu().numpy()
    else:
        array = image_tensor.cpu().numpy()
    image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _to_direct_tmpfiles_url(url):
    marker = "https://tmpfiles.org/"
    if url.startswith("https://tmpfiles.org/dl/"):
        return url
    if not url.startswith(marker):
        return url
    return url.replace(marker, marker + "dl/", 1)


def _upload_image_to_public_url(image_tensor):
    image_bytes = _tensor_to_png_bytes(image_tensor)
    response = requests.post(
        TMPFILES_UPLOAD_URL,
        files={"file": ("input.png", image_bytes, "image/png")},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = _safe_json(response)
    if payload.get("status") != "success":
        raise ValueError(f"image upload failed: {_format_error(payload)}")
    url = (((payload.get("data") or {}).get("url")) or "").strip()
    if not url:
        raise ValueError(f"image upload missing url: {_format_error(payload)}")
    return _to_direct_tmpfiles_url(url)


def _upload_images(image_tensors):
    return [_upload_image_to_public_url(tensor) for tensor in image_tensors]


def _resolve_model(model, custom_model):
    if custom_model and custom_model.strip():
        return custom_model.strip()
    return MODEL_ALIAS_MAP.get(model, model)


def _resolve_seconds(model, seconds):
    if model == "sora-2":
        allowed = SORA_SECONDS
    else:
        allowed = VEO_SECONDS

    if seconds == "auto":
        return allowed[0], allowed, True
    if seconds in allowed:
        return seconds, allowed, False
    return allowed[0], allowed, True


def _resolve_size(size, aspect_ratio):
    if size != "auto":
        return size
    return ASPECT_RATIO_TO_SIZE.get(aspect_ratio, "1280x720")


def _is_veo_model(model):
    return model == VEO_IMAGE_TO_VIDEO_MODEL


def _build_payload(model, prompt, aspect_ratio, seconds, size, negative_prompt, generate_audio, image_urls):
    payload = {
        "model": model,
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "seconds": str(seconds),
        "size": size,
    }
    if negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()

    if model == "sora-2":
        payload["type"] = 2 if image_urls else 1
        payload["generateAudio"] = bool(generate_audio)
        if image_urls:
            payload["images"] = image_urls[:2]
        return payload

    if image_urls:
        payload["images"] = image_urls[:3]
    payload["generate_audio"] = bool(generate_audio)
    return payload


def _extract_video_url(obj, depth=0):
    if depth > 4:
        return None
    if isinstance(obj, list):
        for item in obj:
            url = _extract_video_url(item, depth + 1)
            if url:
                return url
        return None
    if not isinstance(obj, dict):
        return None

    for key in ("video_url", "url", "download_url", "file_url", "result_url"):
        value = obj.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value

    for value in obj.values():
        if isinstance(value, (dict, list)):
            url = _extract_video_url(value, depth + 1)
            if url:
                return url
    return None


def _parse_task_payload(payload):
    status = str(payload.get("status") or "").strip().lower() or "unknown"
    progress = payload.get("progress")
    error_message = ""
    if isinstance(payload.get("error"), dict):
        error_message = _format_error(payload["error"])
    elif payload.get("message"):
        error_message = str(payload.get("message"))
    elif payload.get("metadata") and isinstance(payload["metadata"], dict):
        meta_url = payload["metadata"].get("url")
        if meta_url:
            error_message = str(meta_url)

    return {
        "id": payload.get("id"),
        "status": status,
        "progress": progress,
        "provider_task_id": payload.get("task_id"),
        "video_url": _extract_video_url(payload),
        "error_message": error_message,
    }


def _submit_task(api_key, payload):
    response = requests.post(
        f"{API_BASE}/v1/videos",
        headers=_headers(api_key),
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    data = _safe_json(response)
    if response.status_code >= 400:
        raise ValueError(_format_error(data))
    return _parse_task_payload(data), data


def _query_task(api_key, task_id):
    response = requests.get(
        f"{API_BASE}/v1/videos/{task_id}",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    data = _safe_json(response)
    if response.status_code >= 400:
        raise ValueError(_format_error(data))
    return _parse_task_payload(data), data


def _download_video(url, output_path):
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        with open(output_path, "wb") as handle:
            shutil.copyfileobj(response.raw, handle)


def _download_sort_key(item):
    task_id, task = item
    return (
        task.get("submit_order", 0),
        task.get("submitted_at", ""),
        task_id,
    )


def _task_root_id(task_id, task):
    return task.get("retry_root_task_id") or task_id


def _is_retriable_failure(task):
    if task.get("status") not in FAILED_STATUSES:
        return False
    message = str(task.get("error_message") or "").lower()
    if not message:
        return True
    return any(hint in message for hint in RETRIABLE_ERROR_HINTS)


def _auto_retry_failed_task(api_key, failed_task_id, task):
    if not task.get("retry_on_transient_failure", True):
        return None
    if task.get("retry_child_task_id"):
        return None

    max_retries = int(task.get("max_retries", 0) or 0)
    retry_count = int(task.get("retry_count", 0) or 0)
    if retry_count >= max_retries:
        return None

    payload = task.get("request_payload")
    if not isinstance(payload, dict):
        return None

    parsed, raw = _submit_task(api_key, payload)
    submitted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_task_id = parsed["id"]
    root_id = _task_root_id(failed_task_id, task)

    new_task_fields = dict(task)
    new_task_fields.update(
        {
            "submitted_at": submitted_at,
            "status": parsed["status"],
            "progress": parsed["progress"],
            "provider_task_id": parsed["provider_task_id"],
            "error_message": parsed["error_message"],
            "video_url": parsed["video_url"],
            "raw_submit": raw,
            "last_query_error": "",
            "retry_count": retry_count + 1,
            "retry_parent_task_id": failed_task_id,
            "retry_root_task_id": root_id,
            "retry_child_task_id": "",
            "retry_note": "",
        }
    )
    _save_task(new_task_id, **new_task_fields)
    _save_task(
        failed_task_id,
        retry_child_task_id=new_task_id,
        last_retry_at=submitted_at,
        retry_note=f"auto retried as {new_task_id}",
    )
    return new_task_id


class NewApiVideoWrapper:
    def __init__(self, path):
        self.path = path

    def get_dimensions(self):
        return (1280, 720) if self.path else (0, 0)

    def save_to(self, path, **kwargs):
        if self.path:
            shutil.copyfile(self.path, path)


class NewApiSubmitVideoTask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "model": (MODEL_OPTIONS, {"default": "sora-2"}),
                "prompt": ("STRING", {"default": "A subtle presenting gesture in front of an office building.", "multiline": True}),
                "aspect_ratio": (ASPECT_RATIO_OPTIONS, {"default": "9:16"}),
                "seconds": (SECONDS_OPTIONS, {"default": "auto"}),
                "size": (SIZE_OPTIONS, {"default": "auto"}),
                "generate_audio": ("BOOLEAN", {"default": False}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "retry_on_transient_failure": ("BOOLEAN", {"default": True}),
                "max_retries": ("INT", {"default": 3, "min": 0, "max": 20}),
            },
            "optional": {
                "custom_model": ("STRING", {"default": "", "multiline": False}),
                "image": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "submit"
    CATEGORY = "NewAPI/Video Async"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def submit(
        self,
        api_key,
        model,
        prompt,
        aspect_ratio,
        seconds,
        size,
        generate_audio,
        negative_prompt,
        retry_on_transient_failure,
        max_retries,
        custom_model="",
        image=None,
        image_2=None,
        image_3=None,
    ):
        key = get_api_key(api_key)
        if not key:
            return ("缺少 API Key",)

        resolved_model = _resolve_model(model, custom_model)
        resolved_seconds, allowed_seconds, adjusted = _resolve_seconds(resolved_model, seconds)
        resolved_size = _resolve_size(size, aspect_ratio)
        image_tensors = _collect_image_tensors(image, image_2, image_3)

        try:
            if _is_veo_model(resolved_model) and not image_tensors:
                return ("[veo-8s-image-to-video] 提交失败：这个模型必须至少上传一张图片",)
            image_urls = _upload_images(image_tensors) if image_tensors else []
            payload = _build_payload(
                resolved_model,
                prompt,
                aspect_ratio,
                resolved_seconds,
                resolved_size,
                negative_prompt,
                generate_audio,
                image_urls,
            )
            parsed, raw = _submit_task(key, payload)
            submitted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _save_task(
                parsed["id"],
                model=resolved_model,
                prompt=prompt,
                submitted_at=submitted_at,
                status=parsed["status"],
                progress=parsed["progress"],
                provider_task_id=parsed["provider_task_id"],
                seconds=resolved_seconds,
                size=resolved_size,
                aspect_ratio=aspect_ratio,
                image_count=len(image_urls),
                request_payload=payload,
                retry_on_transient_failure=bool(retry_on_transient_failure),
                max_retries=int(max_retries),
                retry_count=0,
                retry_root_task_id=parsed["id"],
                retry_child_task_id="",
                retry_note="",
                raw_submit=raw,
            )

            notes = []
            if adjusted:
                notes.append(f"秒数已自动调整为 {resolved_seconds}（可用值：{', '.join(allowed_seconds)}）")
            if image_urls:
                notes.append(f"已上传 {len(image_urls)} 张图片")
            note_text = " | ".join(notes)
            report = f"[{resolved_model}] 提交成功：{parsed['id']}"
            if note_text:
                report += f" | {note_text}"
            return (report,)
        except Exception as exc:
            return (f"[{resolved_model}] 提交失败：{exc}",)


class NewApiQueryTasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "max_items": ("INT", {"default": 20, "min": 1, "max": 200}),
                "auto_retry_failed": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "query"
    CATEGORY = "NewAPI/Video Async"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def query(self, api_key="", max_items=20, auto_retry_failed=True):
        tasks = _read_tasks()
        if not tasks:
            return ("暂无保存的任务",)

        key = get_api_key(api_key)
        refreshed = 0
        retried = []
        success_roots = {
            _task_root_id(task_id, task)
            for task_id, task in tasks.items()
            if task.get("status") in (SUCCESS_STATUSES | {"downloaded"}) or task.get("video_url")
        }
        if key:
            for task_id, task in list(tasks.items()):
                if task.get("status") in TERMINAL_STATUSES and task.get("video_url"):
                    continue
                try:
                    parsed, raw = _query_task(key, task_id)
                    task["status"] = parsed["status"]
                    task["progress"] = parsed["progress"]
                    task["provider_task_id"] = parsed["provider_task_id"]
                    task["last_queried_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    task["raw_query"] = raw
                    if parsed["video_url"]:
                        task["video_url"] = parsed["video_url"]
                    if parsed["error_message"]:
                        task["error_message"] = parsed["error_message"]
                    refreshed += 1
                    root_id = _task_root_id(task_id, task)
                    if task.get("status") in SUCCESS_STATUSES or task.get("video_url"):
                        success_roots.add(root_id)

                    if auto_retry_failed and _is_retriable_failure(task) and root_id not in success_roots:
                        new_task_id = _auto_retry_failed_task(key, task_id, task)
                        if new_task_id:
                            retried.append((task_id, new_task_id))
                    elif _is_retriable_failure(task) and root_id in success_roots and not task.get("retry_note"):
                        task["retry_note"] = "同一轮任务里已经成功生成过，停止继续重试"
                except Exception as exc:
                    task["last_query_error"] = str(exc)
            with TASK_LOCK:
                disk_tasks = _read_tasks()
                for task_id, task in tasks.items():
                    current = disk_tasks.get(task_id, {})
                    current.update(task)
                    disk_tasks[task_id] = current
                _write_tasks(disk_tasks)
                tasks = disk_tasks

        lines = [f"任务总数：{len(tasks)}"]
        if key:
            lines.append(f"本次刷新任务数：{refreshed}")
            if retried:
                lines.append(f"本次自动重试次数：{len(retried)}")
        else:
            lines.append("未提供 API Key，本次仅显示本地缓存状态")

        ordered = sorted(tasks.items(), key=lambda item: item[1].get("submitted_at", ""), reverse=True)
        for task_id, task in ordered[:max_items]:
            status = task.get("status", "unknown")
            progress = task.get("progress")
            model = task.get("model", "unknown")
            prefix = "[已成功]" if status in SUCCESS_STATUSES else "[失败]" if status in FAILED_STATUSES else "[进行中]"
            line = f"{prefix} {model} | {status}"
            if progress is not None:
                line += f" | {progress}%"
            line += f" | {task_id}"
            if task.get("provider_task_id"):
                line += f" | 上游任务号 {task['provider_task_id']}"
            if task.get("video_url"):
                line += " | 已拿到视频地址"
            lines.append(line)
            if task.get("retry_note"):
                lines.append(f"重试说明：{task['retry_note']}")
            if task.get("error_message"):
                if auto_retry_failed and _is_retriable_failure(task) and not task.get("retry_child_task_id"):
                    lines.append(f"失败原因：{task['error_message']}")
                    lines.append("状态说明：失败，正在重新生成")
                else:
                    lines.append(f"失败原因：{task['error_message']}")
            if task.get("last_query_error"):
                lines.append(f"查询异常：{task['last_query_error']}")

        for old_task_id, new_task_id in retried:
            lines.append(f"自动重试：{old_task_id} -> {new_task_id}")

        return ("\n".join(lines),)


class NewApiDownloadNextVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {}

    RETURN_TYPES = (IO.VIDEO, "STRING")
    RETURN_NAMES = ("video", "report")
    FUNCTION = "get"
    CATEGORY = "NewAPI/Video Async"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def get(self):
        with TASK_LOCK:
            tasks = _read_tasks()
            target = next(
                (
                    (task_id, task)
                    for task_id, task in sorted(tasks.items(), key=_download_sort_key)
                    if task.get("video_url")
                    and task.get("status") in (SUCCESS_STATUSES | FAILED_STATUSES)
                    and not task.get("video_path")
                ),
                None,
            )
            if not target:
                return (NewApiVideoWrapper(None), "暂时没有可下载的视频")
            task_id, task = target
            task["downloading"] = True
            _write_tasks(tasks)

        filename = f"newapi_{task.get('model', 'video')}_{task_id}.mp4"
        filename = filename.replace("/", "_").replace("\\", "_").replace(":", "_")
        output_path = os.path.join(folder_paths.get_output_directory(), filename)

        try:
            _download_video(task["video_url"], output_path)
        except Exception as exc:
            with TASK_LOCK:
                tasks = _read_tasks()
                if task_id in tasks:
                    tasks[task_id]["downloading"] = False
                    tasks[task_id]["download_error"] = str(exc)
                    _write_tasks(tasks)
            return (NewApiVideoWrapper(None), f"下载失败：{exc}")

        with TASK_LOCK:
            tasks = _read_tasks()
            if task_id in tasks:
                tasks[task_id]["downloading"] = False
                tasks[task_id]["status"] = "downloaded"
                tasks[task_id]["video_path"] = output_path
                tasks[task_id]["downloaded_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                _write_tasks(tasks)
        return (NewApiVideoWrapper(output_path), f"下载成功：{filename}")


NODE_CLASS_MAPPINGS = {
    "NewApiSubmitVideoTask": NewApiSubmitVideoTask,
    "NewApiQueryTasks": NewApiQueryTasks,
    "NewApiDownloadNextVideo": NewApiDownloadNextVideo,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "NewApiSubmitVideoTask": "1. NewAPI Submit Video Task",
    "NewApiQueryTasks": "2. NewAPI Query Video Tasks",
    "NewApiDownloadNextVideo": "3. NewAPI Download Next Video",
}
