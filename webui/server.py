#!/usr/bin/env python3
"""
Tela MiniMax-H3 Studio — Zero-Dependency Local Multimodal WebUI Backend
Supports Image (multi-ref MAX), Video (<Video 1>), Audio (<Audio 1>), First/Last Frame,
Custom er_sde Sampler, Native FP16 Video VAE, S1/S3/Old Schedules, One-Click Two-Pass (二采),
Auto Sidecar .txt Logging, Live GPU Telemetry, and HTTP Range Video Streaming.
"""

import datetime
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

WEBUI_DIR = Path(__file__).resolve().parent
TELA_ROOT = Path(os.environ.get("TELA_ROOT") or WEBUI_DIR.parent).resolve()

def _detect_bin_dir() -> Path:
    if os.environ.get("TELA_BIN"):
        return Path(os.environ["TELA_BIN"]).resolve()
    for cand in (TELA_ROOT / "bin", TELA_ROOT / "build", WEBUI_DIR.parent / "bin", WEBUI_DIR.parent / "build"):
        if (cand / "tela.exe").exists() or (cand / "tela").exists():
            return cand.resolve()
    return (TELA_ROOT / "bin").resolve()

TELA_BIN = _detect_bin_dir()
TELA_EXE = (TELA_BIN / "tela.exe") if (TELA_BIN / "tela.exe").exists() else (TELA_BIN / ("tela.exe" if os.name == "nt" else "tela"))
FFMPEG_EXE = (TELA_BIN / "ffmpeg.exe") if (TELA_BIN / "ffmpeg.exe").exists() else Path(shutil.which("ffmpeg") or "ffmpeg")
FFPROBE_EXE = (TELA_BIN / "ffprobe.exe") if (TELA_BIN / "ffprobe.exe").exists() else Path(shutil.which("ffprobe") or "ffprobe")
MODELS_DIR = Path(os.environ.get("TELA_MODELS") or (TELA_ROOT / "models")).resolve()
DIFFUSION_DIR = MODELS_DIR / "diffusion_models"
LORAS_DIR = MODELS_DIR / "loras"
CACHE_DIR = Path(os.environ.get("TELA_CACHE") or (TELA_ROOT / "cache")).resolve()
OUTPUT_DIR = Path(os.environ.get("TELA_OUTPUT") or (TELA_ROOT / "output")).resolve()
UPLOADS_DIR = WEBUI_DIR / "uploads"
FAVORITES_DIR = WEBUI_DIR / "favorites"
FAVORITES_JSON = WEBUI_DIR / "favorites.json"
PROMPTS_JSON = WEBUI_DIR / "prompt_presets.json"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
FAVORITES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCHEDULES = {
    "s1_9step": {
        "label": "S1 最优 9步 (beta7 + 2cos@0.80) ⭐ 推荐",
        "steps": 9,
        "knots": "1.0,0.993665,0.977398,0.947077,0.889464,0.769049,0.656424,0.384524,0.112625,0.0",
    },
    "s3_8step": {
        "label": "S3 快速 8步 (beta7 + 1cos@0.80)",
        "steps": 8,
        "knots": "1.0,0.993665,0.977398,0.947077,0.889464,0.769049,0.576787,0.192262,0.0",
    },
    "old_7step": {
        "label": "旧版基线 7步 (beta6 + 1cos@0.70)",
        "steps": 7,
        "knots": "1.0000,0.9917,0.9694,0.9234,0.8206,0.5487,0.2744,0.0000",
    },
    "free_steps": {
        "label": "自由步数 (--steps N)",
        "steps": 12,
        "knots": "",
    },
    "custom_knots": {
        "label": "自定义 --knots",
        "steps": 9,
        "knots": "1.0,0.993665,0.977398,0.947077,0.889464,0.769049,0.656424,0.384524,0.112625,0.0",
    },
}

PASS2_KNOTS_DEFAULT = "0.8466,0.7523,0.5873,0.3032,0.0"

INCOMPATIBLE_LORA_PATTERNS = [
    "h3_动态增强",
    "电影感lorav1.0正式版",
    "lorawithals",
    "dasiwaref2vahybridv1_0_curveproj1025",
]

H3_CKPT_KEYWORDS = [
    "minimax",
    "h3",
    "ref2va",
    "fl2va",
    "singularity",
    "cobijada",
    "viggle",
    "hybrid",
]

DEFAULT_CKPT = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"


def sanitize_filename(name: str) -> str:
    base = os.path.basename(name or "file")
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .")
    return base or "upload.bin"


def sanitize_ascii_id(name: str, fallback: str = "item") -> str:
    """Keep strictly ASCII [A-Za-z0-9_-] so Windows C++ tela.exe/ffprobe never fail on GBK/UTF-8 paths."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "")).strip("_")
    return (s[:48] or fallback)


def align_32(v: int, lo: int = 64) -> int:
    return max(lo, int(round(v / 32.0)) * 32)


def align_h3_frames(n: int) -> int:
    """Match ComfyUI EmptyMiniMaxH3LatentAV & tela geometry.cpp: 17k + 5 grid (1 for stills)."""
    if n <= 1:
        return 1
    n = max(5, int(n))
    rem = (n - 5) % 17
    return n if rem == 0 else n + (17 - rem)


def calc_max_ref_size(w: int, h: int, short_edge_cap: int = 2048) -> str:
    """Bit-exact ComfyUI MiniMaxH3ReferenceToVideo `max` mode:
    keep original resolution (never upscale), only downscale if short edge > 2048, 32-aligned."""
    if w <= 0 or h <= 0:
        return "0.92mp"
    scale = min(1.0, short_edge_cap / float(min(w, h)))
    nw = align_32(int(round(w * scale)), 32)
    nh = align_32(int(round(h * scale)), 32)
    return f"{nw}x{nh}"


def sanitize_ref_size_spec(spec: str) -> str:
    s = str(spec or "").strip().lower()
    if not s or s in ("auto", "match"):
        return ""
    m = re.match(r"^(\d+)x(\d+)$", s)
    if m:
        return f"{align_32(int(m.group(1)), 32)}x{align_32(int(m.group(2)), 32)}"
    return s


def probe_media(path: Path, kind: str) -> dict:
    info = {
        "name": path.name,
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "kind": kind,
    }
    if kind in ("image", "first_frame", "last_frame"):
        try:
            with Image.open(path) as im:
                w, h = im.size
            info["width"] = w
            info["height"] = h
            info["max_spec"] = calc_max_ref_size(w, h)
        except Exception as e:
            info["probe_error"] = str(e)
            info["max_spec"] = "0.5mp"
    elif kind in ("video", "audio", "canvas"):
        try:
            cmd = [
                str(FFPROBE_EXE),
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout)
                fmt = data.get("format", {})
                dur = float(fmt.get("duration") or 0.0)
                info["duration"] = round(dur, 2)
                has_audio = False
                for st in data.get("streams", []):
                    ctype = st.get("codec_type")
                    if ctype == "video" and "width" not in info:
                        info["width"] = int(st.get("width") or 0)
                        info["height"] = int(st.get("height") or 0)
                        info["vcodec"] = st.get("codec_name", "")
                        fps_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "24/1"
                        try:
                            num, den = fps_str.split("/")
                            fps = float(num) / float(den) if float(den) else 24.0
                        except Exception:
                            fps = 24.0
                        info["fps"] = round(fps, 2)
                        nb = st.get("nb_frames")
                        if nb and str(nb).isdigit():
                            info["frames"] = int(nb)
                        elif dur > 0:
                            info["frames"] = int(round(dur * fps))
                    elif ctype == "audio":
                        has_audio = True
                        info["acodec"] = st.get("codec_name", "")
                        info["sample_rate"] = int(st.get("sample_rate") or 0)
                        info["channels"] = int(st.get("channels") or 0)
                info["has_audio"] = has_audio
        except Exception as e:
            info["probe_error"] = str(e)
    return info


def get_gpu_telemetry() -> dict:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 6:
                return {
                    "ok": True,
                    "name": parts[0],
                    "vram_used_mb": float(parts[1]),
                    "vram_total_mb": float(parts[2]),
                    "util_pct": float(parts[3]),
                    "temp_c": float(parts[4]),
                    "power_w": float(parts[5]),
                }
    except Exception:
        pass
    return {"ok": False}


def list_models() -> dict:
    h3_ckpts = []
    all_ckpts = []
    if DIFFUSION_DIR.exists():
        for p in sorted(DIFFUSION_DIR.glob("*.safetensors"), key=lambda x: x.name.lower()):
            gb = round(p.stat().st_size / (1024**3), 2)
            low = p.name.lower()
            is_h3 = any(k in low for k in H3_CKPT_KEYWORDS)
            item = {
                "name": p.name,
                "size_gb": gb,
                "is_h3": is_h3,
                "pruned_hint": ("pruned" in low or "int4" in low or "nvfp4" in low),
                "bf16_hint": ("bf16" in low),
            }
            all_ckpts.append(item)
            if is_h3:
                h3_ckpts.append(item)

    loras = []
    if LORAS_DIR.exists():
        for p in sorted(LORAS_DIR.rglob("*.safetensors"), key=lambda x: str(x).lower()):
            rel = str(p.relative_to(LORAS_DIR)).replace("\\", "/")
            low = rel.lower()
            incompat = any(pat in low for pat in INCOMPATIBLE_LORA_PATTERNS)
            mb = round(p.stat().st_size / (1024**2), 1)
            loras.append(
                {
                    "name": rel,
                    "size_mb": mb,
                    "incompatible": incompat,
                }
            )

    cached_refs = []
    if CACHE_DIR.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in sorted(CACHE_DIR.glob(ext)):
                info = probe_media(p, "image")
                info["url"] = "/media/cache/" + urllib.parse.quote(p.name)
                cached_refs.append(info)

    return {
        "default_ckpt": DEFAULT_CKPT,
        "output_dir": str(OUTPUT_DIR),
        "h3_ckpts": h3_ckpts,
        "all_ckpts": all_ckpts,
        "loras": loras,
        "cached_refs": cached_refs,
        "schedules": SCHEDULES,
        "pass2_knots": PASS2_KNOTS_DEFAULT,
    }


def list_gallery() -> list:
    items = []
    if not OUTPUT_DIR.exists():
        return items
    for p in OUTPUT_DIR.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in (".mp4", ".png", ".jpg", ".webp"):
            continue
        # Skip slice sheets & extracted frames from main gallery clutter
        rel_parts = p.relative_to(OUTPUT_DIR).parts
        if any("slices" in part.lower() for part in rel_parts[:-1]):
            continue
        rel = "/".join(rel_parts)
        st = p.stat()
        sidecar = p.with_suffix(".txt")
        items.append(
            {
                "rel": rel,
                "name": p.name,
                "folder": rel_parts[0] if len(rel_parts) > 1 else "(根目录)",
                "ext": ext,
                "size_mb": round(st.st_size / (1024**2), 2),
                "mtime": st.st_mtime,
                "mtime_str": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "url": "/media/output/" + urllib.parse.quote(rel),
                "has_txt": sidecar.exists(),
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


class RenderManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"  # idle | running | done | error | aborted
        self.phase = ""
        self.progress = 0
        self.started_at = 0.0
        self.finished_at = 0.0
        self.logs = []
        self.outputs = []
        self.error = ""
        self.cmd_preview = ""
        self.current_proc = None
        self.abort_flag = False
        self.job_id = ""

    def _log(self, line: str):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {line}")
            if len(self.logs) > 4000:
                self.logs = self.logs[-3000:]

    def get_status(self, since: int = 0) -> dict:
        with self.lock:
            now = time.time()
            elapsed = (
                round((self.finished_at or now) - self.started_at, 1)
                if self.started_at > 0
                else 0.0
            )
            return {
                "state": self.state,
                "job_id": self.job_id,
                "phase": self.phase,
                "progress": self.progress,
                "elapsed_s": elapsed,
                "error": self.error,
                "outputs": list(self.outputs),
                "cmd_preview": self.cmd_preview,
                "total_logs": len(self.logs),
                "logs": self.logs[since:],
            }

    def stop(self) -> dict:
        with self.lock:
            if self.state != "running":
                return {"ok": True, "msg": "当前无运行中任务"}
            self.abort_flag = True
            proc = self.current_proc
        self._log("⚠️ 收到用户中止指令，正在终止子进程树并释放显存...")
        if proc and proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10,
                )
            except Exception as e:
                self._log(f"taskkill 异常: {e}")
        return {"ok": True, "msg": "已发送中止信号"}

    def start_job(self, cfg: dict) -> dict:
        with self.lock:
            if self.state == "running":
                return {"ok": False, "error": "已有渲染任务正在运行，请等待完成或先点击中止。"}
            self.state = "running"
            self.phase = "初始化任务"
            self.progress = 2
            self.started_at = time.time()
            self.finished_at = 0.0
            self.logs = []
            self.outputs = []
            self.error = ""
            self.abort_flag = False
            self.job_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        t = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True)
        t.start()
        return {"ok": True, "job_id": self.job_id}

    def _run_subprocess(self, cmd: list, env: dict, phase_name: str, prog_start: int, prog_end: int) -> int:
        with self.lock:
            if self.abort_flag:
                return -999
            self.phase = phase_name
            self.progress = prog_start
        self._log(f">>> 开始阶段: {phase_name}")
        self._log("CMD: " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(TELA_ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with self.lock:
            self.current_proc = proc

        step_re = re.compile(r"step=(\d+)/(\d+)")
        win_re = re.compile(r"window=(\d+)/(\d+)")
        cur_win = 1
        tot_win = 1

        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                self._log(line)
                wm = win_re.search(line)
                if wm:
                    cur_win = int(wm.group(1))
                    tot_win = max(1, int(wm.group(2)))
                sm = step_re.search(line)
                if sm:
                    s_cur = int(sm.group(1))
                    s_tot = max(1, int(sm.group(2)))
                    frac = ((cur_win - 1) + (s_cur / s_tot)) / tot_win
                    p = int(prog_start + frac * (prog_end - prog_start) * 0.9)
                    with self.lock:
                        self.progress = max(self.progress, min(prog_end - 1, p))
                elif "decode video_vae:" in line:
                    with self.lock:
                        self.progress = max(self.progress, prog_end - 2)

        rc = proc.wait()
        with self.lock:
            self.current_proc = None
            if self.abort_flag:
                return -999
        return rc

    def _write_sidecar(self, media_path: Path, desc: str, config_lines: list, prompt_text: str):
        txt_path = media_path.with_suffix(".txt")
        try:
            rel = str(media_path.relative_to(OUTPUT_DIR))
        except Exception:
            rel = media_path.name
        lines = [
            f"视频文件: {rel}",
            f"任务说明: {desc}",
            "",
            "================ 配置参数 ================",
            *config_lines,
            "",
            "================ 提示词 (Prompt) ================",
            prompt_text.strip(),
            "",
        ]
        txt_path.write_text("\r\n".join(lines), encoding="utf-8-sig")

    def _run_worker(self, cfg: dict):
        try:
            env = os.environ.copy()
            env["PATH"] = f"{TELA_BIN};{env.get('PATH', '')}"
            env["TELA_MODELS"] = str(MODELS_DIR)
            env["TELA_CACHE"] = str(CACHE_DIR)
            vram_budget = str(cfg.get("vram_budget") or "10gb").strip()
            env["TELA_VRAM_BUDGET"] = vram_budget

            job_name = sanitize_ascii_id(cfg.get("job_name"), f"webui_{self.job_id}")
            subfolder = sanitize_ascii_id(cfg.get("subfolder"), "webui_runs")
            out_dir = OUTPUT_DIR / subfolder
            out_dir.mkdir(parents=True, exist_ok=True)

            prompt_text = str(cfg.get("prompt") or "").strip()
            if not prompt_text:
                raise ValueError("提示词不能为空")
            prompt_neg = str(cfg.get("prompt_neg") or "").strip()

            prompt_file = out_dir / f"{job_name}_prompt.txt"
            prompt_file.write_text(prompt_text, encoding="utf-8")
            neg_file = None
            if prompt_neg:
                neg_file = out_dir / f"{job_name}_prompt_neg.txt"
                neg_file.write_text(prompt_neg, encoding="utf-8")

            ckpt = str(cfg.get("checkpoint") or DEFAULT_CKPT).strip()
            dit_quant = str(cfg.get("dit_quant") or "int8").strip()
            vae_dec = str(cfg.get("vae_dec") or "fp16").strip()
            vae_enc = str(cfg.get("vae_enc") or "fp16").strip()
            sampler = str(cfg.get("sampler") or "er_sde").strip()
            shift = str(cfg.get("shift") or "12/3").strip()
            spark = "on" if cfg.get("spark", True) else "off"
            cfg_scale = float(cfg.get("cfg") or 1.0)
            seed = int(cfg.get("seed") if cfg.get("seed") is not None else 42)
            width = align_32(int(cfg.get("width") or 1280), 256)
            height = align_32(int(cfg.get("height") or 736), 256)
            raw_frames = int(cfg.get("frames") or 124)
            frames = align_h3_frames(raw_frames)
            if frames != raw_frames:
                self._log(f"ℹ️ 帧数已按 MiniMax-H3 17k+5 网格自动对齐: {raw_frames} → {frames}")
            output_fps = float(cfg.get("output_fps") or 24.0)
            fps_mode = str(cfg.get("fps_mode") or "resample").strip()
            audio_mode = str(cfg.get("audio_mode") or "generate").strip()
            crf = int(cfg.get("crf") if cfg.get("crf") is not None else 16)

            sched_key = str(cfg.get("schedule_preset") or "s1_9step")
            knots_p1 = str(cfg.get("knots") or "").strip()
            steps_p1 = int(cfg.get("steps") or 9)
            if sched_key in SCHEDULES and sched_key not in ("free_steps", "custom_knots"):
                knots_p1 = SCHEDULES[sched_key]["knots"]
                steps_p1 = SCHEDULES[sched_key]["steps"]

            is_still = frames == 1

            # References: up to 9 images + up to 3 videos (each with opt-in use_audio) + up to 3 standalone audios, OR first/last frame
            ref_images = (cfg.get("ref_images") or [])[:9]
            ref_videos = list(cfg.get("ref_videos") or [])
            if not ref_videos and cfg.get("ref_video") and cfg["ref_video"].get("path"):
                rv_legacy = dict(cfg["ref_video"])
                rv_legacy.setdefault("use_audio", False)
                ref_videos = [rv_legacy]
            ref_videos = [v for v in ref_videos if v and v.get("path")][:3]

            ref_audios = list(cfg.get("ref_audios") or [])
            if not ref_audios and cfg.get("ref_audio") and cfg["ref_audio"].get("path"):
                ref_audios = [cfg["ref_audio"]]
            ref_audios = [a for a in ref_audios if a and a.get("path")][:3]

            first_frame = cfg.get("first_frame") or None
            last_frame = cfg.get("last_frame") or None
            ref_tokens = str(cfg.get("ref_tokens") or "full").strip()
            drop_ref_video_p2 = bool(cfg.get("drop_ref_video_p2", True))

            def ensure_ascii_media_path(p_str: str, fallback_ext: str) -> str:
                p = Path(p_str)
                if not p.exists():
                    raise FileNotFoundError(f"参考文件不存在: {p}")
                needs_copy = (not all(ord(ch) < 128 for ch in str(p))) or (" " in p.name)
                ext = p.suffix.lower()
                if ext == ".jfif":
                    needs_copy = True
                    fallback_ext = ".jpg"
                if not needs_copy:
                    return str(p)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                safe_ext = fallback_ext if ext in ("", ".jfif") else ext
                dst = UPLOADS_DIR / f"safe_{ts}{safe_ext}"
                if ext == ".jfif":
                    with Image.open(p) as im:
                        im.convert("RGB").save(dst, format="JPEG", quality=95)
                else:
                    shutil.copy2(p, dst)
                self._log(f"ℹ️ 参考文件路径含中文/空格或非标准后缀，已自动转为安全路径: {dst.name}")
                return str(dst)

            ref_args = []
            ref_args_p2 = []
            ref_desc_list = []

            if first_frame or last_frame:
                if first_frame:
                    fp = ensure_ascii_media_path(first_frame["path"], ".png")
                    ref_args += ["--first-frame", fp]
                    ref_args_p2 += ["--first-frame", fp]
                    ref_desc_list.append(f"first_frame={first_frame['name']}")
                if last_frame:
                    lp = ensure_ascii_media_path(last_frame["path"], ".png")
                    ref_args += ["--last-frame", lp]
                    ref_args_p2 += ["--last-frame", lp]
                    ref_desc_list.append(f"last_frame={last_frame['name']}")
            else:
                for idx_i, img in enumerate(ref_images, 1):
                    p = ensure_ascii_media_path(img["path"], ".jpg")
                    spec = sanitize_ref_size_spec(img.get("size_spec") or "")
                    if spec:
                        ref_args += ["--ref", f"{p}:{spec}"]
                        ref_args_p2 += ["--ref", f"{p}:{spec}"]
                        ref_desc_list.append(f"<Picture {idx_i}>={img['name']}:{spec}")
                    else:
                        ref_args += ["--ref", p]
                        ref_args_p2 += ["--ref", p]
                        ref_desc_list.append(f"<Picture {idx_i}>={img['name']}:match")

                # Check if forced audio mode needs a legacy --ref audio track
                forced_audio_consumed_vid = -1
                forced_audio_consumed_aud = -1
                if audio_mode == "forced" and not is_still:
                    if ref_audios:
                        ap0 = ensure_ascii_media_path(ref_audios[0]["path"], ".wav")
                        ref_args += ["--ref", ap0]
                        ref_args_p2 += ["--ref", ap0]
                        forced_audio_consumed_aud = 0
                        ref_desc_list.append(f"forced_audio={ref_audios[0]['name']}")
                    else:
                        for vi, rv in enumerate(ref_videos):
                            if rv.get("use_audio"):
                                # Extract its audio track as wav so forced mode works even with multi-video
                                vp_src = ensure_ascii_media_path(rv["path"], ".mp4")
                                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                                ext_wav = UPLOADS_DIR / f"forced_va_{ts}.wav"
                                res_ext = subprocess.run(
                                    [str(FFMPEG_EXE), "-y", "-loglevel", "error", "-i", vp_src, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(ext_wav)],
                                    capture_output=True, text=True, timeout=60,
                                )
                                if res_ext.returncode == 0 and ext_wav.exists():
                                    ref_args += ["--ref", str(ext_wav)]
                                    ref_args_p2 += ["--ref", str(ext_wav)]
                                    forced_audio_consumed_vid = vi
                                    ref_desc_list.append(f"forced_video_audio=<Video {vi+1}>")
                                break

                use_legacy_single_guide = (
                    len(ref_videos) == 1
                    and len(ref_audios) == 0
                    and ref_tokens != "full"
                    and bool(ref_videos[0].get("use_audio"))
                )
                audio_counter = 0
                for vi, rv in enumerate(ref_videos):
                    vp = ensure_ascii_media_path(rv["path"], ".mp4")
                    vspec = str(rv.get("size_spec") or "orig").strip().lower()
                    use_va = bool(rv.get("use_audio", False))
                    if use_legacy_single_guide:
                        vid_flag = ["--ref", f"{vp}:{vspec}"] if (vspec and vspec != "orig") else ["--ref", vp]
                        ref_args += vid_flag
                        if not drop_ref_video_p2:
                            ref_args_p2 += vid_flag
                        ref_args += ["--ref-tokens", ref_tokens]
                        if not drop_ref_video_p2:
                            ref_args_p2 += ["--ref-tokens", ref_tokens]
                        audio_counter += 1
                        ref_desc_list.append(f"<Video 1>={rv['name']} (audio=<Audio {audio_counter}>, tokens={ref_tokens})")
                    else:
                        # Native ComfyUI-parity --ref-video path[:mp][:audio|mute]
                        parts = [vp]
                        if vspec and vspec != "orig":
                            parts.append(vspec)
                        # If already fed as forced audio track, avoid double-encoding audio ref
                        eff_va = use_va and (vi != forced_audio_consumed_vid)
                        parts.append("audio" if eff_va else "mute")
                        spec_str = ":".join(parts)
                        ref_args += ["--ref-video", spec_str]
                        if not drop_ref_video_p2:
                            ref_args_p2 += ["--ref-video", spec_str]
                        if use_va:
                            audio_counter += 1
                            ref_desc_list.append(f"<Video {vi+1}>={rv['name']} ({vspec}, 参考视频音频=<Audio {audio_counter}>)")
                        else:
                            ref_desc_list.append(f"<Video {vi+1}>={rv['name']} ({vspec}, 不参考音频)")

                for ai, ra in enumerate(ref_audios):
                    if ai == forced_audio_consumed_aud:
                        audio_counter += 1
                        continue
                    ap = ensure_ascii_media_path(ra["path"], ".wav")
                    ref_args += ["--ref-audio", ap]
                    ref_args_p2 += ["--ref-audio", ap]
                    audio_counter += 1
                    ref_desc_list.append(f"<Audio {audio_counter}>={ra['name']}")

            # LoRAs
            loras_cfg = cfg.get("loras") or []

            def build_lora_args(pass_idx: int):
                args = ["--lora", "none"]
                descs = []
                for item in loras_cfg:
                    name = str(item.get("name") or "").strip()
                    if not name:
                        continue
                    w_val = item.get("weight_p2" if pass_idx == 2 else "weight_p1")
                    if w_val is None or str(w_val).strip() == "":
                        w_val = item.get("weight", 0)
                    w = float(w_val)
                    if abs(w) < 1e-6:
                        continue
                    mode = str(item.get("mode") or "fold").strip()
                    spec = f"{name}:{w:g}" if mode == "fold" else f"{name}:{w:g}:{mode}"
                    args += ["--lora", spec]
                    descs.append(spec)
                return args, descs

            two_pass = bool(cfg.get("two_pass", False)) and (not is_still)
            up_scale = float(cfg.get("upscale_factor") or 1.4)
            p2_w = max(64, int(round((width * up_scale) / 32.0)) * 32)
            p2_h = max(64, int(round((height * up_scale) / 32.0)) * 32)
            # Clamp to H3 1920x1088 ceiling while keeping aspect ratio
            if max(p2_w, p2_h) > 1920 or (p2_w * p2_h) > (1920 * 1088):
                ratio = min(1920.0 / max(p2_w, p2_h), ((1920.0 * 1088.0) / (p2_w * p2_h)) ** 0.5)
                p2_w = max(64, int((p2_w * ratio) // 32) * 32)
                p2_h = max(64, int((p2_h * ratio) // 32) * 32)

            p2_knots = str(cfg.get("pass2_knots") or PASS2_KNOTS_DEFAULT).strip()
            win_p1 = int(cfg.get("window_frames_p1") or 0)
            win_p2 = int(cfg.get("window_frames_p2") or (141 if frames > 141 else 0))

            ext = ".png" if is_still else ".mp4"
            p1_path = (
                out_dir / f"{job_name}_pass1_{width}x{height}{ext}"
                if two_pass
                else out_dir / f"{job_name}_{width}x{height}{ext}"
            )

            lora_p1_args, lora_p1_descs = build_lora_args(1)
            cmd_p1 = [
                str(TELA_EXE),
                "render",
                "--checkpoint",
                ckpt,
                "--quant",
                f"dit={dit_quant}",
                "--quant",
                f"vae-video-dec={vae_dec}",
                "--quant",
                f"vae-video-enc={vae_enc}",
                "--spark",
                spark,
                "--vram-budget",
                vram_budget,
                *lora_p1_args,
                *ref_args,
                "--sampler",
                sampler,
                "--cfg",
                str(cfg_scale),
                "--shift",
                shift,
            ]
            if knots_p1 and sched_key != "free_steps":
                cmd_p1 += ["--knots", knots_p1]
            else:
                cmd_p1 += ["--steps", str(steps_p1)]
            cmd_p1 += [
                "--size",
                f"{width}x{height}",
                "--frames",
                str(frames),
                "--audio",
                "none" if is_still else audio_mode,
                "--seed",
                str(seed),
                "--crf",
                str(crf),
                "--preview",
                "off",
                "--prompt",
                f"@{prompt_file}",
                "-o",
                str(p1_path),
            ]
            if neg_file and cfg_scale > 1.0:
                cmd_p1 += ["--prompt-neg", f"@{neg_file}"]
            if win_p1 > 0 and not is_still:
                cmd_p1 += ["--window-frames", str(win_p1)]

            with self.lock:
                self.cmd_preview = " ".join(cmd_p1)

            t0 = time.time()
            rc1 = self._run_subprocess(
                cmd_p1,
                env,
                f"Pass 1 渲染 ({width}×{height}, {frames}f, {sampler} + {vae_dec} VAE)",
                5,
                50 if two_pass else 98,
            )
            if rc1 == -999:
                with self.lock:
                    self.state = "aborted"
                    self.phase = "已中止"
                    self.finished_at = time.time()
                return
            if rc1 != 0 or not p1_path.exists():
                hint = self._last_error_line()
                raise RuntimeError(f"Pass 1 渲染失败 (exit={rc1})" + (f": {hint}" if hint else ""))

            dur1 = round(time.time() - t0, 1)
            self._write_sidecar(
                p1_path,
                f"WebUI {'Pass 1' if two_pass else '单采成片'}（{width}x{height}, {frames}f, {sampler} + {vae_dec} VAE, 耗时 {dur1}s）",
                [
                    f"Checkpoint: {ckpt}",
                    "Text Encoder: qwen3vl_32b_minimax_h3_int8_convrot.safetensors (embed_tokens=BF16)",
                    f"Quant: dit={dit_quant}, vae-video-dec={vae_dec}, vae-video-enc={vae_enc}",
                    f"Spark: {spark} | VRAM Budget: {vram_budget}",
                    f"LoRAs: {', '.join(lora_p1_descs) if lora_p1_descs else 'none'}",
                    f"Sampler: {sampler} | CFG: {cfg_scale} | Shift: {shift} | Schedule: {sched_key}",
                    f"Knots: {knots_p1}" if (knots_p1 and sched_key != "free_steps") else f"Steps: {steps_p1}",
                    f"Size: {width}x{height} | Frames: {frames} | Audio: {'none' if is_still else audio_mode} | Seed: {seed}",
                    f"Refs: {', '.join(ref_desc_list) if ref_desc_list else 'none'}",
                    f"Elapsed: {dur1}s",
                ],
                prompt_text,
            )

            rel1 = str(p1_path.relative_to(OUTPUT_DIR)).replace("\\", "/")
            with self.lock:
                self.outputs.append({"label": "Pass 1" if two_pass else "成片", "rel": rel1, "url": "/media/output/" + urllib.parse.quote(rel1)})

            if two_pass:
                p1_up = out_dir / f"{job_name}_pass1_up_{p2_w}x{p2_h}.mp4"
                cmd_up = [
                    str(FFMPEG_EXE),
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(p1_path),
                    "-vf",
                    f"scale={p2_w}:{p2_h}:flags=lanczos",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "10",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    str(p1_up),
                ]
                rc_up = self._run_subprocess(cmd_up, env, f"Lanczos 放大 ({width}×{height} → {p2_w}×{p2_h})", 51, 55)
                if rc_up == -999:
                    with self.lock:
                        self.state = "aborted"
                        self.phase = "已中止"
                        self.finished_at = time.time()
                    return
                if rc_up != 0 or not p1_up.exists():
                    raise RuntimeError(f"FFmpeg 放大失败 (exit={rc_up})")

                self._write_sidecar(
                    p1_up,
                    f"WebUI Pass 1 {up_scale}x Lanczos 放大中间文件（{p2_w}x{p2_h}）",
                    [
                        f"Source: {p1_path.name}",
                        f"Process: ffmpeg scale={p2_w}:{p2_h}:flags=lanczos crf=10",
                        f"Size: {p2_w}x{p2_h} | Frames: {frames}",
                    ],
                    prompt_text,
                )

                p2_path = out_dir / f"{job_name}_pass2_{p2_w}x{p2_h}.mp4"
                lora_p2_args, lora_p2_descs = build_lora_args(2)
                cmd_p2 = [
                    str(TELA_EXE),
                    "render",
                    "--checkpoint",
                    ckpt,
                    "--quant",
                    f"dit={dit_quant}",
                    "--quant",
                    f"vae-video-dec={vae_dec}",
                    "--quant",
                    f"vae-video-enc={vae_enc}",
                    "--spark",
                    spark,
                    "--vram-budget",
                    vram_budget,
                    *lora_p2_args,
                    *ref_args_p2,
                    "--canvas",
                    str(p1_up),
                    "--sampler",
                    sampler,
                    "--cfg",
                    str(cfg_scale),
                    "--shift",
                    shift,
                    "--knots",
                    p2_knots,
                    "--size",
                    f"{p2_w}x{p2_h}",
                    "--frames",
                    str(frames),
                    "--audio",
                    audio_mode,
                    "--seed",
                    str(seed),
                    "--crf",
                    str(crf),
                    "--preview",
                    "off",
                    "--prompt",
                    f"@{prompt_file}",
                    "-o",
                    str(p2_path),
                ]
                if neg_file and cfg_scale > 1.0:
                    cmd_p2 += ["--prompt-neg", f"@{neg_file}"]
                if win_p2 > 0:
                    cmd_p2 += ["--window-frames", str(win_p2)]

                t2 = time.time()
                rc2 = self._run_subprocess(
                    cmd_p2,
                    env,
                    f"Pass 2 二采精修 ({p2_w}×{p2_h}, {frames}f, win={win_p2 or 'off'}, d=0.35)",
                    56,
                    99,
                )
                if rc2 == -999:
                    with self.lock:
                        self.state = "aborted"
                        self.phase = "已中止"
                        self.finished_at = time.time()
                    return
                if rc2 != 0 or not p2_path.exists():
                    hint = self._last_error_line()
                    raise RuntimeError(f"Pass 2 二采失败 (exit={rc2})" + (f": {hint}" if hint else ""))

                dur2 = round(time.time() - t2, 1)
                tot = round(time.time() - t0, 1)
                self._write_sidecar(
                    p2_path,
                    f"WebUI 二采最终成片（{p2_w}x{p2_h}, {frames}f, win={win_p2 or 'off'}, 4步 d=0.35, {sampler} + {vae_dec} VAE, Pass2={dur2}s / Total={tot}s）",
                    [
                        f"Checkpoint: {ckpt}",
                        "Text Encoder: qwen3vl_32b_minimax_h3_int8_convrot.safetensors (embed_tokens=BF16)",
                        f"Quant: dit={dit_quant}, vae-video-dec={vae_dec}, vae-video-enc={vae_enc}",
                        f"Spark: {spark} | VRAM Budget: {vram_budget}",
                        f"Canvas: {p1_up.name}",
                        f"LoRAs: {', '.join(lora_p2_descs) if lora_p2_descs else 'none'}",
                        f"Sampler: {sampler} | CFG: {cfg_scale} | Shift: {shift} | Steps: 4 (beta4, denoise=0.35)",
                        f"Knots: {p2_knots}",
                        f"Size: {p2_w}x{p2_h} | Frames: {frames} | Window Frames: {win_p2 or 'off'} | Audio: {audio_mode} | Seed: {seed}",
                        f"Refs: {', '.join(ref_desc_list) if ref_desc_list else 'none'}",
                        f"Elapsed: Pass1={dur1}s, Pass2={dur2}s, Total={tot}s",
                    ],
                    prompt_text,
                )
                rel2 = str(p2_path.relative_to(OUTPUT_DIR)).replace("\\", "/")
                with self.lock:
                    self.outputs.append({"label": "Pass 2 最终成片 ⭐", "rel": rel2, "url": "/media/output/" + urllib.parse.quote(rel2)})

            final_mp4 = p2_path if two_pass else p1_path
            if (not is_still) and abs(output_fps - 24.0) > 0.01 and final_mp4.exists():
                fps_tag = f"{int(output_fps)}" if float(output_fps).is_integer() else f"{output_fps:g}"
                fps_out = final_mp4.with_name(f"{final_mp4.stem}_{fps_tag}fps.mp4")
                if fps_mode == "interpolate":
                    vf = f"minterpolate=fps={output_fps:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
                    cmd_fps = [
                        str(FFMPEG_EXE), "-y", "-loglevel", "error",
                        "-i", str(final_mp4),
                        "-vf", vf,
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-c:a", "copy", str(fps_out),
                    ]
                    fps_label = f"光流补帧 {fps_tag}fps"
                elif fps_mode == "retime":
                    ratio = 24.0 / output_fps
                    vf = f"setpts={ratio:.6f}*PTS"
                    cmd_fps = [
                        str(FFMPEG_EXE), "-y", "-loglevel", "error",
                        "-i", str(final_mp4),
                        "-vf", vf, "-r", f"{output_fps:g}",
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-an", str(fps_out),
                    ]
                    fps_label = f"变速重封 {fps_tag}fps"
                else:
                    cmd_fps = [
                        str(FFMPEG_EXE), "-y", "-loglevel", "error",
                        "-i", str(final_mp4),
                        "-vf", f"fps={output_fps:g}",
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-c:a", "copy", str(fps_out),
                    ]
                    fps_label = f"帧率转换 {fps_tag}fps"

                rc_fps = self._run_subprocess(cmd_fps, env, f"后处理: {fps_label}", 96, 99)
                if rc_fps == -999:
                    with self.lock:
                        self.state = "aborted"
                        self.phase = "已中止"
                        self.finished_at = time.time()
                    return
                if rc_fps != 0 or not fps_out.exists():
                    raise RuntimeError(f"帧率后处理失败 (exit={rc_fps})")

                self._write_sidecar(
                    fps_out,
                    f"WebUI {fps_label} 导出成片（源: {final_mp4.name}）",
                    [
                        f"Source: {final_mp4.name}",
                        f"Output FPS: {fps_tag} ({fps_mode})",
                        f"Original Frames (24fps): {frames}",
                    ],
                    prompt_text,
                )
                rel_fps = str(fps_out.relative_to(OUTPUT_DIR)).replace("\\", "/")
                with self.lock:
                    self.outputs.append({"label": f"{fps_label} 导出 ⭐", "rel": rel_fps, "url": "/media/output/" + urllib.parse.quote(rel_fps)})

            self._log("✅ 全部渲染任务已完成！")
            with self.lock:
                self.state = "done"
                self.phase = "渲染完成"
                self.progress = 100
                self.finished_at = time.time()

        except Exception as e:
            self._log(f"❌ 任务出错: {e}")
            with self.lock:
                self.state = "error"
                self.phase = "失败"
                self.error = str(e)
                self.finished_at = time.time()


    def _last_error_line(self) -> str:
        with self.lock:
            for line in reversed(self.logs[-40:]):
                low = line.lower()
                if any(k in low for k in ("tela:", "error", "failed", "no such file", "out of memory", "refuse", "multiple of")):
                    return line
        return ""


MANAGER = RenderManager()


class FavoritesStore:
    """Persistent favorites library (image / video / audio).
    Disk filenames are strictly pure ASCII; `label` is frontend display name only."""

    def __init__(self):
        self.lock = threading.Lock()
        self._ensure_initialized()

    def _read_raw(self) -> list:
        if not FAVORITES_JSON.exists():
            return []
        try:
            data = json.loads(FAVORITES_JSON.read_text(encoding="utf-8"))
            return data.get("items", []) if isinstance(data, dict) else []
        except Exception:
            return []

    def _write_raw(self, items: list):
        FAVORITES_JSON.write_text(
            json.dumps({"items": items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _ensure_initialized(self):
        with self.lock:
            if FAVORITES_JSON.exists():
                return
            items = []
            # Seed existing cached portrait refs on first run
            if CACHE_DIR.exists():
                for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                    for p in sorted(CACHE_DIR.glob(ext)):
                        fid = f"fav_{uuid.uuid4().hex[:10]}"
                        ascii_name = f"fav_img_{fid}{p.suffix.lower()}"
                        dst = FAVORITES_DIR / ascii_name
                        try:
                            shutil.copy2(p, dst)
                            meta = probe_media(dst, "image")
                            items.append({
                                "id": fid,
                                "kind": "image",
                                "label": p.stem,
                                "filename": ascii_name,
                                "path": str(dst),
                                "created_at": time.time(),
                                "meta": meta,
                            })
                        except Exception:
                            pass
            self._write_raw(items)

    def _format_item(self, it: dict) -> dict:
        meta = dict(it.get("meta") or {})
        fname = it.get("filename") or Path(it.get("path", "")).name
        p = FAVORITES_DIR / fname
        if p.exists() and not meta:
            meta = probe_media(p, it.get("kind", "image"))
        return {
            "id": it["id"],
            "kind": it["kind"],
            "label": it["label"],
            "filename": fname,
            "path": str(p),
            "url": "/media/favorites/" + urllib.parse.quote(fname),
            "created_at": it.get("created_at", 0),
            "width": meta.get("width", 0),
            "height": meta.get("height", 0),
            "max_spec": meta.get("max_spec", ""),
            "duration": meta.get("duration", 0),
            "fps": meta.get("fps", 0),
            "frames": meta.get("frames", 0),
            "has_audio": meta.get("has_audio", False),
            "sample_rate": meta.get("sample_rate", 0),
            "channels": meta.get("channels", 0),
            "size_bytes": p.stat().st_size if p.exists() else meta.get("size_bytes", 0),
        }

    def list_all(self) -> list:
        with self.lock:
            items = self._read_raw()
            alive = [it for it in items if (FAVORITES_DIR / it.get("filename", "")).exists()]
            if len(alive) != len(items):
                self._write_raw(alive)
            alive.sort(key=lambda x: x.get("created_at", 0), reverse=True)
            return [self._format_item(it) for it in alive]

    def _store_dest(self, kind: str, orig_ext: str) -> tuple:
        fid = f"fav_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        ext = (orig_ext or "").lower()
        if kind == "image":
            valid = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
            out_ext = ext if ext in valid else ".tmpimg"
            prefix = "fav_img"
        elif kind == "video":
            valid = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
            out_ext = ext if ext in valid else ".mp4"
            prefix = "fav_vid"
        else:
            valid = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
            out_ext = ext if ext in valid else ".wav"
            prefix = "fav_aud"
        return fid, FAVORITES_DIR / f"{prefix}_{fid}{out_ext}"

    def add_from_file(self, src_path: Path, kind: str, label: str) -> dict:
        fid, dst = self._store_dest(kind, src_path.suffix)
        if kind == "image" and dst.suffix.lower() == ".tmpimg":
            jpg_dst = dst.with_suffix(".jpg")
            with Image.open(src_path) as im:
                im.convert("RGB").save(jpg_dst, format="JPEG", quality=95)
            dst = jpg_dst
        else:
            shutil.copy2(src_path, dst)
        return self._register_file(fid, dst, kind, label)

    def add_from_stream(self, rfile, clen: int, kind: str, orig_name: str, label: str) -> dict:
        fid, dst = self._store_dest(kind, Path(orig_name).suffix)
        with open(dst, "wb") as f:
            rem = clen
            while rem > 0:
                chunk = rfile.read(min(262144, rem))
                if not chunk:
                    break
                f.write(chunk)
                rem -= len(chunk)
        if kind == "image" and dst.suffix.lower() == ".tmpimg":
            jpg_dst = dst.with_suffix(".jpg")
            with Image.open(dst) as im:
                im.convert("RGB").save(jpg_dst, format="JPEG", quality=95)
            dst.unlink(missing_ok=True)
            dst = jpg_dst
        clean_label = (label or "").strip() or Path(orig_name).stem or fid
        return self._register_file(fid, dst, kind, clean_label)

    def _register_file(self, fid: str, dst: Path, kind: str, label: str) -> dict:
        meta = probe_media(dst, kind)
        rec = {
            "id": fid,
            "kind": kind,
            "label": (label or "").strip() or dst.stem,
            "filename": dst.name,
            "path": str(dst),
            "created_at": time.time(),
            "meta": meta,
        }
        with self.lock:
            items = self._read_raw()
            items.insert(0, rec)
            self._write_raw(items)
        return self._format_item(rec)

    def rename(self, fid: str, new_label: str) -> dict:
        lbl = (new_label or "").strip()
        if not lbl:
            raise ValueError("名称不能为空")
        with self.lock:
            items = self._read_raw()
            for it in items:
                if it.get("id") == fid:
                    # ONLY update display label in JSON; disk ASCII filename stays untouched!
                    it["label"] = lbl
                    self._write_raw(items)
                    return self._format_item(it)
        raise KeyError("未找到该常用素材")

    def delete(self, fid: str) -> bool:
        with self.lock:
            items = self._read_raw()
            kept = []
            removed = None
            for it in items:
                if it.get("id") == fid:
                    removed = it
                else:
                    kept.append(it)
            if not removed:
                return False
            self._write_raw(kept)
        fname = removed.get("filename") or ""
        if fname:
            fp = (FAVORITES_DIR / fname).resolve()
            if str(fp).lower().startswith(str(FAVORITES_DIR.resolve()).lower()) and fp.exists():
                fp.unlink(missing_ok=True)
        return True


FAVORITES = FavoritesStore()


def load_prompt_presets() -> list:
    if not PROMPTS_JSON.exists():
        return []
    try:
        return json.loads(PROMPTS_JSON.read_text(encoding="utf-8")).get("items", [])
    except Exception:
        return []


def save_prompt_presets(items: list):
    PROMPTS_JSON.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=2), encoding="utf-8")


class TelaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Quiet console logging except errors
        pass

    def _send_json(self, obj: dict, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file_range(self, file_path: Path):
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404, "File not found")
            return
        file_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ext = file_path.suffix.lower()
            ctype = {
                ".mp4": "video/mp4",
                ".webm": "video/webm",
                ".mov": "video/quicktime",
                ".mkv": "video/x-matroska",
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".flac": "audio/flac",
                ".m4a": "audio/mp4",
                ".ogg": "audio/ogg",
                ".webp": "image/webp",
            }.get(ext, "application/octet-stream")

        range_header = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = 200
        if range_header and range_header.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), file_size - 1)
                if start <= end < file_size:
                    status = 206

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        try:
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _safe_resolve(self, root: Path, rel: str) -> Path:
        decoded = urllib.parse.unquote(rel).lstrip("/\\")
        target = (root / decoded).resolve()
        root_resolved = root.resolve()
        if not str(target).lower().startswith(str(root_resolved).lower()):
            raise PermissionError("Path traversal denied")
        return target

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_file = WEBUI_DIR / "index.html"
            if not index_file.exists():
                self.send_error(404, "index.html missing")
                return
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/bootstrap":
            data = list_models()
            data["gpu"] = get_gpu_telemetry()
            self._send_json(data)
            return

        if path == "/api/gpu":
            self._send_json(get_gpu_telemetry())
            return

        if path == "/api/gallery":
            self._send_json({"items": list_gallery()})
            return

        if path == "/api/favorites":
            self._send_json({"ok": True, "items": FAVORITES.list_all()})
            return

        if path == "/api/prompts":
            self._send_json({"ok": True, "items": load_prompt_presets()})
            return

        if path == "/api/sidecar":
            rel = (qs.get("path") or [""])[0]
            try:
                media = self._safe_resolve(OUTPUT_DIR, rel)
                txt = media.with_suffix(".txt")
                if not txt.exists():
                    self._send_json({"ok": False, "text": "", "prompt": ""})
                    return
                content = txt.read_text(encoding="utf-8-sig", errors="replace")
                prompt_part = ""
                marker = "================ 提示词 (Prompt) ================"
                if marker in content:
                    prompt_part = content.split(marker, 1)[1].strip()
                self._send_json({"ok": True, "text": content, "prompt": prompt_part})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
            return

        if path == "/api/status":
            since = int((qs.get("since") or ["0"])[0])
            self._send_json(MANAGER.get_status(since=since))
            return

        if path.startswith("/media/upload/"):
            try:
                fp = self._safe_resolve(UPLOADS_DIR, path[len("/media/upload/"):])
                self._serve_file_range(fp)
            except Exception:
                self.send_error(403)
            return

        if path.startswith("/media/favorites/"):
            try:
                fp = self._safe_resolve(FAVORITES_DIR, path[len("/media/favorites/"):])
                self._serve_file_range(fp)
            except Exception:
                self.send_error(403)
            return

        if path.startswith("/media/cache/"):
            try:
                fp = self._safe_resolve(CACHE_DIR, path[len("/media/cache/"):])
                self._serve_file_range(fp)
            except Exception:
                self.send_error(403)
            return

        if path.startswith("/media/output/"):
            try:
                fp = self._safe_resolve(OUTPUT_DIR, path[len("/media/output/"):])
                self._serve_file_range(fp)
            except Exception:
                self.send_error(403)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/favorites/upload":
            kind = (qs.get("kind") or ["image"])[0]
            if kind not in ("image", "video", "audio"):
                self._send_json({"ok": False, "error": "kind 必须为 image/video/audio"}, 400)
                return
            orig_name = (qs.get("name") or ["upload.bin"])[0]
            label = (qs.get("label") or [""])[0]
            clen = int(self.headers.get("Content-Length") or "0")
            if clen <= 0:
                self._send_json({"ok": False, "error": "空文件"}, 400)
                return
            try:
                item = FAVORITES.add_from_stream(self.rfile, clen, kind, orig_name, label)
                self._send_json({"ok": True, "item": item})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        if path == "/api/upload":
            kind = (qs.get("kind") or ["image"])[0]
            orig_name = (qs.get("name") or ["upload.bin"])[0]
            orig_ext = Path(orig_name).suffix.lower()
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            prefix = {"image": "img", "first_frame": "ff", "last_frame": "lf", "video": "vid", "audio": "aud"}.get(kind, "ref")
            if kind in ("image", "first_frame", "last_frame"):
                valid_img_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
                raw_ext = orig_ext if orig_ext in valid_img_ext else ".tmpimg"
                dest = UPLOADS_DIR / f"{prefix}_{ts}{raw_ext}"
            elif kind == "video":
                valid_vid_ext = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
                raw_ext = orig_ext if orig_ext in valid_vid_ext else ".mp4"
                dest = UPLOADS_DIR / f"{prefix}_{ts}{raw_ext}"
            elif kind == "audio":
                valid_aud_ext = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
                raw_ext = orig_ext if orig_ext in valid_aud_ext else ".wav"
                dest = UPLOADS_DIR / f"{prefix}_{ts}{raw_ext}"
            else:
                dest = UPLOADS_DIR / f"{prefix}_{ts}{orig_ext or '.bin'}"
            clen = int(self.headers.get("Content-Length") or "0")
            if clen <= 0:
                self._send_json({"ok": False, "error": "空文件"}, 400)
                return
            try:
                with open(dest, "wb") as f:
                    rem = clen
                    while rem > 0:
                        chunk = self.rfile.read(min(262144, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                # Convert .jfif / exotic image formats to .jpg so tela.exe always accepts them
                if kind in ("image", "first_frame", "last_frame") and dest.suffix.lower() == ".tmpimg":
                    jpg_dest = UPLOADS_DIR / f"{prefix}_{ts}.jpg"
                    with Image.open(dest) as im:
                        im.convert("RGB").save(jpg_dest, format="JPEG", quality=95)
                    dest.unlink(missing_ok=True)
                    dest = jpg_dest
                info = probe_media(dest, kind)
                info["ok"] = True
                info["orig_name"] = orig_name
                info["url"] = "/media/upload/" + urllib.parse.quote(dest.name)
                self._send_json(info)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        clen = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            body = {}

        if path == "/api/render":
            res = MANAGER.start_job(body)
            self._send_json(res, 200 if res.get("ok") else 409)
            return

        if path == "/api/stop":
            self._send_json(MANAGER.stop())
            return

        if path == "/api/favorites/add":
            try:
                src_path = Path(str(body.get("path") or "")).resolve()
                allowed_roots = [UPLOADS_DIR.resolve(), FAVORITES_DIR.resolve(), CACHE_DIR.resolve(), OUTPUT_DIR.resolve()]
                if not any(str(src_path).lower().startswith(str(r).lower()) for r in allowed_roots) or not src_path.exists():
                    self._send_json({"ok": False, "error": "源文件不存在"}, 400)
                    return
                kind = str(body.get("kind") or "image").strip()
                if kind not in ("image", "video", "audio"):
                    self._send_json({"ok": False, "error": "不支持的素材类型"}, 400)
                    return
                label = str(body.get("label") or src_path.stem).strip()
                item = FAVORITES.add_from_file(src_path, kind, label)
                self._send_json({"ok": True, "item": item})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        if path == "/api/favorites/rename":
            try:
                item = FAVORITES.rename(str(body.get("id") or ""), str(body.get("label") or ""))
                self._send_json({"ok": True, "item": item})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
            return

        if path == "/api/favorites/delete":
            try:
                ok = FAVORITES.delete(str(body.get("id") or ""))
                self._send_json({"ok": ok})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
            return

        if path == "/api/prompts/save":
            try:
                name = str(body.get("name") or "").strip()
                text = str(body.get("text") or "").strip()
                if not name or not text:
                    raise ValueError("名称和提示词不能为空")
                items = load_prompt_presets()
                pid = str(body.get("id") or f"p_{uuid.uuid4().hex[:8]}")
                items = [x for x in items if x.get("id") != pid]
                items.insert(0, {"id": pid, "name": name, "text": text, "updated_at": time.time()})
                save_prompt_presets(items)
                self._send_json({"ok": True, "items": items})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
            return

        if path == "/api/prompts/delete":
            try:
                pid = str(body.get("id") or "")
                items = [x for x in load_prompt_presets() if x.get("id") != pid]
                save_prompt_presets(items)
                self._send_json({"ok": True, "items": items})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
            return

        if path == "/api/trim_media":
            try:
                src_path = Path(str(body.get("path") or "")).resolve()
                allowed_roots = [UPLOADS_DIR.resolve(), FAVORITES_DIR.resolve(), OUTPUT_DIR.resolve()]
                if not any(str(src_path).lower().startswith(str(r).lower()) for r in allowed_roots) or not src_path.exists():
                    self._send_json({"ok": False, "error": "源文件不存在或路径不允许"}, 400)
                    return

                kind = str(body.get("kind") or "video").strip()
                start_s = max(0.0, float(body.get("start_s") or 0.0))
                end_raw = body.get("end_s")
                end_s = float(end_raw) if (end_raw is not None and str(end_raw).strip() != "") else 0.0
                dur_s = (end_s - start_s) if end_s > start_s else 0.0
                target_fps = float(body.get("target_fps") or 0.0)

                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                if kind == "audio":
                    dest = UPLOADS_DIR / f"aud_{ts}_trim.wav"
                    cmd = [str(FFMPEG_EXE), "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(src_path)]
                    if dur_s > 0.05:
                        cmd += ["-t", f"{dur_s:.3f}"]
                    cmd += ["-vn", "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2", str(dest)]
                else:
                    fps_suffix = f"_{int(target_fps)}fps" if target_fps > 0 and float(target_fps).is_integer() else (f"_{target_fps:g}fps" if target_fps > 0 else "")
                    dest = UPLOADS_DIR / f"vid_{ts}_trim{fps_suffix}.mp4"
                    cmd = [str(FFMPEG_EXE), "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(src_path)]
                    if dur_s > 0.05:
                        cmd += ["-t", f"{dur_s:.3f}"]
                    if target_fps > 0:
                        cmd += ["-vf", f"fps={target_fps:g}"]
                    cmd += ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)]

                res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if res.returncode != 0 or not dest.exists():
                    raise RuntimeError(res.stderr.strip() or f"ffmpeg exit={res.returncode}")

                info = probe_media(dest, kind)
                info["ok"] = True
                info["orig_name"] = dest.name
                info["url"] = "/media/upload/" + urllib.parse.quote(dest.name)
                info["trimmed"] = True
                self._send_json(info)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        self.send_error(404)


def main():
    port = int(os.environ.get("TELA_WEBUI_PORT", "7860"))
    host = os.environ.get("TELA_WEBUI_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), TelaHandler)
    print(f"=======================================================", flush=True)
    print(f"  Tela MiniMax-H3 Studio WebUI 已启动", flush=True)
    print(f"  访问地址: http://{host}:{port}", flush=True)
    print(f"  引擎路径: {TELA_EXE}", flush=True)
    print(f"  输出目录: {OUTPUT_DIR}", flush=True)
    print(f"=======================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭 Tela WebUI...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
