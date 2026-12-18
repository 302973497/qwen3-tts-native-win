#!/usr/bin/env python3
"""OpenAI-compatible Qwen3-TTS VoiceDesign server with native Windows acceleration.

Backend: faster-qwen3-tts (CUDA Graph) + qwen3-tts-triton (Triton kernels).
The code path is intended for Windows 11 with an NVIDIA GPU and a CUDA 12.8
PyTorch build.  It also works on Linux if the same packages are installed,
but the native-Windows setup is what this repository documents.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import torch

__version__ = "0.6.0"

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE, "models", "Qwen3-TTS-12Hz-1.7B-VoiceDesign")
DEFAULT_VOICES = os.path.join(BASE, "voices.json")
UI_FILE = os.path.join(BASE, "ui.html")
SETTINGS_FILE = os.path.join(BASE, "settings.json")
ENGINE_NAME = "faster-qwen3-tts + qwen3-tts-triton (CUDA Graph + Triton)"

# The same low-temperature defaults used for the Windows benchmarks.
# The sub-talker (code predictor) values are baked into the CUDA graph at
# startup; the main talker values can still be overridden per request.
DEFAULT_GEN_KWARGS = {
    "do_sample": True,
    "temperature": 0.65,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "max_new_tokens": 2048,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.65,
    "subtalker_top_p": 0.9,
    "subtalker_top_k": 50,
}
MAIN_GEN_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "do_sample",
    "max_new_tokens",
)
BOOL_KEYS = {"do_sample"}
INT_KEYS = {"top_k", "max_new_tokens", "subtalker_top_k"}
FLOAT_KEYS = {
    "temperature",
    "top_p",
    "repetition_penalty",
    "subtalker_top_p",
    "subtalker_temperature",
}


def extra_generation_args(req: dict) -> dict:
    """Read optional model controls from the request body.

    LunaTranslator's TTS "Other params" (其他参数) are merged into the request
    JSON by the "OpenAI-compatible TTS" client.  Only the main talker controls
    are applied to CUDA-graph-backed generation; sub-talker values are read
    from DEFAULT_GEN_KWARGS when the predictor graph is captured.
    """
    out = dict(DEFAULT_GEN_KWARGS)
    for key in BOOL_KEYS | INT_KEYS | FLOAT_KEYS:
        if key not in req or req[key] is None:
            continue
        value = req[key]
        try:
            if key in BOOL_KEYS:
                if isinstance(value, str):
                    out[key] = value.strip().lower() in ("1", "true", "yes", "on")
                else:
                    out[key] = bool(value)
            elif key in INT_KEYS:
                out[key] = int(float(value))
            else:
                out[key] = float(value)
        except (TypeError, ValueError):
            raise ValueError("invalid %s: %r" % (key, value))
    return out


def wav_stream_header(sample_rate: int, channels: int = 1, bits: int = 16) -> bytes:
    """WAV header for an open-ended PCM stream (data size unknown)."""
    data_size = 0x7FFFFFF0
    block_align = channels * bits // 8
    return (
        b"RIFF"
        + struct.pack("<I", data_size + 36)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, sample_rate * block_align, block_align, bits)
        + b"data"
        + struct.pack("<I", data_size)
    )


class LunaRunningError(RuntimeError):
    def __init__(self, processes):
        self.processes = processes
        names = ", ".join(str(p.get("name") or p.get("pid")) for p in processes)
        super().__init__("LunaTranslator is running (%s); close it before applying configuration" % names)


def find_luna_processes():
    """Return running LunaTranslator processes, if any."""
    processes = []
    try:
        import psutil

        for proc in psutil.process_iter(["pid", "name", "exe"]):
            info = proc.info
            name = info.get("name") or ""
            if "lunatranslator" in name.lower():
                processes.append(
                    {"pid": info.get("pid"), "name": name, "exe": info.get("exe")}
                )
        return processes
    except Exception:
        pass
    try:
        import csv
        import io
        import subprocess

        output = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"], text=True, errors="ignore", timeout=10
        )
        for row in csv.reader(io.StringIO(output)):
            if row and "lunatranslator" in row[0].lower():
                processes.append(
                    {
                        "pid": int(row[1]) if row[1].isdigit() else row[1],
                        "name": row[0],
                        "exe": None,
                    }
                )
    except Exception:
        pass
    return processes


def resolve_luna_config(path: str) -> str:
    raw = (path or "").strip().strip('"')
    if not raw:
        raise ValueError("LunaTranslator directory path is empty")
    resolved = os.path.abspath(os.path.expandvars(os.path.expanduser(raw)))
    if os.path.isdir(resolved):
        candidates = [
            os.path.join(resolved, "userconfig", "config.json"),
            os.path.join(resolved, "config.json"),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                resolved = candidate
                break
        else:
            raise ValueError("config.json not found under %s" % resolved)
    if os.path.basename(resolved).lower() != "config.json":
        raise ValueError("expected a LunaTranslator directory or userconfig/config.json")
    if not os.path.isfile(resolved):
        raise ValueError("config.json not found: %s" % resolved)
    return resolved


def load_luna_config(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError("config.json is not valid JSON: %s" % e)
    if not isinstance(data, dict):
        raise ValueError("config.json root must be a JSON object")
    return data


def summarize_luna_config(data: dict) -> dict:
    reader = data.get("reader") if isinstance(data.get("reader"), dict) else {}
    engine = reader.get("chatgpttts") if isinstance(reader.get("chatgpttts"), dict) else {}
    args = engine.get("args") if isinstance(engine.get("args"), dict) else {}
    ttscommon = data.get("ttscommon") if isinstance(data.get("ttscommon"), dict) else {}
    enabled = [
        name
        for name, cfg in reader.items()
        if isinstance(cfg, dict) and cfg.get("use")
    ]
    voice_list = args.get("voice_list")
    return {
        "enabled_engines": enabled,
        "chatgpttts_enabled": bool(engine.get("use")),
        "api_url": args.get("API接口地址"),
        "model": args.get("model"),
        "voice": engine.get("voice"),
        "voice_list_count": len(voice_list) if isinstance(voice_list, list) else 0,
        "rate": ttscommon.get("rate"),
        "read_trans": bool(data.get("read_trans")),
        "read_raw": bool(data.get("read_raw")),
        "autoread": bool(data.get("autoread")),
    }


class TritonBackend:
    def __init__(self, model_dir: str, device: str, dtype_name: str, voices_path: str):
        self.model_dir = model_dir
        self.voices_path = voices_path
        self.device = device
        self.dtype_name = dtype_name
        self.lock = threading.Lock()
        self.voices_lock = threading.Lock()
        self.luna_lock = threading.Lock()
        self.settings_lock = threading.Lock()
        self.model = None
        self.runner = None
        self.api_base = "http://127.0.0.1:18010/v1"
        self.streaming_default = True
        self.stream_chunk_size = 4

    def load(self) -> None:
        from qwen3_tts_triton import TritonFasterRunner

        dtype_map = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
        print("Loading optimized Qwen3-TTS (Triton + CUDA Graph):", self.model_dir, flush=True)
        t0 = time.time()
        self.runner = TritonFasterRunner(
            device=self.device,
            model_id=self.model_dir,
            dtype=dtype_map[self.dtype_name],
        )
        self.runner.load_model()

        # The official low-temperature profile also lowered the code
        # predictor's sampling temperature/top-p.  In the CUDA-graph path
        # those values are fixed when the predictor graph is captured.
        try:
            predictor_graph = self.runner.model.predictor_graph
            predictor_graph.do_sample = bool(DEFAULT_GEN_KWARGS["subtalker_dosample"])
            predictor_graph.temperature = float(DEFAULT_GEN_KWARGS["subtalker_temperature"])
            predictor_graph.top_p = float(DEFAULT_GEN_KWARGS["subtalker_top_p"])
            predictor_graph.top_k = int(DEFAULT_GEN_KWARGS["subtalker_top_k"])
            print(
                "Predictor sampling: do_sample=%s temperature=%s top_p=%s top_k=%s"
                % (
                    predictor_graph.do_sample,
                    predictor_graph.temperature,
                    predictor_graph.top_p,
                    predictor_graph.top_k,
                ),
                flush=True,
            )
        except AttributeError:
            print("Warning: predictor_graph not found; using faster-qwen3-tts defaults", flush=True)

        self.model = self.runner.model
        print("Model loaded in %.1fs on %s" % (time.time() - t0, self.device), flush=True)

        # First generation compiles Triton kernels and captures CUDA graphs.
        # Do that now so the first real request is already fast.
        try:
            data = self.profiles()
            voices = data.get("voices") or {}
            default_voice = data.get("default_voice") or next(iter(voices), "")
            instruct = (voices.get(default_voice) or {}).get("instruct", "")
            language = data.get("language") or "Chinese"
            t0 = time.time()
            self.model.generate_voice_design(
                text="你好。",
                instruct=instruct,
                language=language,
                temperature=float(DEFAULT_GEN_KWARGS["temperature"]),
                top_p=float(DEFAULT_GEN_KWARGS["top_p"]),
                top_k=int(DEFAULT_GEN_KWARGS["top_k"]),
                repetition_penalty=float(DEFAULT_GEN_KWARGS["repetition_penalty"]),
                do_sample=bool(DEFAULT_GEN_KWARGS["do_sample"]),
                max_new_tokens=64,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print("Warm-up (Triton compile + CUDA graph capture) took %.1fs" % (time.time() - t0), flush=True)
        except Exception:
            traceback.print_exc()
            print("Warning: warm-up failed; the first real request may be slow", flush=True)

    def profiles(self) -> dict:
        with open(self.voices_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_profiles(self, data: dict) -> None:
        tmp = self.voices_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, self.voices_path)

    def upsert_voice(self, name: str, instruct: str, set_default: bool = False, original_name: str | None = None) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValueError("voice name is empty")
        if len(name) > 64:
            raise ValueError("voice name is too long (max 64 characters)")
        if "|" in name or "\r" in name or "\n" in name:
            raise ValueError("voice name cannot contain '|' or newlines")
        if not isinstance(instruct, str) or not instruct.strip():
            raise ValueError("instruct is empty")
        instruct = instruct.strip()
        original_name = (original_name or "").strip()
        if original_name == name:
            original_name = ""
        with self.voices_lock:
            data = self.profiles()
            voices = data.setdefault("voices", {})
            if original_name:
                if original_name not in voices:
                    raise ValueError("original voice %r not found" % original_name)
                if name in voices:
                    raise ValueError("voice %r already exists" % name)
                renamed = {}
                for key, value in voices.items():
                    if key == original_name:
                        entry = dict(value) if isinstance(value, dict) else {}
                        entry["instruct"] = instruct
                        renamed[name] = entry
                    else:
                        renamed[key] = value
                data["voices"] = renamed
                if data.get("default_voice") == original_name:
                    data["default_voice"] = name
                aliases = data.get("aliases") or {}
                if aliases:
                    data["aliases"] = {
                        k: (name if v == original_name else v) for k, v in aliases.items()
                    }
            else:
                entry = voices.get(name)
                if not isinstance(entry, dict):
                    entry = {}
                entry["instruct"] = instruct
                voices[name] = entry
            if set_default or not data.get("default_voice"):
                data["default_voice"] = name
            self._save_profiles(data)
            return data

    def delete_voice(self, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValueError("voice name is empty")
        with self.voices_lock:
            data = self.profiles()
            voices = data.get("voices") or {}
            if name not in voices:
                raise ValueError("unknown voice %r" % name)
            if len(voices) <= 1:
                raise ValueError("cannot delete the last voice")
            del voices[name]
            if data.get("default_voice") == name:
                data["default_voice"] = next(iter(voices))
            aliases = data.get("aliases") or {}
            if aliases:
                data["aliases"] = {k: v for k, v in aliases.items() if v != name}
            self._save_profiles(data)
            return data

    def _backup_luna_config(self, config_path: str) -> str:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = config_path + ".bak-" + stamp
        index = 1
        while os.path.exists(backup):
            backup = config_path + ".bak-" + stamp + "-%d" % index
            index += 1
        shutil.copy2(config_path, backup)
        return backup

    def load_settings(self) -> dict:
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if isinstance(data.get("streaming"), bool):
                    self.streaming_default = data["streaming"]
                chunk_size = data.get("stream_chunk_size")
                if isinstance(chunk_size, int) and chunk_size > 0:
                    self.stream_chunk_size = max(1, min(64, chunk_size))
        except FileNotFoundError:
            pass
        except Exception:
            traceback.print_exc()
            print("Warning: could not read settings.json; using defaults", flush=True)
        return {
            "streaming": self.streaming_default,
            "stream_chunk_size": self.stream_chunk_size,
        }

    def save_settings(self, streaming=None, stream_chunk_size=None) -> dict:
        with self.settings_lock:
            if streaming is not None:
                self.streaming_default = bool(streaming)
            if stream_chunk_size is not None:
                self.stream_chunk_size = max(1, min(64, int(stream_chunk_size)))
            data = {
                "streaming": self.streaming_default,
                "stream_chunk_size": self.stream_chunk_size,
            }
            tmp = SETTINGS_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, SETTINGS_FILE)
            return data

    def inspect_luna(self, path: str) -> dict:
        config_path = resolve_luna_config(path)
        config = load_luna_config(config_path)
        profiles = self.profiles()
        voices = list((profiles.get("voices") or {}).keys())
        reader = config.get("reader") if isinstance(config.get("reader"), dict) else {}
        engine = reader.get("chatgpttts") if isinstance(reader.get("chatgpttts"), dict) else {}
        current_voice = engine.get("voice")
        if current_voice in voices:
            suggested_voice = current_voice
        elif profiles.get("default_voice") in voices:
            suggested_voice = profiles.get("default_voice")
        else:
            suggested_voice = voices[0] if voices else ""
        processes = find_luna_processes()
        return {
            "config_path": config_path,
            "running": bool(processes),
            "processes": processes,
            "can_apply": not processes,
            "current": summarize_luna_config(config),
            "suggested": {
                "api_url": self.api_base,
                "model": profiles.get("model") or "qwen3-tts",
                "voice": suggested_voice,
                "voice_list": voices,
                "rate": 0,
                "read_trans": True,
                "read_raw": False,
                "autoread": True,
            },
        }

    def configure_luna(self, path: str, voice: str | None = None) -> dict:
        config_path = resolve_luna_config(path)
        processes = find_luna_processes()
        if processes:
            raise LunaRunningError(processes)
        profiles = self.profiles()
        voice_names = list((profiles.get("voices") or {}).keys())
        if not voice_names:
            raise ValueError("voices.json has no voices")
        if voice:
            voice = str(voice).strip()
            if voice not in voice_names:
                raise ValueError("voice %r is not in voices.json" % voice)
        with self.luna_lock:
            config = load_luna_config(config_path)
            reader = config.get("reader")
            if not isinstance(reader, dict):
                raise ValueError("config.json has no 'reader' object")
            engine = reader.get("chatgpttts")
            if not isinstance(engine, dict):
                raise ValueError(
                    "reader.chatgpttts not found in config.json; open Luna's TTS settings once and retry"
                )
            args = engine.get("args")
            if not isinstance(args, dict):
                args = {}
                engine["args"] = args

            if voice:
                chosen_voice = voice
            else:
                existing = engine.get("voice")
                if isinstance(existing, str) and existing in voice_names:
                    chosen_voice = existing
                elif profiles.get("default_voice") in voice_names:
                    chosen_voice = profiles["default_voice"]
                else:
                    chosen_voice = voice_names[0]

            disabled_engines = []
            for name, cfg in reader.items():
                if not isinstance(cfg, dict) or "use" not in cfg:
                    continue
                if name != "chatgpttts" and cfg.get("use"):
                    disabled_engines.append(name)
                cfg["use"] = name == "chatgpttts"

            model = profiles.get("model") or "qwen3-tts"
            engine["use"] = True
            engine["voice"] = chosen_voice
            args["API接口地址"] = self.api_base
            args["SECRET_KEY"] = ""
            args["model"] = model
            cache = args.get("modellistcache")
            if not isinstance(cache, list):
                cache = []
            if model not in cache:
                cache.append(model)
            args["modellistcache"] = cache
            args["voice_list"] = voice_names
            if args.get("customparams") is None:
                args["customparams"] = []

            ttscommon = config.get("ttscommon")
            if not isinstance(ttscommon, dict):
                ttscommon = {}
                config["ttscommon"] = ttscommon
            ttscommon["rate"] = 0
            config["read_trans"] = True
            config["read_raw"] = False
            config["autoread"] = True

            backup = self._backup_luna_config(config_path)
            tmp = config_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, config_path)
            return {
                "config_path": config_path,
                "backup": backup,
                "restart_required": True,
                "applied": {
                    "engine": "chatgpttts",
                    "api_url": self.api_base,
                    "model": model,
                    "voice": chosen_voice,
                    "voice_count": len(voice_names),
                    "rate": 0,
                    "read_trans": True,
                    "read_raw": False,
                    "autoread": True,
                    "disabled_engines": disabled_engines,
                },
            }

    def synthesize(
        self,
        text: str,
        voice: str | None,
        language: str | None = None,
        instruct_override: str | None = None,
        speed: float | None = None,
        gen_kwargs: dict | None = None,
        seed: int | None = None,
    ):
        data = self.profiles()
        default_voice = data.get("default_voice", "")
        aliases = data.get("aliases") or {}
        requested = (voice or default_voice or "").strip()
        requested = aliases.get(requested, requested)
        voices = data.get("voices") or {}
        if requested not in voices:
            raise ValueError(
                "unknown voice %r; available: %s" % (requested, ", ".join(voices.keys()))
            )
        profile = voices[requested]
        instruct = instruct_override or profile.get("instruct") or ""
        language = language or data.get("language") or "Chinese"
        if self.model is None:
            raise RuntimeError("model is not loaded")
        gen_kwargs = gen_kwargs or {}
        if seed is not None:
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                raise ValueError("invalid seed: %r" % (seed,))
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        call_kwargs = {key: gen_kwargs[key] for key in MAIN_GEN_KEYS if key in gen_kwargs}
        with self.lock:
            wavs, sr = self.model.generate_voice_design(
                text=text,
                language=language,
                instruct=instruct,
                **call_kwargs,
            )
        wav = wavs[0]
        try:
            speed_factor = float(speed) if speed is not None else 1.0
        except (TypeError, ValueError):
            speed_factor = 1.0
        speed_factor = max(0.5, min(2.0, speed_factor))
        if abs(speed_factor - 1.0) > 0.01:
            import librosa

            wav = librosa.effects.time_stretch(wav.astype("float32"), rate=speed_factor)
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), sr, len(wav) / sr

    def iter_synthesize(
        self,
        text: str,
        voice: str | None,
        language: str | None = None,
        instruct_override: str | None = None,
        speed: float | None = None,
        gen_kwargs: dict | None = None,
        seed: int | None = None,
        chunk_size: int = 4,
    ):
        """Yield WAV bytes as the model generates audio.

        The first yielded item contains the stream header; subsequent items
        are raw PCM16 data.  ``speed`` adjustments fall back to a complete
        buffered WAV because time-stretching is currently done after
        generation.
        """
        data = self.profiles()
        default_voice = data.get("default_voice", "")
        aliases = data.get("aliases") or {}
        requested = (voice or default_voice or "").strip()
        requested = aliases.get(requested, requested)
        voices = data.get("voices") or {}
        if requested not in voices:
            raise ValueError(
                "unknown voice %r; available: %s" % (requested, ", ".join(voices.keys()))
            )
        profile = voices[requested]
        instruct = instruct_override or profile.get("instruct") or ""
        language = language or data.get("language") or "Chinese"
        if self.model is None:
            raise RuntimeError("model is not loaded")
        gen_kwargs = gen_kwargs or {}
        if seed is not None:
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                raise ValueError("invalid seed: %r" % (seed,))
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        try:
            speed_factor = float(speed) if speed is not None else 1.0
        except (TypeError, ValueError):
            speed_factor = 1.0
        speed_factor = max(0.5, min(2.0, speed_factor))
        if abs(speed_factor - 1.0) > 0.01:
            wav_bytes, _, _ = self.synthesize(
                text=text,
                voice=requested,
                language=language,
                instruct_override=instruct_override,
                speed=speed,
                gen_kwargs=gen_kwargs,
                seed=seed,
            )
            yield wav_bytes
            return

        call_kwargs = {key: gen_kwargs[key] for key in MAIN_GEN_KEYS if key in gen_kwargs}
        with self.lock:
            generator = self.model.generate_voice_design_streaming(
                text=text,
                language=language,
                instruct=instruct,
                chunk_size=max(1, int(chunk_size)),
                **call_kwargs,
            )
            header_written = False
            for audio, sr, _timing in generator:
                samples = np.asarray(audio, dtype=np.float32).reshape(-1)
                pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                if not header_written:
                    yield wav_stream_header(int(sr)) + pcm
                    header_written = True
                else:
                    yield pcm
            if not header_written:
                yield wav_stream_header(24000)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Qwen3TTS-NativeWin/0.6.0"
    backend: TritonBackend | None = None
    streaming_default = False

    def log_message(self, fmt, *args):
        print("[%s] %s" % (time.strftime("%H:%M:%S"), fmt % args), flush=True)

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _send_stream(self, chunks):
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for chunk in chunks:
                if not chunk:
                    continue
                self.wfile.write(("%X\r\n" % len(chunk)).encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except Exception:
            traceback.print_exc()
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:
                pass

    def _route(self):
        path = urlparse(self.path).path
        return path.rstrip("/") or "/"

    def _serve_ui(self):
        try:
            with open(UI_FILE, "r", encoding="utf-8") as f:
                html = f.read()
        except OSError:
            self._json(404, {"error": "ui.html not found"})
            return
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def do_GET(self):
        path = self._route()
        if path in ("/ui", "/ui.html"):
            self._serve_ui()
        elif path == "/" and "text/html" in self.headers.get("Accept", ""):
            self.send_response(302)
            self.send_header("Location", "/ui")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/api/voices":
            self._json(200, self.backend.profiles())
        elif path == "/api/settings":
            self._json(
                200,
                {
                    "streaming": bool(self.backend.streaming_default),
                    "stream_chunk_size": int(self.backend.stream_chunk_size),
                },
            )
        elif path == "/api/luna/inspect":
            try:
                query = parse_qs(urlparse(self.path).query)
                target = (query.get("path") or [""])[0]
                self._json(200, self.backend.inspect_luna(target))
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
        elif path in ("/", "/health", "/v1/health"):
            data = self.backend.profiles()
            voices = data.get("voices", {})
            self._json(
                200,
                {
                    "status": "ok",
                    "service": "qwen3-tts",
                    "engine": ENGINE_NAME,
                    "model": data.get("model", "qwen3-tts"),
                    "loaded": self.backend.model is not None,
                    "voices": list(voices.keys()),
                    "default_voice": data.get("default_voice"),
                    "ui": "/ui",
                    "streaming": bool(self.backend.streaming_default),
                    "stream_chunk_size": int(self.backend.stream_chunk_size),
                },
            )
        elif path in ("/v1/models", "/models"):
            data = self.backend.profiles()
            self._json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": data.get("model", "qwen3-tts"),
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "local",
                        }
                    ],
                },
            )
        elif path in ("/v1/audio/voices", "/audio/voices"):
            data = self.backend.profiles()
            self._json(
                200,
                {
                    "voices": [
                        {"id": k, "instruct": v.get("instruct", "")}
                        for k, v in (data.get("voices") or {}).items()
                    ]
                },
            )
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self._route()
        if path in ("/api/voices", "/admin/voices"):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                req = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
                set_default = req.get("set_default")
                if isinstance(set_default, str):
                    set_default = set_default.strip().lower() in ("1", "true", "yes", "on")
                else:
                    set_default = bool(set_default)
                data = self.backend.upsert_voice(
                    name=req.get("name") or req.get("voice"),
                    instruct=req.get("instruct", ""),
                    set_default=set_default,
                    original_name=req.get("original_name"),
                )
                self._json(200, {"ok": True, "data": data})
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            return
        if path in ("/api/luna/configure", "/api/luna/apply"):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                req = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
                data = self.backend.configure_luna(
                    path=req.get("path", ""),
                    voice=req.get("voice"),
                )
                self._json(200, {"ok": True, **data})
            except LunaRunningError as e:
                self._json(409, {"error": str(e), "processes": e.processes})
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            return
        if path == "/api/settings":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                req = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
                streaming = req.get("streaming")
                if isinstance(streaming, str):
                    streaming = streaming.strip().lower() in ("1", "true", "yes", "on")
                elif streaming is not None:
                    streaming = bool(streaming)
                chunk_size = req.get("stream_chunk_size")
                data = self.backend.save_settings(
                    streaming=streaming,
                    stream_chunk_size=int(chunk_size) if chunk_size is not None else None,
                )
                self._json(200, {"ok": True, **data})
            except (TypeError, ValueError) as e:
                self._json(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            return
        if path not in ("/v1/audio/speech", "/audio/speech"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            req = json.loads(raw.decode("utf-8"))
            text = (req.get("input") or "").strip()
            if not text:
                self._json(400, {"error": "missing 'input' text"})
                return
            voice = req.get("voice")
            t0 = time.time()
            gen_kwargs = extra_generation_args(req)
            stream_mode = bool(self.backend.streaming_default)
            if req.get("stream") is not None:
                value = req.get("stream")
                if isinstance(value, str):
                    stream_mode = value.strip().lower() in ("1", "true", "yes", "on")
                else:
                    stream_mode = bool(value)
            if stream_mode:
                iterator = self.backend.iter_synthesize(
                    text=text,
                    voice=voice,
                    language=req.get("language"),
                    instruct_override=req.get("instruct"),
                    speed=req.get("speed"),
                    gen_kwargs=gen_kwargs,
                    seed=req.get("seed"),
                    chunk_size=int(self.backend.stream_chunk_size),
                )
                # Pull the first chunk before committing to a 200 response so
                # voice/argument errors can still be reported as JSON.
                first_chunk = next(iterator)
                first_latency = time.time() - t0
                print(
                    "[%s] streaming voice=%s first_chunk=%.2fs extra=%s text_len=%d"
                    % (
                        time.strftime("%H:%M:%S"),
                        voice,
                        first_latency,
                        ",".join(sorted(gen_kwargs)) or "-",
                        len(text),
                    ),
                    flush=True,
                )

                def all_chunks():
                    yield first_chunk
                    yield from iterator

                self._send_stream(all_chunks())
                return
            wav_bytes, sr, duration = self.backend.synthesize(
                text=text,
                voice=voice,
                language=req.get("language"),
                instruct_override=req.get("instruct"),
                speed=req.get("speed"),
                gen_kwargs=gen_kwargs,
                seed=req.get("seed"),
            )
            print(
                "[%s] voice=%s speed=%s extra=%s text_len=%d audio=%.2fs time=%.2fs"
                % (
                    time.strftime("%H:%M:%S"),
                    voice,
                    req.get("speed"),
                    ",".join(sorted(gen_kwargs)) or "-",
                    len(text),
                    duration,
                    time.time() - t0,
                ),
                flush=True,
            )
            self._send(200, wav_bytes, "audio/wav")
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})

    def do_DELETE(self):
        path = self._route()
        if path not in ("/api/voices", "/admin/voices"):
            self._json(404, {"error": "not found"})
            return
        try:
            query = parse_qs(urlparse(self.path).query)
            name = (query.get("name") or [""])[0]
            data = self.backend.delete_voice(name)
            self._json(200, {"ok": True, "data": data})
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})


def _print_bind_error(host: str, port: int, exc: OSError) -> None:
    winerror = getattr(exc, "winerror", None)
    detail = "WinError %s" % winerror if winerror else str(exc)
    print("", flush=True)
    print("ERROR: Could not listen on %s:%d (%s)." % (host, port, detail), flush=True)
    print(
        "The port is already in use, or Windows/another application "
        "(Clash, a proxy, or an old TTS instance) has blocked it.",
        flush=True,
    )
    if port < 49152:
        print(
            "If the port is inside Windows' dynamic port range, a proxy such as Clash may have grabbed it.",
            flush=True,
        )
    print("Find the process using it:", flush=True)
    print("    netstat -ano | findstr :%d" % port, flush=True)
    print("Then close that process, or start on another free port, for example:", flush=True)
    print(
        "    .venv\\Scripts\\python.exe server.py --port %d" % (port + 1),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible Qwen3-TTS VoiceDesign server (Triton + CUDA Graph)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18010)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--voices", default=DEFAULT_VOICES)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="force streaming on/off; omitted = use settings.json (default: on)",
    )
    ap.add_argument(
        "--stream-chunk-size",
        type=int,
        default=None,
        help="codec frames per streaming chunk; omitted = use settings.json (default: 4)",
    )
    args = ap.parse_args()

    backend = TritonBackend(args.model, args.device, args.dtype, args.voices)
    backend.api_base = "http://127.0.0.1:%d/v1" % args.port
    backend.load_settings()
    if args.stream is not None:
        backend.streaming_default = bool(args.stream)
    if args.stream_chunk_size is not None:
        backend.stream_chunk_size = max(1, min(64, int(args.stream_chunk_size)))
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        _print_bind_error(args.host, args.port, exc)
        raise SystemExit(1)
    server.daemon_threads = True

    backend.load()

    Handler.backend = backend
    Handler.streaming_default = backend.streaming_default
    print("", flush=True)
    print("Optimized Qwen3-TTS service is running.", flush=True)
    print("  Engine   : %s" % ENGINE_NAME, flush=True)
    print("  Base URL : http://%s:%d" % (args.host, args.port), flush=True)
    print("  Web UI   : http://%s:%d/ui" % (args.host, args.port), flush=True)
    print("  Endpoint : POST /v1/audio/speech", flush=True)
    print(
        "  Streaming: %s (chunk_size=%d; use Web UI to switch, or --stream/--no-stream)"
        % ("on" if backend.streaming_default else "off", backend.stream_chunk_size),
        flush=True,
    )
    print("  Voices   : %s" % ", ".join(backend.profiles().get("voices", {}).keys()), flush=True)
    print("  Health   : GET /health", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
