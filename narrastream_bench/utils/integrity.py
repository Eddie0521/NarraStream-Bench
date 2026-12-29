"""Shared input and protocol identity for preprocessing, metric caches and resume."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from narrastream_bench.utils.api_clients import resolve_service_config


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def protocol(config, overrides):
    channels = {}
    for name in ("vlm", "mllm", "planner"):
        model = overrides.get(name + "_model")
        if model:
            config.setdefault("services", {}).setdefault(name, {})["model"] = model
        active = resolve_service_config(config, name)
        url = urlsplit(active.base_url or "")
        endpoint = url._replace(netloc=url.netloc.split("@")[-1], query="", fragment="").geturl()
        channels[name] = {"model": active.model, "endpoint": endpoint}
    return channels


def public_config(config):
    result = json.loads(json.dumps(config))
    for name, service in result.get("services", {}).items():
        service.pop("api_key", None)
        if "base_url" in service:
            service["base_url"] = protocol(config, {}).get(name, {}).get("endpoint")
    return result


def signature(config, *inputs):
    settings = public_config(config)
    settings.pop("_signature", None)
    root = Path(__file__).resolve().parents[1]
    templates = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "utils/mllm_utils.py", "utils/prompt_weight_planner.py",
            "utils/entity_extraction.py", "utils/vlm_score_utils.py",
            "metrics/instruction/entity_grounding.py",
        )
    }
    return digest(["defense-v1", templates, protocol(config, {}), settings, inputs])


def validate_samples(samples, partial):
    if not samples:
        raise ValueError("No samples")
    ids = [s["sample_id"] for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs")
    if not partial and set(ids) != set(range(len(ids))):
        raise ValueError("Non-contiguous sample IDs")
    files = []
    for sample in samples:
        prompts, paths = sample["prompts"], sample["segment_paths"]
        if not isinstance(prompts, list) or not isinstance(paths, list):
            raise ValueError("Expected lists of prompts and segment paths")
        if not partial and (sample.get("expected_count") != len(ids)
                            or sample.get("diagnostic") or len(prompts) != 6 or len(paths) != 6):
            raise ValueError("Expected complete six-segment preprocessing; rerun or use --allow-partial")
        if not paths or len(prompts) != len(paths):
            raise ValueError("Unpaired segments")
        files.extend(fingerprint(path) for path in paths)
        if sample.get("source_video"):
            source = fingerprint(sample["source_video"])
            if sample.get("source_fingerprint", source) != source:
                raise ValueError("Source video changed; rerun preprocessing")
            files.append(source)
    return files
