"""数据预处理：解析 prompts + 分割视频"""
import os
import json
import re
from pathlib import Path

from narrastream_bench.utils.integrity import digest, fingerprint, signature, validate_samples

from tqdm import tqdm


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif"}


def _natural_sort_key(path):
    """Sort paths like sample_2 before sample_10."""
    name = os.path.basename(path)
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


def _discover_video_files(video_dir):
    files = []
    for entry in os.listdir(video_dir):
        full_path = os.path.join(video_dir, entry)
        if not os.path.isfile(full_path):
            continue
        if os.path.splitext(entry)[1].lower() in VIDEO_EXTENSIONS:
            files.append(full_path)
    return sorted(files, key=_natural_sort_key)


def split_video_to_segments(video_path, output_dir, segment_duration=10):
    """将完整视频按时长分割为多段"""
    import cv2

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened() or segment_duration <= 0:
        raise ValueError(f"Invalid video or duration: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # fallback
    w, h = int(cap.get(3)), int(cap.get(4))
    frames_per_seg = int(fps * segment_duration)
    
    paths, idx = [], 0
    while True:
        frames = []
        for _ in range(frames_per_seg):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        if not frames:
            break
        
        path = os.path.join(output_dir, f"seg_{idx}.mp4")
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not out.isOpened():
            raise OSError(f"Cannot write segment {path}")
        for f in frames:
            out.write(f)
        out.release()
        paths.append(path)
        idx += 1
    
    cap.release()
    return paths


def parse_prompts_file(path):
    """解析 prompts 文件 (jsonl 或 json)"""
    samples = []
    if path.endswith('.jsonl'):
        with open(path) as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
    else:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            samples = data
        else:
            samples = [data]
    return samples


def pair_videos(video_dir, samples, manifest=None, allow_partial=False):
    paths = _discover_video_files(video_dir)
    entries = {}
    if manifest:
        for item in parse_prompts_file(str(manifest)):
            idx = item["sample_id"]
            if type(idx) is not int or not 0 <= idx < len(samples) or idx in entries:
                raise ValueError(f"Invalid or duplicate sample_id: {idx}")
            if item["prompt_hash"] != digest(samples[idx]["prompts"]):
                raise ValueError(f"Prompt mismatch at {idx}")
            path = (Path(video_dir) / item["video_path"]).resolve(strict=True)
            switches = item.get("switch_frames")
            if switches is not None and (
                not isinstance(switches, list) or len(switches) != 5
                or any(type(x) is not int or x <= 0 for x in switches)
                or sorted(set(switches)) != switches
            ):
                raise ValueError(f"Invalid switch_frames at {idx}")
            entries[idx] = (str(path), switches)
    else:
        names = [Path(path).name for path in paths]
        ranked = any(re.match(r"rank\d+-", name, re.I) for name in names)
        indexed = any(name.lower().startswith("sample_") for name in names)
        if not (ranked or indexed) and len(paths) != len(samples):
            raise ValueError("Cannot infer missing natural-order IDs; supply a manifest")
        for pos, (name, path) in enumerate(zip(names, paths)):
            idx = pos
            if ranked or indexed:
                pattern = r"rank\d+-(\d+)-.+\.mp4" if ranked else r"sample_(\d+)\.mp4"
                match = re.fullmatch(pattern, name, re.I)
                if not match:
                    raise ValueError(f"Mixed or ambiguous filenames: {name}")
                idx = int(match[1])
            if idx >= len(samples) or idx in entries:
                raise ValueError(f"Duplicate or unexpected index: {idx}")
            entries[idx] = (str(Path(path).resolve()), None)
    bound = {path for path, _ in entries.values()}
    if len(bound) != len(entries) or (not allow_partial and (
        len(entries) != len(samples) or len(paths) != len(samples)
        or bound != {str(Path(path).resolve()) for path in paths}
    )):
        raise ValueError("Video count or mapping mismatch")
    return entries


def prepare_evaluation_data(video_dir, prompts_file, output_dir, segment_duration=10,
                            *, manifest=None, allow_partial=False, config=None, paths=None):
    samples = parse_prompts_file(str(prompts_file))
    entries = pair_videos(video_dir, samples, manifest, allow_partial)
    config = config or {}
    sources = {i: fingerprint(path) for i, (path, _) in entries.items()}
    key = signature(config, samples, entries, sources, segment_duration, paths, allow_partial)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "eval_data.json"
    marker = output / ".preprocess_signature"
    if marker.exists() and target.exists():
        cached = json.loads(target.read_text())
        try:
            files = validate_samples(cached, allow_partial)
            if marker.read_text() == digest([key, cached, files]):
                print(f"Reusing verified preprocessing: {key}")
                return cached
        except (ValueError, OSError):
            pass

    target.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    data = []
    for idx in tqdm(sorted(entries), desc="Preprocessing"):
        video, switches = entries[idx]
        prompts = samples[idx]["prompts"]
        if not isinstance(prompts, list) or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError(f"Invalid prompts at {idx}")
        segments = split_video_to_segments(video, str(output.resolve() / f"sample_{idx}"), segment_duration)
        if allow_partial:
            count = min(len(prompts), len(segments))
            if not count:
                continue
            prompts, segments = prompts[:count], segments[:count]
        data.append({
            "sample_id": idx, "prompts": prompts, "segment_paths": segments,
            "source_video": video, "source_fingerprint": sources[idx],
            "switch_frames": switches, "expected_count": len(samples),
            "diagnostic": allow_partial, "preprocess_signature": key,
        })
    files = validate_samples(data, allow_partial)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    marker.write_text(digest([key, data, files]))
    print(f"Processed {len(data)}/{len(samples)} samples; diagnostic={allow_partial}, signature={key}")
    return data
