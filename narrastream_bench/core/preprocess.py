#!/usr/bin/env python
"""数据预处理入口"""
import argparse
from narrastream_bench.utils.preprocessing import prepare_evaluation_data
from narrastream_bench.core.evaluator import load_config, load_path_config
from narrastream_bench.utils.integrity import protocol


def main():
    parser = argparse.ArgumentParser(description='NarraStream-Bench Preprocessing')
    parser.add_argument('--video_dir', required=True, help='视频目录')
    parser.add_argument('--prompts', required=True, help='prompts 文件路径')
    parser.add_argument('--output', required=True, help='输出目录')
    parser.add_argument('--segment_duration', type=int, default=10, help='每段时长(秒)')
    parser.add_argument('--manifest')
    parser.add_argument('--config')
    parser.add_argument('--path-config')
    parser.add_argument('--allow-partial', action='store_true')
    for name in ('vlm', 'mllm', 'planner'):
        parser.add_argument(f'--{name}-model')
    args = parser.parse_args()
    config = load_config(args.config)
    protocol(config, vars(args))
    prepare_evaluation_data(args.video_dir, args.prompts, args.output, args.segment_duration,
                            manifest=args.manifest, allow_partial=args.allow_partial,
                            config=config, paths=load_path_config(args.path_config))


if __name__ == '__main__':
    main()
