"""Synthetic CPU regressions. No checkpoints, judge requests or external data."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from narrastream_bench.core.evaluator import NarraStreamBench
from narrastream_bench.metrics.instruction import entity_grounding as eg, vlm_score
from narrastream_bench.metrics.temporal import boundary_smoothness as bs
from narrastream_bench.metrics.temporal import conditional_adjacent as cac
from narrastream_bench.metrics.temporal import conditional_longrange as clc
from narrastream_bench.models.dino_encoder import DINOEncoder
from narrastream_bench.utils import mllm_utils, preprocessing as prep
from narrastream_bench.utils import prompt_weight_planner as planner
from narrastream_bench.utils import vlm_score_utils as vlm
from narrastream_bench.utils.integrity import digest
from narrastream_bench.utils.local_cache import MetricResultCache


class Hardening(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.videos = self.root / "videos"
        self.videos.mkdir()
        self.sample = {"prompts": [f"scene {i}" for i in range(6)]}
        self.source = self.videos / "sample_0.mp4"
        self.prompts = self.root / "scripts.jsonl"
        self.prompts.write_text(json.dumps(self.sample))
        self.output = self.root / "run"
        self.data = str(self.output / "eval_data.json")
        self.bench = NarraStreamBench("cpu", str(self.output))
        self.config = {"aggregation": {"llm_prompt_weighting": {"enabled": False}}}

    def prepare(self, count=6, **options):
        self.source.write_bytes(b"synthetic")
        segments = []
        for i in range(count):
            segment = self.root / f"{i}.mp4"
            segment.write_bytes(b"segment")
            segments.append(str(segment))
        with patch.object(prep, "split_video_to_segments", return_value=segments):
            return prep.prepare_evaluation_data(self.videos, self.prompts, self.output, **options)

    def test_multirank(self):
        for ranks in (2, 4):
            folder = self.root / str(ranks)
            folder.mkdir()
            for i in reversed(range(324)):
                (folder / f"rank{i % ranks}-{i}-clip.mp4").write_text(str(i))
            paths = prep.pair_videos(folder, [self.sample] * 324)
            self.assertEqual([int(Path(paths[i][0]).read_text()) for i in range(324)], list(range(324)))
            (folder / "rank8-0-dup.mp4").touch()
            with self.assertRaises(ValueError):
                prep.pair_videos(folder, [self.sample] * 324)

    def test_shell_cli(self):
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), 2, (32, 32))
        self.assertTrue(writer.isOpened())
        for i in range(120):
            writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
        writer.release()
        manifest = self.root / "map.jsonl"
        manifest.write_text(json.dumps(dict(sample_id=0, video_path=self.source.name,
                                            prompt_hash=digest(self.sample["prompts"]),
                                            switch_frames=[18, 38, 58, 78, 98])))
        wrapper = self.root / "python"
        wrapper.write_text(
            '#!/bin/bash\n'
            'if [[ "$2" == narrastream_bench.core.evaluate ]]; then\n'
            '  shift 2\n'
            """  exec "$TEST_PYTHON" -c 'from narrastream_bench.core.evaluate import main, NarraStreamBench; """
            """NarraStreamBench._compute_metric_scores = lambda *a, **kw: ({0: 1}, "stub"); main()' "$@"\n"""
            'fi\nexec "$TEST_PYTHON" "$@"\n'
        )
        wrapper.chmod(0o700)
        subprocess.run(
            ["bash", "scripts/run_narrastream_bench.sh", "--run-name", "test",
             "--output-root", self.root, "--video-dir", self.videos, "--prompts", self.prompts,
             "--manifest", manifest, "--vlm-model", "v", "--planner-model", "p",
             "--mllm-model", "m", "--device", "cpu", "--metrics", "vtss", "--allow-partial"],
            env=dict(os.environ, PYTHON_BIN=str(wrapper), TEST_PYTHON=sys.executable),
            check=True, cwd=Path(__file__).resolve().parents[1],
        )
        run = self.root / "test"
        sample, = json.loads((run / "processed/eval_data.json").read_text())
        self.assertEqual(len(sample["segment_paths"]), 6)
        self.assertEqual(sample["switch_frames"][0], 18)
        result = json.loads((run / "results/results_latest.json").read_text())
        self.assertTrue(result["aggregated"]["diagnostic"])
        self.assertEqual({v["model"] for v in result["judge_channels"].values()}, {"v", "p", "m"})
        self.assertTrue((run / "results/steps/01_vtss.json").is_file())

    def test_missing_and_partial(self):
        self.source.touch()
        with self.assertRaises(ValueError):
            prep.pair_videos(self.videos, [self.sample] * 2)
        for count in (5, 7):
            with self.assertRaises(ValueError):
                self.prepare(count)
        self.prepare(5, allow_partial=True)
        with self.assertRaises(ValueError):
            self.bench.evaluate(self.data)
        with patch.object(self.bench, "_compute_metric_scores", return_value=({0: 1}, "stub")):
            self.assertIsNone(self.bench.evaluate(self.data, allow_partial=True)["total_score"])

    def test_manifest(self):
        self.source.touch()
        row = dict(sample_id=0, video_path=self.source.name,
                   prompt_hash=digest(self.sample["prompts"]), switch_frames=[1, 2, 3, 4, 5])
        for ext in ("jsonl", "json"):
            path = self.root / ("map." + ext)
            path.write_text(json.dumps(row if ext == "jsonl" else [row]))
            self.assertEqual(prep.pair_videos(self.videos, [self.sample], path)[0][1], row["switch_frames"])
            path.write_text(json.dumps(dict(row, prompt_hash="bad")))
            with self.assertRaises(ValueError):
                prep.pair_videos(self.videos, [self.sample], path)

    def test_official_and_denominators(self):
        self.prepare()
        with patch.object(self.bench, "_compute_metric_scores", return_value=({0: 0.25}, "stub")) as mock:
            self.assertEqual(self.bench.evaluate(self.data)["total_score"], 0.25)
            self.assertEqual(mock.call_count, 11)
            self.assertIsNone(self.bench.evaluate(self.data, ["vtss"])["total_score"])
            for invalid in (float("nan"), float("inf")):
                mock.return_value = ({0: invalid}, "stub")
                with self.assertRaises(ValueError):
                    self.bench.evaluate(self.data, ["vtss"])
            mock.return_value = ({}, "stub")
            self.assertIsNone(self.bench.evaluate(self.data)["total_score"])
        state = self.bench._initial_state(eval_data=[{"sample_id": i, "segment_paths": ["x"]} for i in range(3)],
                                          metrics=[], eval_data_path=self.data)
        self.bench._record_scores(state, "conditional_adjacent", {0: 1, 1: None})
        c = state["metric_coverage"]["conditional_adjacent"]
        self.assertEqual((c["valid_count"], c["omitted_count"], c["failed_count"]), (1, 1, 1))

    def test_resume_identity(self):
        sample, = self.prepare()
        with patch.object(self.bench, "_compute_metric_scores", return_value=({0: 1}, "stub")) as mock:
            def run(**opts):
                self.bench.evaluate(self.data, ["vtss"], resume=True, **opts)
                config = json.loads((self.output / "results_latest.json").read_text())["config"]
                return MetricResultCache("vtss", run_output_path=str(self.output),
                                         config=config).metric_dir
            keys = [run()]
            self.assertEqual(run(), keys[0])
            self.assertEqual(mock.call_count, 1)
            Path(sample["segment_paths"][0]).write_text("replacement")
            keys.append(run())
            sample["prompts"][2] = "changed"
            Path(self.data).write_text(json.dumps([sample]))
            keys.append(run())
            keys.append(run(vlm_model="visual", planner_model="planner", mllm_model="language"))
            self.assertEqual(len(set(keys)), 4)
            self.assertEqual(mock.call_count, 4)
            channels = json.loads((self.output / "results_latest.json").read_text())["judge_channels"]
            self.assertEqual({v["model"] for v in channels.values()}, {"visual", "planner", "language"})
            self.assertEqual(run(), keys[2])
            self.source.write_text("changed source")
            with self.assertRaises(ValueError):
                run()

    def test_preprocess_reuse(self):
        sample, = self.prepare()
        options = [self.videos, self.prompts, self.output]
        with patch.object(prep, "split_video_to_segments", return_value=sample["segment_paths"]) as split:
            prep.prepare_evaluation_data(*options)
            self.assertFalse(split.called)
            self.source.write_text("different source")
            prep.prepare_evaluation_data(*options)
            self.sample["prompts"][0] = "new prompt"
            self.prompts.write_text(json.dumps(self.sample))
            prep.prepare_evaluation_data(*options)
            prep.prepare_evaluation_data(*options, config={"services": {"vlm": {"model": "new"}}})
            self.assertEqual(split.call_count, 3)

    def test_eg_scale(self):
        self.assertEqual([eg._normalize_score(v) for v in (0, 1, 2, 50, 100)], [0, .01, .02, .5, 1])
        self.assertEqual(eg._normalize_score(.2, legacy=True), .2)
        with self.assertRaises(ValueError):
            eg._normalize_score(float("nan"))

    def test_judge_failures(self):
        rows = self.prepare()
        with patch.object(eg, "extract_prompt_entity_grounding", return_value={"entities": []}) as call:
            self.assertEqual(eg.compute_entity_grounding(rows, "cpu", self.config), {0: .5})
            call.side_effect = TimeoutError()
            scores = eg.compute_entity_grounding(rows, "cpu", self.config)
            self.assertEqual(scores[0], {"status": "failed", "failed_segments": 6})
            result = self.bench.evaluate(self.data, ["entity_grounding"])
            self.assertEqual(result["metric_coverage"]["entity_grounding"]["segment_failure_rate"], 1)
        with patch.object(vlm_score, "_score_sample", side_effect=TimeoutError()):
            results = self.bench.evaluate(self.data, ["vlm_score"])
            self.assertIsNone(results["vlm_score"])
            self.assertEqual(results["metric_coverage"]["vlm_score"]["failure_rate"], 1)
            self.assertIsNone(results["total_score"])

    def test_live_vs_cache(self):
        weights = dict(segment_weight=.8, overall_weight=.2, fallback_score=.5)
        with patch.object(vlm, "parse_legacy_score") as old:
            with self.assertRaises((AttributeError, ValueError)):
                vlm.parse_vlm_response_with_details("4", expected_segments=6, **weights)
            old.assert_not_called()
            valid = vlm.parse_vlm_response_with_details(
                '{"segment_scores":[50,50],"overall_score":50}', expected_segments=2,
                config=self.config, **weights,
            )
            self.assertAlmostEqual(valid["score"], .5)
            old.assert_not_called()
        cached = vlm.upgrade_vlm_cache_state(self.sample, {"parse_mode": "legacy_score",
                                                           "raw_response": "4"}, **weights)
        self.assertEqual(cached["score"], .75)

    def test_groups_and_boolean(self):
        with patch.object(mllm_utils, "_cached_json_completion", return_value={"keep": ["false"]}) as call:
            self.assertEqual(mllm_utils.batch_judge_scene_changes(["a", "b"]), [False])
            call.return_value = {"object": [1, 1, 0, 2]}
            self.assertEqual(mllm_utils.extract_entity_groups_cached(["a", "b", "c"]), {"object": [0, 1, 2]})
            call.return_value = {}
            self.assertEqual(mllm_utils.extract_entity_groups_cached(["a", "b"]), {})
        self.assertEqual(clc.apply_empty_group_policy({}, 3, "fallback_all"), {"main_subject": [0, 1, 2]})
        self.assertEqual(clc.apply_empty_group_policy({}, 3, "omit"), {})
        with self.assertRaises(ValueError):
            mllm_utils.strict_boolean("maybe")

    def test_cac_modes(self):
        encoder = object.__new__(DINOEncoder)
        encoder.encode_frame = lambda i: torch.tensor([[1., float(i)]])
        self.assertTrue(torch.equal(encoder.encode_segment(range(21)), torch.tensor([[1., 10.]])))
        frames = [0] * 21
        frames[2] = 100
        frames[18] = -100
        self.assertTrue(torch.equal(encoder.encode_segment(frames, "medoid"), torch.tensor([[1., 0.]])))

    def test_temporal_metric_options(self):
        rows = self.prepare()
        metrics = self.config["aggregation"]["metrics"] = {}
        segments = [[i] for i in range(6)]
        with patch.object(clc, "DINOEncoder") as model, patch.object(
            clc, "load_segments", return_value=segments
        ), patch.object(clc, "extract_entity_groups_cached", return_value={}) as judge:
            model.return_value.encode_segment.return_value = torch.ones(1, 2)
            self.assertAlmostEqual(clc.compute_conditional_longrange(rows, "cpu", self.config)[0], 1, places=5)
            metrics["conditional_longrange"] = {"empty_group_policy": "omit"}
            self.assertIsNone(clc.compute_conditional_longrange(rows, "cpu", self.config)[0])
            judge.side_effect = TimeoutError()
            self.assertEqual(clc.compute_conditional_longrange(rows, "cpu", self.config)[0]["status"], "failed")
        with patch.object(cac, "DINOEncoder") as model, patch.object(
            cac, "load_segments", return_value=segments
        ), patch.object(cac, "batch_judge_scene_changes", return_value=[True] * 5):
            model.return_value.encode_segment.return_value = torch.ones(1, 2)
            for mode in ("mean", "medoid"):
                if mode != "mean":
                    metrics["conditional_adjacent"] = {"feature_mode": mode}
                cac.compute_conditional_adjacent(rows, "cpu", self.config)
                self.assertEqual(model.return_value.encode_segment.call_args.kwargs["mode"], mode)

    def test_switches(self):
        sample = {"segment_paths": ["a", "b"], "source_video": "src", "switch_frames": [3]}
        with patch.object(bs, "load_segments", return_value=[list(range(8))]) as load:
            self.assertEqual(list(map(len, bs.boundary_segments(sample, "switch"))), [3, 5])
            bs.boundary_segments(sample, "fixed")
            self.assertEqual(load.call_args.args[0], ["a", "b"])
            sample["switch_frames"] = [8]
            with self.assertRaises(ValueError):
                bs.boundary_segments(sample, "switch")

    def test_planner(self):
        for bad in (1.9, True, "2", 0, 101):
            self.assertIsNone(planner._normalize_importance([bad, 2], 2))
        cfg = {"aggregation": {"llm_prompt_weighting": {"cache_dir": str(self.root)}}}
        planner._MEMORY_CACHE.clear()
        with patch.object(planner, "build_openai_compatible_client"), patch.object(
            planner, "_response_text", side_effect=['{"segment_importance":[1.9,2]}',
                                                    '{"segment_importance":[2,2]}']
        ), patch("time.sleep"):
            self.assertEqual(planner.get_prompt_segment_weights(["x", "y"], cfg), [.5, .5])
        self.assertEqual(json.loads(next(self.root.glob("*.json")).read_text())["retry_count"], 1)

    def test_vtss_sampling(self):
        path = Path(__file__).resolve().parents[1] / "narrastream_bench/third_party/vtss"
        spec = importlib.util.spec_from_file_location("sampling", path / "training_suitability_assessment/datasets.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {k: MagicMock() for k in ("decord", "skvideo", "skvideo.io")}):
            spec.loader.exec_module(module)
        sampler = module.FragmentSampleFrames(32, 4, 2)
        self.assertEqual(sampler(240).tolist(), [(i * 60 + j * 2) % 240 for i in range(4) for j in range(32)])
        self.assertEqual(sampler(360).tolist(), sampler(360).tolist())
        coords = [[], []]
        for record in coords:
            module.get_spatial_fragments(torch.zeros(1, 4, 20, 20), 2, 2, 3, 3, aligned=1,
                                         generator=torch.Generator().manual_seed(7), crop_coordinates=record)
        self.assertEqual(len(coords[0]), 16)
        self.assertEqual(*coords)


if __name__ == "__main__":
    unittest.main()
