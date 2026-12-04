import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

from swarm.swarm import READOUT_SYSTEM_PROMPT


class FakeClient:
    def __init__(self):
        self.calls = []
        self.node_number = 0

    async def generate(self, system_prompt, user_prompt, settings, max_chars=None):
        self.calls.append((system_prompt, user_prompt, max_chars))
        if system_prompt == READOUT_SYSTEM_PROMPT:
            return type("Response", (), {"content": "観測された変化", "metadata": {"eval_count": 3}})()
        if "観測記録全体" in system_prompt:
            return type("Response", (), {"content": "最終回答", "metadata": {"eval_count": 4}})()
        self.node_number += 1
        return type("Response", (), {"content": f"ノード{self.node_number}", "metadata": {"eval_count": 1}})()


class MemoryLogger:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(event)


class RunnerTests(unittest.TestCase):
    def test_run_experiment_accepts_custom_system_prompts_for_all_stages(self):
        from swarm.swarm import Settings, run_experiment

        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(
                run_experiment(
                    "問い",
                    Settings(node_count=1, max_generations=1, readout_interval=1),
                    client,
                    Path(directory) / "run.jsonl",
                    seed=1,
                    node_system_prompt="NODE CUSTOM",
                    readout_system_prompt="READOUT CUSTOM",
                    finalizer_system_prompt="FINAL CUSTOM",
                )
            )

        self.assertIn("NODE CUSTOM", [call[0] for call in client.calls])
        self.assertIn("READOUT CUSTOM", [call[0] for call in client.calls])
        self.assertIn("FINAL CUSTOM", [call[0] for call in client.calls])

    def test_run_experiment_emits_node_and_generation_events_during_execution(self):
        from swarm.swarm import Settings, run_experiment

        events = []
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(
                run_experiment(
                    "問い",
                    Settings(node_count=2, max_generations=2, readout_interval=2),
                    FakeClient(),
                    Path(directory) / "run.jsonl",
                    seed=4,
                    event_callback=events.append,
                )
            )

        self.assertEqual(len([event for event in events if event["event"] == "node"]), 4)
        self.assertEqual(len([event for event in events if event["event"] == "generation"]), 2)
        self.assertEqual(events[-1]["event"], "finalizer")
        self.assertLess(events.index(next(event for event in events if event["event"] == "node")), events.index(next(event for event in events if event["event"] == "generation")))

    def test_generation_callback_cannot_mutate_retained_or_next_generation_outputs(self):
        from swarm.swarm import Settings, run_experiment

        client = FakeClient()

        def callback(event):
            if event["event"] == "generation":
                event["outputs"][:] = ["callback mutation"]

        with tempfile.TemporaryDirectory() as directory:
            result = asyncio.run(run_experiment(
                "問い", Settings(node_count=2, max_generations=3, readout_interval=2),
                client, Path(directory) / "run.jsonl", seed=7, event_callback=callback,
            ))

        self.assertEqual(result.generations, [
            ["ノード1", "ノード2"], ["ノード3", "ノード4"], ["ノード5", "ノード6"],
        ])
        node_prompts = [
            user for system, user, _ in client.calls
            if system != READOUT_SYSTEM_PROMPT and "観測記録全体" not in system
        ]
        self.assertTrue(all("callback mutation" not in user for user in node_prompts))
        self.assertIn("前世代から取得した断片", node_prompts[2])

    def test_observer_calls_use_context_large_enough_for_a_full_generation(self):
        from swarm.swarm import Settings, run_experiment

        class ContextRecordingClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.observer_contexts = []

            async def generate(self, system_prompt, user_prompt, settings, max_chars=None):
                if system_prompt == READOUT_SYSTEM_PROMPT or "観測記録全体" in system_prompt:
                    self.observer_contexts.append(settings.num_ctx)
                return await super().generate(system_prompt, user_prompt, settings, max_chars)

        client = ContextRecordingClient()
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(
                run_experiment(
                    "問い",
                    Settings(node_count=100, max_generations=1, readout_interval=1),
                    client,
                    Path(directory) / "run.jsonl",
                    seed=2,
                )
            )

        self.assertEqual(client.observer_contexts, [8192, 8192])

    def test_ollama_client_limits_physical_requests_while_nodes_remain_logically_async(self):
        from swarm.swarm import OllamaClient, Settings

        class CountingClient(OllamaClient):
            def __init__(self):
                super().__init__(max_concurrency=1)
                self.active = 0
                self.maximum_active = 0

            def _request_json(self, method, path, payload):
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
                time.sleep(0.02)
                self.active -= 1
                return {"message": {"content": "短文"}}

        async def exercise(client):
            settings = Settings(node_count=1)
            await asyncio.gather(*(client.generate("system", "user", settings) for _ in range(3)))

        client = CountingClient()
        asyncio.run(exercise(client))

        self.assertEqual(client.maximum_active, 1)

    def test_run_experiment_transitions_generations_and_keeps_readout_out_of_node_prompts(self):
        from swarm.swarm import Settings, run_experiment

        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            result = asyncio.run(
                run_experiment(
                    "元の問い",
                    Settings(node_count=2, max_generations=3, readout_interval=2),
                    client,
                    Path(directory) / "run.jsonl",
                    seed=7,
                )
            )

        self.assertEqual(len(result.generations), 3)
        self.assertEqual([len(g) for g in result.generations], [2, 2, 2])
        self.assertEqual(len(result.readouts), 2)
        self.assertEqual(result.final_answer, "最終回答")
        node_prompts = [user for system, user, _ in client.calls if "観測記録全体" not in system and system != READOUT_SYSTEM_PROMPT]
        self.assertTrue(node_prompts)
        self.assertTrue(all("観測された変化" not in prompt for prompt in node_prompts))

    def test_readout_batches_cover_every_completed_generation_once(self):
        from swarm.swarm import Settings, run_experiment

        class DistinctReadouts(FakeClient):
            async def generate(self, system_prompt, user_prompt, settings, max_chars=None):
                response = await super().generate(system_prompt, user_prompt, settings, max_chars)
                if system_prompt == READOUT_SYSTEM_PROMPT:
                    response.content = f"batch-{sum(call[0] == READOUT_SYSTEM_PROMPT for call in self.calls)}-summary"
                return response

        for count, expected in [(7, [(1, 5), (6, 7)]), (2, [(1, 2)]), (10, [(1, 5), (6, 10)])]:
            with self.subTest(count=count):
                client = DistinctReadouts()
                callbacks = []
                progress = []
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run.jsonl"
                    result = asyncio.run(run_experiment(
                        "問い", Settings(node_count=1, max_generations=count, readout_interval=5),
                        client, path, seed=7, event_callback=callbacks.append,
                        progress_callback=progress.append,
                    ))
                    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                records = [e for e in events if e["event"] == "readout"]
                self.assertEqual([(e["generation_start"], e["generation_end"]) for e in records], expected)
                self.assertEqual([e for e in callbacks if e["event"] == "readout"], records)
                self.assertEqual(len(result.readouts), len(expected))
                observer_inputs = [user for system, user, _ in client.calls if system == READOUT_SYSTEM_PROMPT]
                self.assertEqual(len(observer_inputs), len(expected))
                for user, (start, end) in zip(observer_inputs, expected):
                    self.assertEqual(user.count("Generation "), end - start + 1)
                    for generation in range(1, count + 1):
                        self.assertEqual(f"ノード{generation}" in user.splitlines(), start <= generation <= end)
                final_inputs = [user for system, user, _ in client.calls if "観測記録全体" in system]
                self.assertEqual(len(final_inputs), 1)
                self.assertEqual(result.readouts, [f"batch-{i}-summary" for i in range(1, len(expected) + 1)])
                for readout in result.readouts:
                    self.assertEqual(final_inputs[0].count(readout), 1)
                self.assertEqual(len([line for line in progress if line.startswith("=== READOUT ")]), len(expected))
                self.assertEqual(events[-1]["event"], "complete")

    def test_readout_prompt_describes_actual_batches_and_preserves_custom_system_prompt(self):
        from swarm.swarm import GenerationResponse, READOUT_SYSTEM_PROMPT, Settings, run_experiment

        class RecordingClient:
            def __init__(self):
                self.readout_calls = []

            async def generate(self, system_prompt, user_prompt, settings, max_chars=None):
                if max_chars == 97:
                    self.readout_calls.append((system_prompt, user_prompt))
                return GenerationResponse(content="短文")

        for interval, count in [(3, 8), (5, 10), (10, 23), (10, 2)]:
            for custom in (None, "独自の観測指示をそのまま保持する"):
                with self.subTest(interval=interval, count=count, custom=custom):
                    client = RecordingClient()
                    with tempfile.TemporaryDirectory() as directory:
                        asyncio.run(run_experiment(
                            "問い", Settings(node_count=1, max_generations=count,
                            readout_interval=interval, readout_max_chars=97),
                            client, Path(directory) / "run.jsonl", seed=1,
                            readout_system_prompt=custom,
                        ))
                    starts = list(range(1, count + 1, interval))
                    self.assertEqual(len(client.readout_calls), len(starts))
                    for (system, user), start in zip(client.readout_calls, starts):
                        end = min(start + interval - 1, count)
                        self.assertEqual(system, custom if custom is not None else READOUT_SYSTEM_PROMPT)
                        if custom is None:
                            self.assertNotIn("5世代", system)
                        self.assertIn(f"【観測世代数】\n{end - start + 1}世代", user)
                        self.assertEqual(
                            [line for line in user.splitlines() if line.startswith("Generation ")],
                            [f"Generation {generation}:" for generation in range(start, end + 1)],
                        )

    def test_finalizer_receives_original_prompt_and_all_readouts(self):
        from swarm.swarm import Settings, run_experiment

        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(
                run_experiment(
                    "問いを保持",
                    Settings(node_count=1, max_generations=4, readout_interval=2),
                    client,
                    Path(directory) / "run.jsonl",
                    seed=1,
                )
            )

        finalizer_calls = [call for call in client.calls if "観測記録全体" in call[0]]
        self.assertEqual(len(finalizer_calls), 1)
        self.assertIn("問いを保持", finalizer_calls[0][1])
        self.assertEqual(finalizer_calls[0][1].count("観測された変化"), 2)

    def test_run_log_projects_ollama_url_without_changing_live_settings(self):
        from dataclasses import asdict
        from swarm.swarm import Settings, run_experiment

        class SettingsRecordingClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.urls = []

            async def generate(self, system_prompt, user_prompt, settings, max_chars=None):
                self.urls.append(settings.ollama_url)
                return await super().generate(system_prompt, user_prompt, settings, max_chars)

        cases = [
            ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
            ("https://example.invalid:8443/ollama", "https://example.invalid:8443/ollama"),
            ("http://[::1]:11434", "http://[::1]:11434"),
            ("https://SYNTHETIC_USER:SYNTHETIC_PASS@example.invalid/ollama", "https://example.invalid/ollama"),
            ("https://example.invalid/ollama?key=SYNTHETIC_QUERY", "https://example.invalid/ollama"),
            ("https://example.invalid/ollama#SYNTHETIC_FRAGMENT", "https://example.invalid/ollama"),
            ("https://SYNTHETIC_USER@[::1]:8443/ollama?SYNTHETIC_QUERY#SYNTHETIC_FRAGMENT", "https://[::1]:8443/ollama"),
            ("https://[SYNTHETIC_BAD", "[redacted-invalid-url]"),
            ("https://example.invalid:SYNTHETIC_PORT", "[redacted-invalid-url]"),
            ("SYNTHETIC_NOT_A_URL", "[redacted-invalid-url]"),
            ("https://user:SYNTHETIC_P@ASS@example.invalid/ollama", "https://example.invalid/ollama"),
            (None, "[redacted-invalid-url]"),
            ("https://example.invalid/\x00SYNTHETIC_CONTROL", "[redacted-invalid-url]"),
            ("https://example.invalid/\\SYNTHETIC_BACKSLASH", "[redacted-invalid-url]"),
            ("https://example.invalid/ S Y N T H E T I C", "[redacted-invalid-url]"),
        ]
        for url, expected in cases:
            with self.subTest(url=url):
                client = SettingsRecordingClient()
                settings = Settings(node_count=1, max_generations=1, readout_interval=1, ollama_url=url)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run.jsonl"
                    asyncio.run(run_experiment("問い", settings, client, path, seed=3))
                    raw = path.read_text(encoding="utf-8")
                run = json.loads(raw.splitlines()[0])
                self.assertEqual(run["event"], "run")
                self.assertEqual(run["settings"], {**asdict(settings), "ollama_url": expected})
                self.assertNotIn("SYNTHETIC_", raw.upper())
                self.assertEqual(settings.ollama_url, url)
                self.assertEqual(client.urls, [url, url, url])

    def test_ollama_transport_errors_do_not_persist_raw_url_or_provider_body(self):
        import http.client
        import io
        import urllib.error
        from unittest.mock import patch
        from swarm.swarm import OllamaClient, Settings, run_experiment

        normal_url = "https://example.invalid"
        cases = [
            ("SYNTHETIC_TOKEN@example.invalid/x", None, "Ollama request or response is invalid"),
            ("SYNTHETIC_TOKEN@127.0.0.1:11434/x", urllib.error.URLError("synthetic_token"), "Ollama connection failed"),
            ("https://example.invalid:SYNTHETIC_PORT", http.client.InvalidURL("SYNTHETIC_PORT"), "Ollama connection failed"),
            (normal_url, urllib.error.URLError("SYNTHETIC_REASON"), "Ollama connection failed"),
            (normal_url, urllib.error.HTTPError(normal_url, 400, "SYNTHETIC_STATUS", {}, io.BytesIO(b"SYNTHETIC_BODY")), "Ollama HTTP 400"),
        ]
        for url, error, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "run.jsonl"
                settings = Settings(node_count=1, max_generations=1, readout_interval=1, ollama_url=url)
                events = []
                with patch("urllib.request.urlopen", side_effect=error or AssertionError("unexpected transport")) as opener:
                    with self.assertRaises(RuntimeError) as raised:
                        asyncio.run(run_experiment("問い", settings, OllamaClient(url), path, seed=3, event_callback=events.append))
                    if error is None:
                        opener.assert_not_called()
                self.assertEqual(str(raised.exception), expected)
                self.assertTrue(raised.exception.__suppress_context__)
                raw = path.read_text(encoding="utf-8")
                self.assertNotIn("SYNTHETIC_", raw.upper())
                node = next(e for e in map(json.loads, raw.splitlines()) if e["event"] == "node")
                self.assertEqual(node["error"], expected)
                self.assertEqual(next(e for e in events if e["event"] == "node")["error"], expected)

    def test_jsonl_contains_run_node_readout_finalizer_and_completion_events(self):
        from swarm.swarm import Settings, run_experiment

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            asyncio.run(run_experiment("問い", Settings(node_count=1, max_generations=1, readout_interval=1), FakeClient(), path, seed=3))
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(events[0]["event"], "run")
        self.assertIn("node", {event["event"] for event in events})
        self.assertIn("readout", {event["event"] for event in events})
        self.assertIn("finalizer", {event["event"] for event in events})
        self.assertEqual(events[-1]["event"], "complete")


if __name__ == "__main__":
    unittest.main()
