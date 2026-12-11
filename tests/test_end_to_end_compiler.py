"""End-to-end integration tests for compiler optimization levels, numerical accuracy, and Perfetto export."""

import json
import tempfile
import unittest
from pathlib import Path

from lpu_ddr7.profiler.trace import export_perfetto_trace, run_swiglu_workload


class TestEndToEndCompilerAndChip(unittest.TestCase):
    def test_decode_batch1_o2_beats_o0_and_matches_numpy(self) -> None:
        m_o0, _, _ = run_swiglu_workload(batch_size=1, opt_level=0)
        m_o2, _, _ = run_swiglu_workload(batch_size=1, opt_level=2)

        self.assertLess(float(m_o0["max_err"]), 1e-12)
        self.assertLess(float(m_o2["max_err"]), 1e-12)
        # Double-buffered software pipelining should yield >3.5x speedup on Batch=1 decode
        speedup = int(m_o0["cycles"]) / int(m_o2["cycles"])
        self.assertGreater(speedup, 3.5)

    def test_microbatch_batch8_o2_and_perfetto_export(self) -> None:
        m_o0, _, _ = run_swiglu_workload(batch_size=8, opt_level=0)
        m_o2, chip, _ = run_swiglu_workload(batch_size=8, opt_level=2)

        self.assertLess(float(m_o2["max_err"]), 1e-12)
        self.assertLess(int(m_o2["cycles"]), int(m_o0["cycles"]))
        self.assertGreater(float(m_o2["mxm_util_pct"]), 75.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = export_perfetto_trace(chip, Path(tmpdir) / "trace.json")
            payload = json.loads(trace_file.read_text(encoding="utf-8"))
            self.assertIn("traceEvents", payload)
            self.assertGreater(len(payload["traceEvents"]), 100)


if __name__ == "__main__":
    unittest.main()
