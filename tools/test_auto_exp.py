#!/usr/bin/env python3
"""Unit tests for tools/auto_exp.py (stdlib unittest only)."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("auto_exp", HERE / "auto_exp.py")
auto_exp = importlib.util.module_from_spec(SPEC)
sys.modules["auto_exp"] = auto_exp
assert SPEC and SPEC.loader
SPEC.loader.exec_module(auto_exp)


def obj(name, direction="higher", weight=None, md=None):
    o = {"name": name, "direction": direction, "unit": ""}
    if weight is not None:
        o["weight"] = weight
    if md is not None:
        o["min_delta_percent"] = md
    return o


class ParseTests(unittest.TestCase):
    def test_parse_metrics(self):
        out = "\n".join([
            "log line",
            "METRIC tok_s=123.5",
            "METRIC eff_bw_gbs=45",
            "  METRIC cos_sim=0.9992  ",
            "METRIC bad=nope",
            "METRIC tok_s=124.0",
            "METRIC __proto__=1",
        ])
        m = auto_exp.parse_metrics(out)
        self.assertEqual(m["tok_s"], 124.0)
        self.assertEqual(m["eff_bw_gbs"], 45.0)
        self.assertEqual(m["cos_sim"], 0.9992)
        self.assertNotIn("bad", m)
        self.assertNotIn("__proto__", m)

    def test_parse_timing(self):
        out = "\n".join([
            "TIMING start load 1000",
            "TIMING start bench 1100",
            "TIMING end bench 1500",
            "TIMING end load 1600",
            "TIMING start unmatched 1700",
            "TIMING start experiment 1800",
            "TIMING end experiment 1900",
        ])
        spans = auto_exp.parse_timing(out, 900, 2000)
        self.assertEqual(len(spans), 2)
        bench = next(s for s in spans if s["name"] == "bench")
        self.assertEqual((bench["startedAt"], bench["endedAt"]), (1100, 1500))
        self.assertTrue(all(s["name"] != "experiment" for s in spans))

    def test_parse_constraints(self):
        self.assertEqual(auto_exp.parse_constraint("cos_sim >= 0.999"), ("cos_sim", ">=", 0.999))
        self.assertEqual(auto_exp.parse_constraint(" swap_bytes==0 "), ("swap_bytes", "==", 0.0))
        with self.assertRaises(ValueError):
            auto_exp.parse_constraint("cos_sim ~= 1")

    def test_check_constraints(self):
        rules = ["cos_sim >= 0.999", "peak_rss_mb <= 22000", "swap_bytes == 0"]
        metrics = {"cos_sim": 0.9995, "peak_rss_mb": 12000, "swap_bytes": 0}
        self.assertEqual(auto_exp.check_constraints(rules, metrics), [])
        bad = dict(metrics, cos_sim=0.99, swap_bytes=4)
        v = auto_exp.check_constraints(rules, bad)
        self.assertEqual(len(v), 2)
        self.assertTrue(any("cos_sim" in x for x in v))
        self.assertTrue(any("swap_bytes" in x for x in v))
        missing = auto_exp.check_constraints(rules, {"cos_sim": 1.0})
        self.assertEqual(len(missing), 2)
        self.assertTrue(all("missing metric" in x for x in missing))

    def test_required_metrics(self):
        cfg = {"metricName": "tok_s", "direction": "higher", "objectives": []}
        self.assertTrue(auto_exp.validate_objective_metrics({}, cfg))
        self.assertTrue(auto_exp.validate_objective_metrics({"tok_s": 0}, cfg))
        self.assertEqual(auto_exp.validate_objective_metrics({"tok_s": 10}, cfg), [])
        cfg2 = {
            "metricName": "a", "direction": "higher",
            "objectives": [obj("a", "higher"), obj("b", "lower")],
        }
        self.assertEqual(auto_exp.validate_objective_metrics({"a": 1, "b": 0}, cfg2), [])
        self.assertTrue(auto_exp.validate_objective_metrics({"a": 1}, cfg2))


class DecisionTests(unittest.TestCase):
    def scalar_cfg(self, **kw):
        cfg = {"metricName": "tok_s", "direction": "higher", "objectives": [], "minDeltaPercent": 0.0}
        cfg.update(kw)
        return cfg

    def mkrun(self, n, status, metric):
        return {"run": n, "status": status, "metric": metric, "metrics": {"tok_s": metric}}

    def test_scalar_keep_discard_tie(self):
        cfg = self.scalar_cfg()
        self.assertEqual(auto_exp.decide({"tok_s": 100}, [], cfg)["status"], "keep")
        runs = [self.mkrun(1, "keep", 100)]
        self.assertEqual(auto_exp.decide({"tok_s": 110}, runs, cfg)["status"], "keep")
        self.assertEqual(auto_exp.decide({"tok_s": 100}, runs, cfg)["status"], "discard")
        self.assertEqual(auto_exp.decide({"tok_s": 100}, runs, cfg, keep_on_tie=True)["status"], "keep")

    def test_scalar_min_delta_and_lower(self):
        cfg = self.scalar_cfg(minDeltaPercent=5.0)
        runs = [self.mkrun(1, "keep", 100)]
        self.assertEqual(auto_exp.decide({"tok_s": 103}, runs, cfg)["status"], "discard")
        self.assertEqual(auto_exp.decide({"tok_s": 106}, runs, cfg)["status"], "keep")
        cfg_low = {"metricName": "ms", "direction": "lower", "objectives": [], "minDeltaPercent": 0.0}
        runs_low = [{"run": 1, "status": "keep", "metric": 100, "metrics": {"ms": 100}}]
        self.assertEqual(auto_exp.decide({"ms": 90}, runs_low, cfg_low)["status"], "keep")
        self.assertEqual(auto_exp.decide({"ms": 110}, runs_low, cfg_low)["status"], "discard")

    def test_geomean_score_and_min_delta(self):
        objs = [obj("tok_s", "higher", 1.0), obj("cpu", "lower", 1.0)]
        score = auto_exp.compute_geomean_score({"tok_s": 120, "cpu": 80}, {"tok_s": 100, "cpu": 100}, objs)
        self.assertIsNotNone(score)
        self.assertAlmostEqual(score["ratio"], (1.2 * 1.25) ** 0.5, places=9)
        self.assertAlmostEqual(score["perObjectiveGainPct"]["tok_s"], 20.0)
        self.assertAlmostEqual(score["perObjectiveGainPct"]["cpu"], 25.0)
        # Single-objective effective min delta is exact identity.
        one = [obj("x", "higher", 1.0, md=2.0)]
        self.assertAlmostEqual(auto_exp.compute_geomean_min_delta_percent(one), 2.0)
        two = [obj("x", "higher", 1.0, md=2.0), obj("y", "lower", 1.0, md=2.0)]
        eff = auto_exp.compute_geomean_min_delta_percent(two)
        self.assertGreater(eff, 0)
        self.assertLess(eff, 2.0)

    def test_geomean_decision_and_floors(self):
        objs = [obj("tok_s", "higher"), obj("cpu", "lower")]
        cfg = {"metricName": "tok_s", "direction": "higher", "objectives": objs,
               "selectionStrategy": "geomean", "maxRegressionPercent": 10.0}
        r1 = {"run": 1, "status": "keep", "metric": 100, "metrics": {"tok_s": 100, "cpu": 10}}
        self.assertEqual(auto_exp.decide({"tok_s": 100, "cpu": 10}, [], cfg)["status"], "keep")
        # Improvement in both: keep.
        self.assertEqual(auto_exp.decide({"tok_s": 110, "cpu": 9}, [r1], cfg)["status"], "keep")
        # Tradeoff with cpu regression 5% (within floor), geo-mean improves.
        self.assertEqual(auto_exp.decide({"tok_s": 120, "cpu": 10.5}, [r1], cfg)["status"], "keep")
        # cpu regression 20% exceeds floor: discard reason mentions floor.
        verdict = auto_exp.decide({"tok_s": 200, "cpu": 12}, [r1], cfg)
        self.assertEqual(verdict["status"], "discard")
        self.assertIn("regression floor", verdict["reason"])

    def test_pareto_frontier_and_decisions(self):
        objs = [obj("tok_s", "higher"), obj("cpu", "lower")]
        cfg = {"metricName": "tok_s", "direction": "higher", "objectives": objs,
               "selectionStrategy": "pareto"}
        cands = [
            {"run": 1, "commit": "a", "description": "", "values": {"tok_s": 100, "cpu": 10}},
            {"run": 2, "commit": "b", "description": "", "values": {"tok_s": 110, "cpu": 8}},
            {"run": 3, "commit": "c", "description": "", "values": {"tok_s": 120, "cpu": 11}},
            {"run": 4, "commit": "d", "description": "", "values": {"tok_s": 105, "cpu": 12}},
        ]
        self.assertTrue(auto_exp.pareto_dominates(cands[1]["values"], cands[0]["values"], objs))
        pf = auto_exp.compute_pareto_frontier(cands, objs)
        self.assertEqual({p["run"] for p in pf["frontier"]}, {2, 3})
        self.assertEqual(pf["champions"]["tok_s"]["run"], 3)
        self.assertEqual(pf["champions"]["cpu"]["run"], 2)

        r1 = {"run": 1, "status": "keep", "metric": 100, "metrics": {"tok_s": 100, "cpu": 10}}
        r2 = {"run": 2, "status": "keep", "metric": 110, "metrics": {"tok_s": 110, "cpu": 8}}
        # Dominated by r2 -> discard.
        self.assertEqual(auto_exp.decide({"tok_s": 100, "cpu": 9}, [r1, r2], cfg)["status"], "discard")
        # Tradeoff with higher cpu stays frontier; candidate that beats both dominates frontier run 2.
        verdict = auto_exp.decide({"tok_s": 130, "cpu": 12}, [r1, r2], cfg)
        self.assertEqual(verdict["status"], "keep")
        self.assertEqual(verdict["dominatedRuns"], [])
        verdict = auto_exp.decide({"tok_s": 115, "cpu": 7}, [r1, r2], cfg)
        self.assertEqual(verdict["status"], "keep")
        self.assertIn(2, verdict["dominatedRuns"])

        # Exact tie discarded unless keep_on_tie.
        self.assertEqual(auto_exp.decide({"tok_s": 110, "cpu": 8}, [r1, r2], cfg)["status"], "discard")
        self.assertEqual(auto_exp.decide({"tok_s": 110, "cpu": 8}, [r1, r2], cfg, keep_on_tie=True)["status"], "keep")

    def test_pareto_noise_margin(self):
        objs = [obj("tok_s", "higher", md=2.0), obj("cpu", "lower", md=2.0)]
        frontier = [{"run": 1, "values": {"tok_s": 100, "cpu": 10}}]
        # +1% tok, cpu equal: within 2% noise margin -> discard.
        v = auto_exp.classify_pareto_candidate({"tok_s": 101, "cpu": 10}, frontier, objs)
        self.assertEqual(v["status"], "discard")
        self.assertIn("noise margin", v["reason"])
        v = auto_exp.classify_pareto_candidate({"tok_s": 103, "cpu": 10}, frontier, objs)
        self.assertEqual(v["status"], "keep")


class ContainmentTests(unittest.TestCase):
    def test_profiles(self):
        c = auto_exp.normalize_containment({"profile": "ram-resident-16g"})
        self.assertEqual(c["profile"], "ram16g")
        self.assertEqual(c["memoryHigh"], "20G")
        self.assertEqual(c["memoryMax"], "23G")
        with self.assertRaises(ValueError):
            auto_exp.normalize_containment({"profile": "bogus"})

    def test_wrapper_default(self):
        cfg = auto_exp.DEFAULT_SAMPLE_CONFIG
        cmd = auto_exp.build_wrapped_command(Path("/w/.auto/bench.sh"), cfg)
        self.assertEqual(cmd[0:2], ["flock", auto_exp.DEFAULT_NPU_LOCK])
        self.assertEqual(cmd[2:5], ["systemd-run", "--user", "--scope"])
        joined = " ".join(cmd)
        for token in ["MemoryHigh=8G", "MemoryMax=10G", "MemorySwapMax=0", "IOWeight=20", "-- bash /w/.auto/bench.sh"]:
            self.assertIn(token, joined)
        self.assertLess(cmd.index("flock"), cmd.index("systemd-run"))
        self.assertLess(cmd.index("--"), cmd.index("bash"))

    def test_wrapper_ram16g_override_and_disable(self):
        cfg = auto_exp.DEFAULT_SAMPLE_CONFIG
        cmd = auto_exp.build_wrapped_command(
            Path("b.sh"), cfg, overrides={"ram_profile": "ram16g", "npu_lock": ""}
        )
        self.assertEqual(cmd[0], "systemd-run")
        self.assertIn("MemoryHigh=20G", cmd)
        self.assertIn("MemoryMax=23G", cmd)
        self.assertNotIn("flock", cmd)
        cmd2 = auto_exp.build_wrapped_command(
            Path("b.sh"), cfg, overrides={"containment_enabled": False, "npu_lock": "", "memory_high": "5G", "memory_max": "6G"}
        )
        self.assertEqual(cmd2, ["bash", "b.sh"])
        cmd3 = auto_exp.build_wrapped_command(
            Path("c.sh"), cfg, overrides={"containment_enabled": False, "npu_lock": "/tmp/x.lock"}
        )
        self.assertEqual(cmd3, ["flock", "/tmp/x.lock", "bash", "c.sh"])


class DashboardTests(unittest.TestCase):
    def test_dashboard_is_self_contained(self):
        cfg = json.loads(json.dumps(auto_exp.DEFAULT_SAMPLE_CONFIG))
        runs = [
            {"run": 1, "status": "keep", "metric": 100, "metrics": {"tok_s": 100, "cos_sim": 0.9995},
             "commit": "abc1234", "description": "baseline </script><script>alert(1)</script>",
             "timing": {"runSeconds": 1, "checksSeconds": 0.5}},
            {"run": 2, "status": "discard", "metric": 90, "metrics": {"tok_s": 90}, "description": "regression"},
        ]
        html = auto_exp.render_dashboard_html(Path("/tmp/x"), cfg, runs)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("const DATA =", html)
        self.assertIn('"run":1', html)
        self.assertIn("regression", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("<script src", html)
        # Embedded `</script>` cannot break out of the data script.
        self.assertNotIn("</script><script>alert(1)", html)
        self.assertIn("<\\/script>", html)
        self.assertNotIn("__TITLE__", html)
        self.assertNotIn("__DATA__", html)


if __name__ == "__main__":
    unittest.main()
