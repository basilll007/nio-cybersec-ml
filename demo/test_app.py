"""Drive every tab of demo/app.py headlessly with Streamlit's AppTest, click every button, time each action.

    python demo/test_app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "app.py")
rows, failures = [], []


def errors(at):
    out = [e.value for e in at.error]
    if at.exception:
        out += [str(e.value) for e in at.exception]
    return out


def step(at, label, action=None, check=None):
    t0 = time.perf_counter()
    if action is not None:
        action(at)
    at.run()
    dt = time.perf_counter() - t0
    errs = errors(at)
    note = ""
    if check is not None and not errs:
        try:
            note = check(at) or ""
        except AssertionError as e:
            errs.append(f"check failed: {e}")
    rows.append((label, dt, "FAIL" if errs else "ok", note))
    if errs:
        failures.append((label, errs))
    print(f"{'FAIL' if errs else 'ok  '} {dt:6.1f}s  {label}  {note}", flush=True)
    for e in errs:
        print("      ", str(e)[:400])


def badge_text(at):
    return " | ".join(m.value for m in at.markdown if "LIVE" in m.value or "CACHED" in m.value)


def has_live(at):
    assert any("LIVE" in str(getattr(e, "value", "")) or "LIVE" in str(getattr(e, "proto", "")) for e in at.main), "no LIVE badge"


def main():
    at = AppTest.from_file(APP, default_timeout=240)
    step(at, "initial page load (cold: loads artifacts)")
    step(at, "page rerun (warm)")

    # ---- tab 1
    step(at, "T1 pick random memory dump", lambda a: a.button(key="t1_pick").click())
    step(at, "T1 pick again", lambda a: a.button(key="t1_pick").click())
    step(at, "T1 toggle unseen type (LOTO)", lambda a: a.toggle(key="t1_unseen").set_value(True))
    for t in ["Ransomware", "Spyware", "Trojan"]:
        step(at, f"T1 unseen {t}: pick", lambda a, t=t: (a.selectbox(key="t1_type").set_value(t), a.button(key="t1_pick").click()))

    # ---- tab 2
    def chk_b1(expect):
        def f(a):
            r = a.session_state["t2_res"]
            if expect is not None:
                assert abs(r["twin"] - expect) < 5e-3, f"twin {r['twin']:.6f} vs original {expect:.6f}"
            return f"twin acc {r['twin']:.6f} (orig seed0 {expect}), subset {r['sub']:.6f}, noise {r['noise']:.6f}, DCR share {r['nn']['frac_closer_to_train']:.3f}"
        return f
    step(at, "T2 run NIO primer P=16, 300 it", lambda a: a.button(key="t2_run").click(), chk_b1(0.983685))
    step(at, "T2 run NIO primer P=2, 300 it", lambda a: (a.select_slider(key="t2_P").set_value(2), a.button(key="t2_run").click()), chk_b1(0.974330))
    step(at, "T2 run NIO primer P=8, 100 it", lambda a: (a.select_slider(key="t2_P").set_value(8), a.slider(key="t2_iters").set_value(100), a.button(key="t2_run").click()), chk_b1(None))
    step(at, "T2 use precomputed", lambda a: a.toggle(key="t2_pre").set_value(True))
    step(at, "T2 Re-run live (from cached)", lambda a: a.button(key="t2_rerun").click(),
         lambda a: f"t2_pre={a.session_state['t2_pre']}, live P={a.session_state['t2_res']['P']}")

    # ---- tab 3
    def chk_b3(expect_ref, expect_twin):
        def f(a):
            r = a.session_state["t3_res"]
            assert abs(r["ref_acc"] - expect_ref) < 2e-3, f"ref {r['ref_acc']:.6f} vs {expect_ref}"
            return f"released {r['ref_acc']:.6f} (orig {expect_ref}), twin {r['twin']:.6f} (orig {expect_twin}), MIA {r['mia']:.3f}"
        return f
    step(at, "T3 sigma=2: DP reference + P=16 primer", lambda a: a.button(key="t3_run").click(), chk_b3(0.981175, 0.912835))
    step(at, "T3 sigma=8", lambda a: (a.select_slider(key="t3_sigma").set_value(8.0), a.button(key="t3_run").click()), chk_b3(0.980262, 0.971135))
    step(at, "T3 sigma=0", lambda a: (a.select_slider(key="t3_sigma").set_value(0.0), a.button(key="t3_run").click()), chk_b3(0.980947, 0.858642))
    step(at, "T3 use precomputed", lambda a: a.toggle(key="t3_pre").set_value(True))
    step(at, "T3 Re-run live (from cached)", lambda a: a.button(key="t3_rerun").click(),
         lambda a: f"sigma={a.session_state['t3_res']['sigma']}")

    # ---- tab 4
    step(at, "T4 manual sliders (x1=0.6, x2=0.5, tau=0.4)",
         lambda a: (a.slider(key="t4_x1").set_value(0.6), a.slider(key="t4_x2").set_value(0.5), a.slider(key="t4_tau").set_value(0.4)))

    def chk_c1(a):
        r = a.session_state["t4_res"]
        return f"x={tuple(round(float(v), 3) for v in r['x'])}, peak {100 * r['ev']['peak']:.3f}%, default {100 * r['ev_def']['peak']:.3f}%, grid {r['grid']['loss']:.4f}"
    step(at, "T4 Optimize: Ransomware / known / defaults", lambda a: a.button(key="t4_run").click(), chk_c1)
    step(at, "T4 Optimize: Spyware / weak plugin", lambda a: (a.selectbox(key="t4_type").set_value("Spyware"),
         a.selectbox(key="t4_det").set_value(a.selectbox(key="t4_det").options[2]), a.button(key="t4_run").click()), chk_c1)
    step(at, "T4 Optimize: Trojan / LOTO / lambda 0.2, mu 2", lambda a: (a.selectbox(key="t4_type").set_value("Trojan"),
         a.selectbox(key="t4_det").set_value(a.selectbox(key="t4_det").options[1]), a.select_slider(key="t4_lam").set_value(0.2),
         a.select_slider(key="t4_mu").set_value(2.0), a.button(key="t4_run").click()), chk_c1)
    step(at, "T4 Optimize: Ransomware / known / q=0.1", lambda a: (a.selectbox(key="t4_type").set_value("Ransomware"),
         a.selectbox(key="t4_det").set_value(a.selectbox(key="t4_det").options[0]), a.select_slider(key="t4_lam").set_value(0.05),
         a.select_slider(key="t4_mu").set_value(0.5), a.select_slider(key="t4_q").set_value(0.1), a.button(key="t4_run").click()), chk_c1)
    step(at, "T4 use precomputed (q=0.1)", lambda a: a.toggle(key="t4_pre").set_value(True))
    step(at, "T4 use precomputed (defaults, curves)", lambda a: a.select_slider(key="t4_q").set_value(1.0))
    step(at, "T4 Re-run live (from cached)", lambda a: a.button(key="t4_rerun").click(),
         lambda a: (f"t4_pre={a.session_state['t4_pre']}, " + chk_c1(a)))

    # ---- tab 1 precomputed
    step(at, "T1 use precomputed", lambda a: a.toggle(key="t1_pre").set_value(True))
    step(at, "T1 Re-run live (from cached)", lambda a: a.button(key="t1_rerun").click(), lambda a: f"t1_pre={a.session_state['t1_pre']}")

    print("\nsummary")
    print(f"{'action':58s} {'seconds':>8s}  status")
    for label, dt, status, _ in rows:
        print(f"{label:58s} {dt:8.1f}  {status}")
    print(f"\n{len(rows) - len(failures)}/{len(rows)} steps passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
