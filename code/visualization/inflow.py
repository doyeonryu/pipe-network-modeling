"""
==========================
File: code/visualization/inflow.py
- 계산에 넣는 유입 조건 그림: 단일관 · 관망 사인 유입, 관망 강우 · 소유역 유출
- 값은 실행 파일 (run/single_pipe.py, run/pipe_network.py) 의 입력 표와 함수를 그대로 가져다 씀

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
그림 (output/inflow/, 이름 끝에 _{시각})
- inflow_single_sin       : 단일관 J1 사인 유입 Q_in = 0.01 + 0.2·sin(πt/3600) (2 시간)
- inflow_network_sin      : 관망 J1 · J2 · J3 사인 유입 (12 시간)
- inflow_network_rainfall : 위 = 강우 (10 분 강우량), 아래 = J1 · J2 · J3 유입 (소유역 S1 ~ S3 유출 + 기저유량) (16 시간)
- 노드 유입은 소유역 (외부) 에서 노드로 바로 들어오는 양만 (앞 관에서 오는 물은 관망 계산 결과)
- J1 · J2 유입은 같은 값이라 겹침: 위에 그리는 J2 를 점선으로 해 아래 J1 도 보이게 함

==========================
실행 예시

cd code
python visualization/inflow.py                  # 그림 3장 모두
python visualization/inflow.py --only RAINFALL  # 관망 강우 그림만 (SIN: 사인 그림 2장)

===========================
"""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE) # (single, network 패키지)
sys.path.insert(0, os.path.join(CODE, "run")) # (single_pipe, pipe_network 실행 파일의 입력 표)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import single_pipe as sp
import pipe_network as pn
from single.config import result_path
from single.boundary import q_in
from network.runoff import read_rainfall

BASE_COLOR = "tab:gray" # 기저유량 선 색 (tab10)
NODE_COLORS = {"J1": "tab:blue", "J2": "tab:orange", "J3": "tab:green"} # 노드별 선 색 (tab10)
NODE_STYLES = {"J1": "-", "J2": "--", "J3": "-"} # 노드별 선 모양 (J1 = J2 라 위에 그리는 J2 를 점선으로)
RAIN_COLOR = "tab:blue" # 강우 막대 색 (tab10)
STEP = 60.0 # 그림 시각 간격 [s]


def save(fig, name):
    """그림 저장 -> output/inflow/{name}_{시각}.png"""
    fig.tight_layout()
    out_png = result_path("inflow", f"{name}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved: {out_png}")


def plot_single_sin():
    """
    Function: plot_single_sin
        - 단일관 J1 사인 유입 (single_pipe 기본값: q_base, q_amp, t_in, t_end)
    """
    a = sp.parse_args([])
    t = np.arange(0.0, a.t_end + STEP / 2, STEP)
    Q = np.array([q_in(tk, a.q_base, a.q_amp, a.t_in) for tk in t])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t / 3600, Q, color=NODE_COLORS["J1"], lw=2, label="J1 inflow")
    ax.axhline(a.q_base, color=BASE_COLOR, lw=1, ls=":", label=f"Baseflow {a.q_base:g} m³/s")
    ax.set_xlabel("Time [h]"); ax.set_ylabel("Flow [m³/s]"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Inflow | Single pipe | SIN (J1, peak {a.q_base + a.q_amp:g} m³/s at {a.t_in / 2 / 60:g} min)",
                 fontweight="bold")
    save(fig, "inflow_single_sin")


def plot_network_sin():
    """
    Function: plot_network_sin
        - 관망 J1 · J2 · J3 사인 유입 (pipe_network INFLOWS)
    """
    t = np.arange(0.0, pn.T_END + STEP / 2, STEP)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nm, q in pn.INFLOWS.items():
        Q = np.array([q_in(tk, **q) for tk in t])
        ax.plot(t / 3600, Q, color=NODE_COLORS[nm], lw=1.8, ls=NODE_STYLES[nm], label=f"{nm} inflow (peak {Q.max():g} m³/s)")
    ax.set_xlabel("Time [h]"); ax.set_ylabel("Flow [m³/s]"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Inflow | Pipe network | SIN (J1, J2, J3, {pn.T_IN / 3600:g} h event)", fontweight="bold")
    save(fig, "inflow_network_sin")


def plot_network_rainfall():
    """
    Function: plot_network_rainfall
        - 위: 강우 (10 분 강우량 [mm]), 아래: J1 · J2 · J3 유입 = 소유역 유출 + 기저유량
        - 소유역 유출은 pipe_network.make_inflow 그대로 (SWMM 비선형 저류지 + Modified Green-Ampt)
    """
    a = pn.parse_args([])
    runoff = pn.make_inflow(a) # a.t_end 도 정함 (강우 기록 + 2 시간)
    t_rain, rain, info = read_rainfall(a.rain)
    step = info["step"]
    t = np.arange(0.0, a.t_end + STEP / 2, STEP)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    ax1.bar((t_rain + step / 2) / 3600, rain * step * 1000, width=step / 3600 * 0.9, color=RAIN_COLOR)
    ax1.invert_yaxis() # 강우는 위에서 아래로 (수문곡선 관례)
    ax1.set_ylabel(f"Rain [mm / {step / 60:g} min]"); ax1.grid(alpha=0.3)
    ax1.set_title(f"Total {info['total_mm']:.0f} mm, max {info['peak_mm']:.1f} mm / {step / 60:g} min")
    for sc_name, sc in pn.SUBCATCHMENTS.items():
        nm = sc["outlet"]
        Q = pn.INFLOWS[nm]["q_base"] + np.interp(t, *runoff["series"][nm])
        ax2.plot(t / 3600, Q, color=NODE_COLORS[nm], lw=1.8, ls=NODE_STYLES[nm],
                 label=f"{nm} inflow ({sc_name} runoff + baseflow, peak {Q.max():.3f} m³/s)")
    ax2.set_xlabel(f"Time [h] (0 = {info['start']:%Y-%m-%d %H:%M})"); ax2.set_ylabel("Flow [m³/s]")
    ax2.grid(alpha=0.3); ax2.legend()
    ax2.set_title("Inflow to J1, J2, J3 (from subcatchments)")
    fig.suptitle("Inflow | Pipe network | RAINFALL (2022-08-08)", fontweight="bold")
    save(fig, "inflow_network_rainfall")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=str.upper, choices=["SIN", "RAINFALL"], default=None,
                   help="그림 고르기 (없으면 모두)")
    a = p.parse_args(argv)
    if a.only in (None, "SIN"):
        plot_single_sin()
        plot_network_sin()
    if a.only in (None, "RAINFALL"):
        plot_network_rainfall()


if __name__ == "__main__":
    main()
