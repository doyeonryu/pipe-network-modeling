"""
==========================
File: code/run/single_pipe.py
- 통일안 단일관 (J1 - C1 - J2 - C2 - O1) 을 SWMM 방식 후방 Euler FDM 으로 계산하는 실행 파일
- 단면 2 개 (BOX, CIRCULAR) x 모델 3 개 (KINEMATIC, DIFFUSIVE, DYNAMIC) = 6 경우

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
조건 (통일안 = 실행 인자의 기본값)
- 노드: J1 (Z 0.30 m, 외부 유입), J2 (Z 0.15 m, 정션), O1 (Z 0.00 m, 방류구 FREE)
- 링크: C1, C2 각 300 m, S0 = 0.0005, n = 0.013, 링크마다 5 구간 (Δx = 60 m)
- 단면: Box 1.0 x 1.0 m / 원형 D = 1.0 m
- 유입: Q_in = 0.01 + 0.2·sin(πt/3600) (0 ≤ t ≤ 3600 s), 이후 0.01 m³/s
- 초기: 기저유량 0.01 m³/s 등류, Δt = 10 s, 7200 s
- Newton: |δH| ≤ 0.001524 m, 최대 8 회, 차분 자코비안 (열 묶음), 감쇠 없음

==========================
구성
- parse_args(argv)                              : 실행 인자 (단면 · 관 · 유입 · 격자 · 시간 · 모델, 기본값 = 통일안)
- make_net(section, a)                          : 실행 인자 -> 단면, 노드 · 링크 표, 격자
- make_inflow(a)                                : 실행 인자 -> 유입 값 dict(q_base, q_amp, t_in)
- simulate(section, model, a)                   : 한 경우 계산 (격자, 초기 조건, 유입, run)
- report(section, model, net, sec, out, a)      : 결과 출력 (등류 검증 포함)
- section_note(section, a)                      : 단면 치수 표시 (그림 제목용)
- inflow_note(a)                                : 유입 표시 (그림 제목용)
- plot(section, model, net, out, a)             : 한 경우의 수문곡선 · 수심 분포 그림
- plot_all(results, a)                          : 6 경우 유출 수문곡선 비교 그림 (단면별 패널)
- plot_jacobian(section, model, a)              : 자코비안 패턴 그림
- main(argv)                                    : 실행 순서

==========================
실행 예시

cd code
python run/single_pipe.py                                                             # 6 경우 계산, 비교 그림 1장 (Box · 원형 패널, --all 과 동일)
python run/single_pipe.py --section BOX/CIRCULAR --model KINEMATIC/DIFFUSIVE/DYNAMIC  # 단면 1개, 모델 1개 계산, 그림 (하나만 주면 나머지는 모두)
python run/single_pipe.py --steady                                                    # 등류 검증 (Kinematic)
python run/single_pipe.py --section CIRCULAR --D 1.2 --n 0.015                        # 지름 · 조도 바꿔 원형관 계산
python run/single_pipe.py --all --dt 5 --n-seg 10                                     # Δt 5 s, Δx 30 m 로 6 경우
python run/single_pipe.py --t-in 300 --no-inertial-damping                            # 5 분 사인 유입, 관성 감쇠 끔 (SWMM NONE)
python run/single_pipe.py -h                                                          # 인자 목록

==========================
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # (single 패키지)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from single import config
from single.config import result_path
from single.section import make_section, normal_depth
from single.network import build_network, residual, bar_area, jac_pattern
from single.boundary import qext_at, initial_state
from single.solver import column_groups, fd_jacobian
from single.simulate import run

_FONTS = {f.name for f in font_manager.fontManager.ttflist} # 설치된 글꼴
plt.rcParams["font.family"] = next((f for f in ("Pretendard", "Malgun Gothic") if f in _FONTS), "DejaVu Sans") # 그래프 한글: 설치된 첫 글꼴
plt.rcParams["axes.unicode_minus"] = False

# 통일안 입력 (실행 인자의 기본값)
SECTIONS = {"BOX": "box", "CIRCULAR": "circle"} # 단면 이름 -> make_section 의 shape
MODELS = ["KINEMATIC", "DIFFUSIVE", "DYNAMIC"]
COLORS = {"KINEMATIC": "tab:blue", "DIFFUSIVE": "tab:orange", "DYNAMIC": "tab:green"} # 모델별 선 색 (tab10)
STYLES = {"KINEMATIC": "-", "DIFFUSIVE": "--", "DYNAMIC": "-"} # 모델별 선 모양: DIFFUSIVE 와 DYNAMIC 이 거의 같아 겹치므로 DIFFUSIVE 를 점선으로 위에
INFLOW_COLOR = "tab:gray" # 유입 선 색 (tab10)
B, HB, D = 1.0, 1.0, 1.0 # Box 폭 · 높이, 원형 지름 [m]
LENGTH, N_MAN, S0 = 300.0, 0.013, 0.0005 # 링크 하나 길이 [m], Manning n, 경사
Q_BASE, Q_AMP, T_IN = 0.01, 0.2, 3600.0 # 유입: 기저유량, 사인 진폭 [m³/s], 지속 시간 [s]
N_SEG = 5 # 링크마다 구간 수 -> Δx = 60 m
DT, T_END = 10.0, 7200.0 # Δt, 계산 시간 [s]


def parse_args(argv=None):
    """
    Function: parse_args
        - 실행 인자: 단면 · 관 · 유입 · 격자 · 시간 · 모델 (주지 않으면 통일안 기본값)
    Parameters:
        - argv: 인자 list (None 이면 명령줄)
    Returns:
        - a: 실행 인자
    """
    p = argparse.ArgumentParser()
    # 단면
    p.add_argument("--section", choices=list(SECTIONS), default=None, help="단면 모양 (없으면 BOX, CIRCULAR 모두)")
    p.add_argument("--B", type=float, default=B, help="Box 폭 [m]")
    p.add_argument("--Hb", type=float, default=HB, help="Box 높이 [m]")
    p.add_argument("--D", type=float, default=D, help="원형 지름 [m]")
    # 관
    p.add_argument("--length", type=float, default=LENGTH, help="링크 하나 길이 [m] (C1 = C2)")
    p.add_argument("--n", type=float, default=N_MAN, help="Manning 조도계수")
    p.add_argument("--S0", type=float, default=S0, help="관 경사 (O1 관저고 0 기준으로 J2, J1 관저고 계산)")
    # 유입
    p.add_argument("--q-base", type=float, default=Q_BASE, help="기저유량 [m³/s] (초기 등류 유량)")
    p.add_argument("--q-amp", type=float, default=Q_AMP, help="사인 진폭 [m³/s] (첨두 q-base + q-amp)")
    p.add_argument("--t-in", type=float, default=T_IN, help="유입 지속 시간 [s]")
    # 격자 · 시간
    p.add_argument("--n-seg", type=int, default=N_SEG, help="링크마다 구간 수 (Δx = length / n-seg)")
    p.add_argument("--dt", type=float, default=DT, help="Δt [s]")
    p.add_argument("--t-end", type=float, default=T_END, help="계산 시간 [s]")
    # 모델 · 실행
    p.add_argument("--model", choices=MODELS, default=None, help="모델 (없으면 3개 모두)")
    p.add_argument("--all", action="store_true", help="단면 2 x 모델 3 = 6 경우 (인자 없이 실행한 것과 같음)")
    p.add_argument("--steady", action="store_true", help="등류 검증 (Kinematic, 유입 일정)")
    p.add_argument("--q-steady", type=float, default=None, help="등류 검증 유입 [m³/s] (기본 q-base + q-amp)")
    p.add_argument("--no-inertial-damping", action="store_true",
                   help="관성 항 σ 감쇠 끔 (SWMM NONE, 기본은 켬 = PARTIAL)")
    a = p.parse_args(argv)
    if a.q_steady is None:
        a.q_steady = a.q_base + a.q_amp
    return a


def make_net(section, a):
    """
    Function: make_net
        - 실행 인자로 단면, 노드 · 링크 표를 만들고 격자로 바꿈
        - 관저고: O1 = 0, J2 = S0·L, J1 = 2·S0·L (통일안 0.30 / 0.15 / 0.00 m)
    Parameters:
        - section: 단면 이름 (BOX / CIRCULAR)
        - a: 실행 인자
    Returns:
        - net: build_network 결과
        - sec: 단면 정보
    """
    sec = make_section(SECTIONS[section], D=a.D, B=a.B, Hb=a.Hb)
    dz = a.S0 * a.length
    nodes = {
        "J1": dict(kind="JUNCTION", z=2.0 * dz, inflow=True), # 외부 유입 Q_in
        "J2": dict(kind="JUNCTION", z=dz, inflow=False),
        "O1": dict(kind="OUTFALL", z=0.0, inflow=False), # 방류구 (FREE)
    }
    links = {
        "C1": dict(up="J1", dn="J2", length=a.length, sec=sec, n=a.n),
        "C2": dict(up="J2", dn="O1", length=a.length, sec=sec, n=a.n),
    }
    return build_network(nodes, links, a.n_seg), sec


def make_inflow(a):
    """
    Function: make_inflow
        - 실행 인자 -> q_in 의 값 dict (qext_at 에 넘김)
    Parameters:
        - a: 실행 인자
    Returns:
        - inflow: dict(q_base, q_amp, t_in)
    """
    return dict(q_base=a.q_base, q_amp=a.q_amp, t_in=a.t_in)


def simulate(section, model, a):
    """
    Function: simulate
        - 한 경우를 0 -> t_end 까지 계산 (초기: 기저유량 등류)
        - 등류 검증이면 유입을 q_steady 로 일정하게 둠
    Parameters:
        - section, model: 단면, 모델 이름
        - a: 실행 인자
    Returns:
        - net, sec: 격자, 단면 정보
        - out: run 결과 + 관축 위치 x
    """
    net, sec = make_net(section, a)
    inflow = make_inflow(a)
    ts = np.arange(0.0, a.t_end + 0.5 * a.dt, a.dt)
    Q0, Y0 = initial_state(net, qext_at(net, 0.0, inflow))
    if a.steady:
        qext = lambda t: np.where(net["inflow"], a.q_steady, 0.0) # 유입 일정
    else:
        qext = lambda t: qext_at(net, t, inflow)
    out = run(net, model, qext, ts, Q0, Y0)
    out["x"] = np.concatenate([[0.0], np.cumsum(net["dx"])])
    return net, sec, out


def report(section, model, net, sec, out, a):
    """
    Function: report
        - 유입 · 유출 첨두, 최대 수심, 체적 · 연속오차, Newton 반복 출력
        - 등류 검증이면 마지막 시각 노드 수심을 Y_N(q_steady) 과 비교
    Parameters:
        - section, model: 단면, 모델 이름
        - net, sec: 격자, 단면 정보
        - out: simulate 결과
        - a: 실행 옵션
    """
    t, Qi, Qo = out["t"], out["Q_in"], out["Q_out"]
    it = out["iters"][1:]
    print(f"\n[{section} / {model}]  구간 {net['nL']} 개 (Δx = {net['dx'][0]:.0f} m), 노드 {net['nN']} 개, Δt = {a.dt:g} s"
          + ("  (등류 검증)" if a.steady else ""))
    print(f"  유입 첨두  {Qi.max():.4f} m³/s at {t[Qi.argmax()] / 60:.1f} min")
    print(f"  유출 첨두  {Qo.max():.4f} m³/s at {t[Qo.argmax()] / 60:.1f} min  (방류구 O1 로 들어가는 유량)")
    print(f"  최대 수심  {out['Y'].max():.4f} m  ({out['Y'].max() / sec['y_full'] * 100:.0f} % of 관 높이)")
    print(f"  체적       유입 {out['V_in']:.2f} + 처음 저류 {out['V0']:.2f} = 유출 {out['V_out']:.2f}"
          f" + 끝 저류 {out['V_end']:.2f} m³  -> 연속오차 {out['mass_err']:.3f} %")
    if model != "KINEMATIC":
        print(f"  Newton     평균 {it.mean():.2f} 회, 최대 {it.max()} 회, 미수렴 {out['fail']} 단계")
    if a.steady:
        y_n = normal_depth(a.q_steady, sec, a.n, a.S0)
        y_num = out["Y"][-1]
        print(f"  등류 검증  Y_N({a.q_steady:.2f}) = {y_n:.4f} m, 최대 차이 {np.max(np.abs(y_num - y_n)) / y_n * 100:.2f} %")
        print("             x [m] " + "".join(f"{v:8.0f}" for v in out["x"]))
        print("             계산  " + "".join(f"{v:8.4f}" for v in y_num))


def section_note(section, a):
    """단면 치수 표시 (그림 제목용): Box B 1 x Hb 1 m / Circular D 1 m"""
    return f"B {a.B:g} x Hb {a.Hb:g} m" if section == "BOX" else f"D {a.D:g} m"


def inflow_note(a):
    """유입 표시 (그림 제목용): 사인 첨두 또는 등류 검증 일정 유입"""
    return f"steady inflow {a.q_steady:g} m³/s" if a.steady else f"inflow SIN, peak {a.q_base + a.q_amp:g} m³/s"


def plot(section, model, net, out, a):
    """
    Function: plot
        - 유입 · 유출 수문곡선과 시각별 노드 수심 분포 그림
        - 저장: output/single/single_[steady_]{단면}_{모델}_{시각}.png
    Parameters:
        - section, model: 단면, 모델 이름
        - net: 격자
        - out: simulate 결과
        - a: 실행 옵션
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(out["t"] / 3600, out["Q_in"], color=INFLOW_COLOR, lw=1.2, label="Inflow (J1)")
    ax1.plot(out["t"] / 3600, out["Q_out"], color=COLORS[model], lw=2, label="Outflow (into O1)")
    ax1.set_xlabel("Time [h]"); ax1.set_ylabel("Flow [m³/s]"); ax1.grid(alpha=0.3); ax1.legend()
    ax1.set_title("Inflow / outflow hydrographs")
    times = [th for th in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0) if th * 3600 <= a.t_end]
    colors = [f"C{i}" for i in range(len(times))] # tab10 순서
    for th, c in zip(times, colors):
        k = int(round(th * 3600 / a.dt))
        ax2.plot(out["x"], out["Y"][k], "o-", color=c, ms=4, label=f"t = {th:g} h")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("Node depth Y [m]"); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    ax2.set_title("Depth profiles")
    fig.suptitle(f"Single pipe | {section} | {model} ({section_note(section, a)}, {inflow_note(a)}, Δx = {net['dx'][0]:.0f} m, Δt = {a.dt:g} s)", fontweight="bold")
    fig.tight_layout()
    tag = "steady_" if a.steady else ""
    out_png = result_path("single", f"single_{tag}{section.lower()}_{model.lower()}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_all(results, a):
    """
    Function: plot_all
        - 6 경우의 유출 수문곡선을 단면별 패널로 비교 (모델은 색으로 구분)
        - 저장: output/single/single_outflow_all_{시각}.png
    Parameters:
        - results: {(단면, 모델): simulate 결과}
        - a: 실행 인자
    """
    sections = list(dict.fromkeys(sec for sec, _ in results))
    models = list(dict.fromkeys(mod for _, mod in results))
    fig, axes = plt.subplots(1, len(sections), figsize=(6 * len(sections), 4.8), sharey=True, squeeze=False)
    for ax, section in zip(axes[0], sections):
        out0 = results[(section, models[0])]
        ax.plot(out0["t"] / 3600, out0["Q_in"], color=INFLOW_COLOR, lw=1.2, label="Inflow")
        for model in models:
            out = results[(section, model)]
            ax.plot(out["t"] / 3600, out["Q_out"], color=COLORS[model], lw=1.8, ls=STYLES[model], zorder=3 if model == "DIFFUSIVE" else 2, label=model)
        ax.set_title(f"{section} ({section_note(section, a)})"); ax.set_xlabel("Time [h]"); ax.grid(alpha=0.3); ax.legend()
    axes[0][0].set_ylabel("Flow [m³/s]")
    fig.suptitle(f"Single pipe | outflow, {len(results)} cases ({inflow_note(a)}, Δx = {a.length / a.n_seg:g} m, Δt = {a.dt:g} s)", fontweight="bold")
    fig.tight_layout()
    out_png = result_path("single", "single_outflow_all.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nsaved: {out_png}")


def plot_jacobian(section, model, a):
    """
    Function: plot_jacobian
        - 자코비안 J (통일안 21 x 21) 의 0 이 아닌 칸 그림 (첫 시간 단계의 초기 상태에서)
        - 저장: output/single/single_jacobian_{단면}_{모델}_{시각}.png
    Parameters:
        - section, model: 단면, 모델 이름 (DIFFUSIVE / DYNAMIC)
        - a: 실행 인자
    """
    net, _ = make_net(section, a)
    inflow = make_inflow(a)
    nN = net["nN"]
    Q0, Y0 = initial_state(net, qext_at(net, 0.0, inflow))
    U0 = np.concatenate([net["z"] + Y0, Q0])
    A_bar = bar_area(net, U0[:nN])
    fun = lambda V: residual(net, model, V, U0, A_bar, qext_at(net, a.dt, inflow), a.dt)
    pattern = jac_pattern(net)
    J = fd_jacobian(fun, U0, fun(U0), column_groups(pattern), pattern)
    nz = np.abs(J) > 1e-10 * np.abs(J).max()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.spy(nz, markersize=8, color="tab:blue")
    ax.set_xticks(range(len(U0)))
    ax.set_xticklabels([f"H {nm}" for nm in net["names"]] + [f"Q {s}" for s in net["links"]], rotation=90, fontsize=6)
    ax.set_yticks(range(len(U0)))
    ax.set_yticklabels([f"Node eq. {nm}" for nm in net["names"]] + [f"Link eq. {s}" for s in net["links"]], fontsize=6)
    ax.set_title(f"Single pipe | Jacobian J | {section} | {model} ({section_note(section, a)}, nonzero {nz.sum()} / {nz.size})", fontsize=10)
    fig.tight_layout()
    out_png = result_path("single", f"single_jacobian_{section.lower()}_{model.lower()}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def main(argv=None):
    """
    Function: main
        - 실행 순서: 옵션 -> 계산 -> 결과 출력 -> 그림 저장
        - 단면 · 모델을 주지 않으면 (또는 --all) 6 경우 계산 -> 비교 그림 1장 (Box · 원형 패널)
        - 단면이나 모델을 주면 그 경우들만 계산 -> 경우별 그림, 한 경우 (Kinematic 제외) 면 자코비안 그림도
        - --steady: Kinematic 등류 검증
    Parameters:
        - argv: 인자 list (None 이면 명령줄)
    """
    a = parse_args(argv)
    config.INERTIAL_DAMPING = not a.no_inertial_damping
    print(f"[관성 감쇠] {'켬 (SWMM PARTIAL)' if config.INERTIAL_DAMPING else '끔 (SWMM NONE)'}")
    every = not a.steady and (a.all or (a.section is None and a.model is None)) # 6 경우 비교 그림만
    sections = list(SECTIONS) if a.all or a.section is None else [a.section]
    models = ["KINEMATIC"] if a.steady else (MODELS if a.all or a.model is None else [a.model])
    results = {}
    for section in sections:
        for model in models:
            net, sec, out = simulate(section, model, a)
            report(section, model, net, sec, out, a)
            results[(section, model)] = out
            if not every:
                plot(section, model, net, out, a)
    if every:
        plot_all(results, a)
    elif len(results) == 1 and models[0] != "KINEMATIC":
        plot_jacobian(sections[0], models[0], a)

if __name__ == "__main__":
    main()
