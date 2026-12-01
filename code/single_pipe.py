"""
==========================
File: sve_network/code/single_pipe.py
- 1D Saint-Venant 단일관 (노드 - 링크 - 노드) 을 SWMM 방식 후방 오일러 FDM 으로 푸는 코드
- 기호 · 식 번호는 SWMM Reference Manual Vol. II (Rossman, 2017) 와 같게 씀
- 단면 2개 (CIRCULAR, BOX) × 모델 3개 (KINEMATIC, DIFFUSIVE, DYNAMIC) = 6 옵션

Date: 2026.12.01
Author: 유도연
Class: 관망모델링

===========================
문제
- 직렬 관로 J1 – C1 – J2 – C2 – O1 (총 600 m) 에 사인형 유입이 들어올 때 유량 · 수심의 시간 변화
- 지배방정식: 1D Saint-Venant 방정식 (연속식 + 운동량식)
    ∂A/∂t + ∂Q/∂x = 0
    ∂Q/∂t + ∂(Q²/A)/∂x + gA·∂H/∂x + gA·S_f = 0

===========================
기본 조건
- 노드: J1 (유입노드, Z = 0.30 m), J2 (통과노드, Z = 0.15 m, 외부 유입 없음), O1 (방류구, Z = 0.00 m)
- 링크: C1 (J1 -> J2), C2 (J2 -> O1), 각 300 m, 경사 S0 = 0.0005, Manning n = 0.013
- 단면: 원형관 D = 1.0 m / Box관 폭 b = 1.0 m × 높이 1.0 m
- 격자: 링크마다 N_SEG = 5 구간 -> Δx = 60 m, 내부 격자점은 통과노드 (ASN = 0)
- 미지수: U = [H 11개 (J1, C1_n01 … C1_n04, J2, C2_n01 … C2_n04, O1), Q 10개 (C1_s01 … C2_s05)] = 21개
- 유입: Q_in(t) = Q0 + QP·sin(πt / T_IN) = 0.01 + 0.2·sin(πt / 3600)  (0 ≤ t ≤ 3600 s, 첨두 0.21 m³/s), 그 뒤 Q0
- 초기조건: 기저유량 Q0 = 0.01 m³/s 의 등류
- 하류: 자유 유출, 방류구 수심 = min(Yc, YN)
- 시간: Δt = 10 s, 계산 시간 T_END = 7200 s
- Newton: 수두 허용오차 0.005 ft = 0.001524 m, 최대 8회, 차분 섭동 h = 10⁻⁷·max(1, |x|)

============================
SWMM 차분 식 (후방 오일러, 모든 값을 t+Δt 에서 평가)
- 링크식 (식 3-14): c1·(Q - Qᵗ) + Q·ΔQ_friction - c2·ΔQ_inertia - ΔQ_pressure = 0
    ΔQ_inertia  = σ·[2Ū·(Ā - Āᵗ) + Ū²·(A2 - A1)·Δt / L]          (식 3-14a)
    ΔQ_pressure = -g·Ā′·(H2 - H1)·Δt / L                          (식 3-14b)
    ΔQ_friction = g·n²·|Ū|·Δt / R̄′^(4/3)                           (식 3-14c)
    Ā′ = A1 + σ·(Ā - A1),  R̄′ = R1 + σ·(R̄ - R1)                    (식 3-19, 3-20)
    DYNAMIC: c1 = c2 = 1,  DIFFUSIVE: c1 = c2 = 0
- 노드식 (식 3-15a): A_S·(H - Hᵗ) - Δt·ΣQ = 0,  A_S = max(1.167, A_SN + ΣA_SL)
- 방류구 (식 3-15b): H = Z + min(Yc, YN)
- 운동파 (식 4-8): β·Ψ(A2) + C1·A2 + C2 = 0
    C1 = L / Δt,  C2 = -(L / Δt)·A2ᵗ - Q1,  β = √S0 / n,  Ψ = A·R^(2/3)
- DIFFUSIVE · DYNAMIC 는 21개 식을 Newton-Raphson 으로 한꺼번에 풂 (차분 자코비안)

============================
실행 예시
cd sve_network/code
python single_pipe.py # BOX / DYNAMIC
python single_pipe.py --section CIRCULAR --model KINEMATIC
python single_pipe.py --all # 단면 2 × 모델 3 = 6 옵션
python single_pipe.py --steady # 검증: 첨두 유량 일정 유입 -> 정상 수면곡선과 비교

============================
결과 (terminal 출력 결과)
[BOX / DYNAMIC]  링크 10개 (Δx = 60.0 m), 노드 11개, Δt = 10 s
  유입 첨두  0.2100 m³/s at 30.0 min
  유출 첨두  0.1991 m³/s at 39.5 min  (방류구 O1 로 들어가는 유량)
  최대 수심  0.3367 m  (34 % of Yfull)
  체적       유입 530.36 + 처음 저류 28.35 = 유출 529.78 + 범람 0.00 + 끝 저류 28.17 m³  -> 연속오차 0.136 % (SWMM 식)
  Newton     평균 1.33회, 최대 2회, 미수렴 0단계
  saved: sve_network/result/03_pipe_fdm_BOX_DYNAMIC.png
  saved: sve_network/result/03_pipe_fdm_jacobian_BOX_DYNAMIC.png

============================
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import result_path
from section import make_section, normal_depth, gvf_profile
from boundary import outfall_depth, initial_state
from network import build_network, residual, bar_area
from solver import fd_jacobian
from run import run

plt.rcParams["font.family"] = "Pretendard" # 그래프 글꼴
plt.rcParams["axes.unicode_minus"] = False

# 변수 설정 (SI)
SECTIONS = ["CIRCULAR", "BOX"] # 계산할 단면
MODELS = ["KINEMATIC", "DIFFUSIVE", "DYNAMIC"] # 계산할 모델
L_TOTAL, S0, N_MAN = 600.0, 0.0005, 0.013 # 전체 길이 [m], 관 경사, Manning n
Z_IN, Z_OUT = 0.30, 0.00 # 유입노드 · 방류구 관저고 [m]
Z_J2 = Z_IN - S0 * L_TOTAL / 2 # 통과노드 J2 관저고 = 0.15 m (경사 0.0005)
D, B, Y_BOX = 1.0, 1.0, 1.0 # 원형관 D, Box관 폭 b · 높이 [m]
Q0, QP = 0.01, 0.2 # 기저 유량, 사인 유입 진폭 [m³/s] (첨두 Q0 + QP = 0.21)
T_IN, T_END = 3600.0, 7200.0 # 유입 지속 · 계산 시간 [s]
NODES = { # 노드 표: 종류, 관저고 Z, 외부 유입
    "J1": dict(kind="JUNCTION", z=Z_IN, inflow=True), # 유입노드 (외부 유입 Q_in)
    "J2": dict(kind="JUNCTION", z=Z_J2, inflow=False), # 통과노드 (J1 과 같은 정션 속성, 외부 유입 없음)
    "O1": dict(kind="OUTFALL", z=Z_OUT, inflow=False), # 방류구
}
LINKS = { # 링크 표: 상류 · 하류 노드, 길이
    "C1": dict(up="J1", dn="J2", length=L_TOTAL / 2),
    "C2": dict(up="J2", dn="O1", length=L_TOTAL / 2),
}
N_SEG = 5 # 링크마다 구간 수 N -> Δx = 300/5 = 60 m
DT = 10.0 # Δt [s]
FT = 0.3048
HEAD_TOL = 0.005 * FT # 수두 허용오차 0.001524 m (p.47)
MAX_TRIALS = 8 # 최대 반복 (p.47)
FD_EPS = 1e-7 # 차분 섭동 h = 10⁻⁷·max(1, |x|)


def parse_args():
    """
    파라미터 설정: 단면, 모델, 6 옵션 전체, 정상류 검증, Δt
    """
    p = argparse.ArgumentParser()
    p.add_argument("--section", choices=SECTIONS, default="BOX", help="단면")
    p.add_argument("--model", choices=MODELS, default="DYNAMIC", help="모델")
    p.add_argument("--all", action="store_true", help="단면 2 × 모델 3 = 6 옵션 모두")
    p.add_argument("--steady", action="store_true", help="검증: 첨두 유량 Q0 + QP 일정 유입")
    p.add_argument("--dt", type=float, default=DT, help="Δt [s]")
    return p.parse_args()


def make_sec(section):
    """
    Function: make_sec
        - 단면 이름으로 단면 정보를 만드는 함수 (원형관 D, Box관 b × 높이)
    Parameters:
        - section: "CIRCULAR" / "BOX"
    Returns:
        - sec: 단면 정보 (section.make_section)
    """
    if section == "CIRCULAR":
        return make_section("circle", D=D)
    return make_section("box", B=B, Hb=Y_BOX)


def qin(t, a):
    """
    Function: qin
        - 상류 유입 수문곡선
        - Q_in(t) = Q0 + QP·sin(πt/T_IN) (0 ≤ t ≤ T_IN, 첨두 0.21 m³/s), 그 뒤 Q0
        - --steady 면 Q0 + QP 일정
    Parameters:
        - t: 시각 [s]
        - a: parse_args의 파라미터
    Returns:
        - Q_in: 유입 유량 [m³/s]
    """
    if a.steady:
        return Q0 + QP
    return Q0 + (QP * math.sin(math.pi * t / T_IN) if 0.0 <= t <= T_IN else 0.0)


def qext_at(net, t, a):
    """
    Function: qext_at
        - 노드별 외부 유입 배열을 만드는 함수 (유입노드에만 Q_in(t))
    Parameters:
        - net: build_network 결과
        - t: 시각 [s]
        - a: parse_args의 파라미터
    Returns:
        - Qext: 노드별 외부 유입 [m³/s]
    """
    return np.where(net["inflow"], qin(t, a), 0.0)


def simulate(section, model, a):
    """
    Function: simulate
        - 한 옵션(단면, 모델)을 t = 0 -> T_END 까지 계산하는 함수 (계산은 run.run)
        - 초기조건: 기저유량 Q0 등류 (boundary.initial_state)
    Parameters:
        - section: 단면 이름
        - model: 모델 이름
        - a: parse_args의 파라미터
    Returns:
        - net: build_network 결과
        - sec: 단면 정보
        - out: 시계열 dict (run.run 결과 + 관축 위치 x)
    """
    sec = make_sec(section)
    net = build_network(NODES, LINKS, N_SEG, sec, N_MAN)
    ts = np.arange(0.0, T_END + 0.5 * a.dt, a.dt)
    Q0_links, Y0 = initial_state(net, np.where(net["inflow"], Q0, 0.0))
    out = run(net, model, lambda t: qext_at(net, t, a), ts, Q0_links, Y0, HEAD_TOL, MAX_TRIALS, FD_EPS)
    out["x"] = np.concatenate([[0.0], np.cumsum(net["dx"])])
    return net, sec, out


def report(section, model, net, sec, out, a):
    """
    Function: report
        - 방류구 첨두 · 첨두 시각 · 최대 수심 · 연속오차 · Newton 반복을 출력하는 함수
        - --steady 면 정상 해 (등류 또는 점변류 수면곡선) 와 비교
    Parameters:
        - section, model: 단면, 모델 이름
        - net: build_network 결과
        - sec: 단면 정보
        - out: simulate 결과
        - a: parse_args의 파라미터
    """
    t, Qi, Qo = out["t"], out["Q_in"], out["Q_out"]
    it = out["iters"][1:]
    print(f"\n[{section} / {model}]  링크 {net['nL']}개 (Δx = {net['dx'][0]:.1f} m), "
          f"노드 {net['nN']}개, Δt = {a.dt:g} s" + ("  (steady)" if a.steady else ""))
    print(f"  유입 첨두  {Qi.max():.4f} m³/s at {t[Qi.argmax()] / 60:.1f} min")
    print(f"  유출 첨두  {Qo.max():.4f} m³/s at {t[Qo.argmax()] / 60:.1f} min  (방류구 O1 로 들어가는 유량)")
    print(f"  최대 수심  {out['Y'].max():.4f} m  ({out['Y'].max() / sec['y_full'] * 100:.0f} % of Yfull)")
    print(f"  체적       유입 {out['V_in']:.2f} + 처음 저류 {out['V0']:.2f} = 유출 {out['V_out']:.2f} + 범람 {out['V_flood']:.2f}"
          f" + 끝 저류 {out['V_end']:.2f} m³  -> 연속오차 {out['mass_err']:.3f} % (SWMM 식)")
    if model != "KINEMATIC":
        print(f"  Newton     평균 {it.mean():.2f}회, 최대 {it.max()}회, 미수렴 {out['fail']}단계")
    if a.steady:
        y_n = normal_depth(Q0 + QP, sec, N_MAN, S0)
        if model == "KINEMATIC":
            y_ref = np.full(len(out["x"]), y_n)
        else:
            y_end = outfall_depth(Q0 + QP, sec, N_MAN, S0, "free")
            y_ref = gvf_profile(Q0 + QP, sec, N_MAN, S0, L_TOTAL, y_end, out["x"], inertia=(model == "DYNAMIC"))
        y_num = out["Y"][-1]
        print(f"  정상류     최대 차이 {np.max(np.abs(y_num - y_ref) / y_ref) * 100:.2f} %  (YN {y_n:.4f} m)")
        print("             x [m]  " + "".join(f"{v:8.0f}" for v in out["x"]))
        print("             계산   " + "".join(f"{v:8.4f}" for v in y_num))
        print("             기준   " + "".join(f"{v:8.4f}" for v in y_ref))


def plot(section, model, net, sec, out, a):
    """
    Function: plot
        - 유입·유출 수문곡선과 시각별 노드 수심 분포를 그려 상위 폴더의 result 에 PNG로 저장하는 함수
    Parameters:
        - section, model: 단면, 모델 이름
        - net: build_network 결과
        - sec: 단면 정보
        - out: simulate 결과
        - a: parse_args의 파라미터
        - 저장 이름: ../result/03_pipe_fdm_{단면}_{모델}[_steady].png
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(out["t"] / 3600, out["Q_in"], "k--", label="Inflow (J1)")
    ax1.plot(out["t"] / 3600, out["Q_out"], "k-", lw=2, label="Outflow (into O1)")
    ax1.set_xlabel("Time [h]"); ax1.set_ylabel("Flow [m³/s]"); ax1.grid(alpha=0.3); ax1.legend()
    ax1.set_title("Inflow / outflow hydrographs")
    times = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(times)))
    for th, c in zip(times, colors):
        """지정 시각마다 노드 수심 분포를 그린다"""
        k = int(round(th * 3600 / a.dt))
        if k < len(out["t"]):
            ax2.plot(out["x"], out["Y"][k], "o-", color=c, ms=4, label=f"t = {th:g} h")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("Node depth Y [m]"); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    ax2.set_title("Depth profiles")
    fig.suptitle(f"{section} / {model} (Δx = {net['dx'][0]:.0f} m, Δt = {a.dt:g} s)", fontweight="bold")
    fig.tight_layout()
    tag = "_steady" if a.steady else ""
    out_png = result_path(f"03_pipe_fdm_{section}_{model}{tag}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_all(results, a):
    """
    Function: plot_all
        - 6 옵션 유출 수문곡선을 단면별로 비교해 PNG로 저장하는 함수
    Parameters:
        - results: {(단면, 모델): simulate 결과 out}
        - a: parse_args의 파라미터
        - 저장 이름: ../result/03_pipe_fdm_all.png
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    styles = {"DYNAMIC": "-", "DIFFUSIVE": "--", "KINEMATIC": ":"}
    for ax, section in zip(axes, SECTIONS):
        """단면마다 유입과 세 모델의 유출을 한 패널에"""
        out0 = results[(section, "DYNAMIC")]
        ax.plot(out0["t"] / 3600, out0["Q_in"], color="gray", lw=1, label="Inflow")
        for model in MODELS:
            """모델마다 유출 수문곡선을 겹쳐 그린다"""
            out = results[(section, model)]
            ax.plot(out["t"] / 3600, out["Q_out"], "k" + styles[model], lw=1.6, label=model)
        ax.set_title(section); ax.set_xlabel("Time [h]"); ax.grid(alpha=0.3); ax.legend()
    axes[0].set_ylabel("Flow [m³/s]")
    fig.suptitle("Outflow hydrographs, 6 cases (J1 – C1 – J2 – C2 – O1, Δx = 60 m, inflow peak 0.21 m³/s)", fontweight="bold")
    fig.tight_layout()
    out_png = result_path("03_pipe_fdm_all.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nsaved: {out_png}")


def plot_jacobian(section, model, a):
    """
    Function: plot_jacobian
        - 자코비안 J (21 × 21) 의 0 이 아닌 칸을 그려 PNG로 저장하는 함수
        - Q = QP/2 의 등류 상태에서 차분 자코비안을 만듦
    Parameters:
        - section, model: 단면, 모델 이름
        - a: parse_args의 파라미터
        - 저장 이름: ../result/03_pipe_fdm_jacobian_{단면}_{모델}.png
    """
    sec = make_sec(section)
    net = build_network(NODES, LINKS, N_SEG, sec, N_MAN)
    nL, nN = net["nL"], net["nN"]
    yn = normal_depth(0.5 * QP, sec, N_MAN, S0)
    U0 = np.concatenate([net["z"] + yn, np.full(nL, 0.5 * QP)])
    A_bar = bar_area(sec, net, U0[:nN])
    fun = lambda V: residual(sec, net, model, V, U0, A_bar, qext_at(net, 0.0, a), a.dt)
    J = fd_jacobian(fun, U0, fun(U0), FD_EPS)
    nz = np.abs(J) > 1e-10 * np.abs(J).max()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.spy(nz, markersize=8, color="k")
    names = [f"H {nm}" for nm in net["names"]] + [f"Q {s}" for s in net["links"]]
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"Node eq. {nm}" for nm in net["names"]] + [f"Link eq. {s}" for s in net["links"]],
                       fontsize=6)
    ax.set_title(f"Jacobian J ({section} / {model})", fontsize=10)
    fig.tight_layout()
    out_png = result_path(f"03_pipe_fdm_jacobian_{section}_{model}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def main():
    """
    실행 순서: 파라미터 설정 -> 풀이 -> 결과 출력 -> 그래프 저장 (--all 이면 6 옵션)
    """
    a = parse_args()
    if not a.all:
        net, sec, out = simulate(a.section, a.model, a)
        report(a.section, a.model, net, sec, out, a)
        plot(a.section, a.model, net, sec, out, a)
        if a.model != "KINEMATIC" and not a.steady:
            plot_jacobian(a.section, a.model, a)
        return
    results = {}
    for section in SECTIONS:
        """단면 2개 × 모델 3개 = 6 옵션을 모두 계산"""
        for model in MODELS:
            """모델마다 풀고 결과 출력 · 그림 저장"""
            net, sec, out = simulate(section, model, a)
            report(section, model, net, sec, out, a)
            plot(section, model, net, sec, out, a)
            results[(section, model)] = out
    plot_all(results, a)


if __name__ == "__main__":
    main()
