"""
==========================
File: code/single/fdm.py
- SWMM 방식 차분식 정의(Rossman, 2017, SWMM Reference Manual Vol. II), 후방 Euler θ = 1
- 질량 보존 (노드 식), Diffusive · Dynamic (링크 식), Kinematic (식 4-8)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- link_props_single(net, Y)                          : 구간마다 수심 -> A, W, R (Box 상판 식 5-9)
- link_props                                         : 단면 값 함수 (= link_props_single, 관망은 link_props_network)
- surface_area(net, H)                               : 노드 수면적 A_S (식 3-21, 3-22)
- net_inflow(net, Q, Qext)                           : 노드 순유입 ΣQ = C·Q + Q_ext (식 3-5)
- continuity(AS, H, H_old, sumQ, dt)                 : 질량 보존 잔차 F_C (식 3-15a)
- momentum_terms(net, H, Q, A_bar_old, dt)           : ΔQ_friction, ΔQ_inertia, ΔQ_pressure (식 3-14a~c, 3-16 ~ 3-20)
- diffusive(Q, Q_old, terms)                         : Diffusive 잔차 F_M (식 3-14, c1 = c2 = 0)
- dynamic(Q, Q_old, terms)                           : Dynamic 잔차 F_M = Diffusive + 관성 (식 3-14, c1 = c2 = 1)
- SWITCH                                             : 모델 이름 -> 링크 잔차 함수
- kinematic(A2, A2_old, Q1, beta, sec, dx, dt)       : Kinematic 잔차 F_K (식 4-8)
- kinematic_derivative(A2, beta, sec, dx, dt)        : F_K 의 도함수 β·Ψ′(A2) + C1 (Ψ′ 는 식 5-15 중앙 차분)
- kinematic_step(net, A2_old, Qext, dt)              : Kinematic 한 시간 단계 (구간마다 상류부터)

==========================
사용처
- network.py                : link_props, surface_area, net_inflow, continuity, momentum_terms, SWITCH (잔차 F(U))
- simulate.py               : link_props, kinematic_step (Kinematic 시간 반복)
- network/fdm.py        : link_props_single (관망 단면 값의 바탕), link_props 를 link_props_network 로 바꿈

==========================
"""
import numpy as np

from . import config
from .config import G, AS_MIN, FUDGE_A, FUDGE_R, BOX_TOP, KIN_TOL, PSI_DA
from .section import section_props, newton_bisection, max_flow_depth, depth_from_area, section_factor


def link_props_single(net, Y):
    """
    Function: link_props_single
        - 단면 값: 노드 식 (W) · 링크 식 (A, R) 에 쓰는 구간별 A, W, R
        - 구간 링크마다 자기 단면으로 수심 Y -> A, W, R (같은 단면끼리 묶어 한 번에)
        - Box 는 수심이 관 높이의 97 % 를 넘으면 윤변에 상판을 더함 (식 5-9)
    Parameters:
        - net: build_network 결과
        - Y: 구간마다 수심 [m] (길이 nL)
    Returns:
        - A, W, R: 단면적 [m²], 수면 폭 [m], 동수반경 [m]
    """
    Y = np.asarray(Y, dtype=float)
    A, W, R = np.empty_like(Y), np.empty_like(Y), np.empty_like(Y)
    groups = {}
    for j, sec in enumerate(net["sec"]):
        groups.setdefault(id(sec), (sec, []))[1].append(j)
    for sec, idx in groups.values():
        a, p, w, _ = section_props(Y[idx], sec)
        if sec["shape"] == "box":
            wet_top = Y[idx] > BOX_TOP * sec["y_full"] # 수면이 상판에 닿기 시작 (식 5-9)
            p = np.where(wet_top, p + sec["B"] * (Y[idx] / sec["y_full"] - BOX_TOP) / (1.0 - BOX_TOP), p)
        A[idx], W[idx], R[idx] = a, w, np.divide(a, p, out=np.zeros_like(a), where=p > 0) # Y = 0 이면 R = 0
    return A, W, R


link_props = link_props_single # 단면 값 함수: 단일관은 link_props_single (관망은 network 가 link_props_network 로 바꿈)


def surface_area(net, H):
    """
    Function: surface_area
        - 질량 보존식: 수면적 A_S (식 3-21, 3-22)
        - 노드 수면적 A_S = max(A_S,min, A_SN + ΣA_SL)
        - 구간마다 상류 노드에 (W1 + W̄)/2·Δx/2, 하류 노드에 (W̄ + W2)/2·Δx/2 를 더함
    Parameters:
        - net: build_network 결과
        - H: 노드 수두 [m] (Newton 의 현재 H^{k+1})
    Returns:
        - AS: 노드 수면적 [m²]
    """
    up, dn = net["up"], net["dn"]
    Y = H - net["z"] # 노드 수심
    _, W1, _ = link_props(net, Y[up])
    _, W2, _ = link_props(net, Y[dn])
    _, W_bar, _ = link_props(net, 0.5 * (Y[up] + Y[dn])) # W̄ = W(Ȳ) (식 3-16)
    AS = net["ASN"].copy()
    np.add.at(AS, up, (W1 + W_bar) / 2.0 * net["dx"] / 2.0) # 상류 노드 몫 A_SL
    np.add.at(AS, dn, (W_bar + W2) / 2.0 * net["dx"] / 2.0) # 하류 노드 몫 A_SL
    return np.maximum(AS_MIN, AS)


def net_inflow(net, Q, Qext):
    """
    Function: net_inflow
        - 질량 보존식: 유량 수지 ΣQ (식 3-5)
        - 노드 순유입 ΣQ = C·Q + Q_ext (들어온 유량 - 나간 유량 + 외부 유입)
    Parameters:
        - net: build_network 결과
        - Q: 구간 링크 유량 Q^{k+1} [m³/s]
        - Qext: 노드별 외부 유입 Q_ext^{k+1} [m³/s]
    Returns:
        - sumQ: 노드 순유입 [m³/s]
    """
    return net["C"] @ Q + Qext


def continuity(AS, H, H_old, sumQ, dt):
    """
    Function: continuity
        - 질량 보존식 FDM 최종 목표 식 (식 3-15a)
        - 질량 보존 잔차 F_C = A_S·(H^{k+1} - H^k) - Δt·ΣQ^{k+1}
        - 좌변: Δt 동안 늘어난 부피, 우변: Δt 동안 들어온 부피
    Parameters:
        - AS: 노드 수면적 [m²]
        - H, H_old: 노드 수두 H^{k+1}, H^k [m]
        - sumQ: 노드 순유입 ΣQ^{k+1} [m³/s]
        - dt: Δt [s]
    Returns:
        - F_C: 노드마다 잔차 [m³]
    """
    return AS * (H - H_old) - dt * sumQ

def momentum_terms(net, H, Q, A_bar_old, dt):
    """
    Function: momentum_terms
        - 운동량식: ΔQ 세 항 (식 3-14a~c, 3-16 ~ 3-20)
        - 구간 링크마다 링크 식의 ΔQ 세 항
        - 평균값 (3-16) -> Froude 수 (3-17, 만관이면 0) -> 상류 가중 σ (3-18) -> Ā′, R̄′ (3-19, 3-20)
        - 관성 항: config.INERTIAL_DAMPING 이면 σ 를 곱함 (SWMM 기본 PARTIAL), 아니면 그대로 (NONE) (Rossman, 2017, §3.3.2)
    Parameters:
        - net: build_network 결과
        - H: 노드 수두 H^{k+1} [m]
        - Q: 구간 링크 유량 Q^{k+1} [m³/s]
        - A_bar_old: 이전 시각 평균 단면적 Ā^k [m²]
        - dt: Δt [s]
    Returns:
        - dict(dQ_friction, dQ_inertia, dQ_pressure, A_bar, Fr, sigma)
    """
    up, dn, dx = net["up"], net["dn"], net["dx"]
    Y1, Y2 = H[up] - net["z"][up], H[dn] - net["z"][dn] # 상류단 · 하류단 수심
    Y_bar = 0.5 * (Y1 + Y2) # 평균 수심 Ȳ (3-16)
    A1, _, R1 = link_props(net, Y1)
    A2, _, _ = link_props(net, Y2)
    A_bar, W_bar, R_bar = link_props(net, Y_bar)

    A_safe = np.maximum(A_bar, FUDGE_A) # 0 나눗셈 방지 (SWMM FUDGE)
    U_bar = Q / A_safe
    Fr = np.abs(U_bar) / np.sqrt(G * A_safe / np.maximum(W_bar, FUDGE_R)) # 3-17 (W 0 나눗셈 방지에 FUDGE 길이)
    y_full = np.array([sec["y_full"] for sec in net["sec"]])
    Fr = np.where(Y_bar >= y_full, 0.0, Fr) # 만관이면 Fr = 0 (식 3-17 아래)
    sigma = np.where(Fr <= 0.5, 1.0, np.where(Fr < 1.0, 2.0 * (1.0 - Fr), 0.0)) # 3-18
    A_prime = A1 + sigma * (A_bar - A1) # 3-19
    R_prime = R1 + sigma * (R_bar - R1) # 3-20

    dQ_friction = G * net["n"] ** 2 * np.abs(U_bar) * dt / np.maximum(R_prime, FUDGE_R) ** (4.0 / 3.0) # 3-14c
    damp = sigma if config.INERTIAL_DAMPING else 1.0 # 관성 감쇠 (§3.3.2)
    dQ_inertia = damp * (2.0 * U_bar * (A_bar - A_bar_old) + U_bar ** 2 * (A2 - A1) / dx * dt) # 3-14a
    dQ_pressure = -G * A_prime * (H[dn] - H[up]) / dx * dt # 3-14b
    return {"dQ_friction": dQ_friction, "dQ_inertia": dQ_inertia, "dQ_pressure": dQ_pressure,
            "A_bar": A_bar, "Fr": Fr, "sigma": sigma}


def diffusive(Q, Q_old, terms):
    """
    Function: diffusive
        - Diffusive FDM 최종 목표 식 (식 3-14, c1 = c2 = 0)
        - Diffusive 링크 잔차: 마찰 = 수면 경사 (중력 + 수심 경사)
        - F_M = Q·ΔQ_friction - ΔQ_pressure
    Parameters:
        - Q, Q_old: 구간 링크 유량 Q^{k+1}, Q^k [m³/s] (Q_old 는 Dynamic 과 인자를 맞추려고 받음)
        - terms: momentum_terms 결과
    Returns:
        - F_M: 구간마다 잔차 [m³/s]
    """
    return Q * terms["dQ_friction"] - terms["dQ_pressure"]


def dynamic(Q, Q_old, terms):
    """
    Function: dynamic
        - Dynamic FDM 최종 목표 식 (식 3-14, c1 = c2 = 1)
        - Dynamic 링크 잔차: Diffusive + 관성 (국부 · 이류)
        - F_M = diffusive + (Q - Q^k) - ΔQ_inertia
    Parameters:
        - Q, Q_old: 구간 링크 유량 Q^{k+1}, Q^k [m³/s]
        - terms: momentum_terms 결과
    Returns:
        - F_M: 구간마다 잔차 [m³/s]
    """
    return diffusive(Q, Q_old, terms) + (Q - Q_old) - terms["dQ_inertia"]


SWITCH = {"DIFFUSIVE": diffusive, "DYNAMIC": dynamic} # 모델 이름 -> 링크 잔차 함수 (식 3-14: c1 = c2 = 0 / 1)

def kinematic(A2, A2_old, Q1, beta, sec, dx, dt):
    """
    Function: kinematic
        - Kinematic FDM 최종 목표 식 (식 4-8, θ = φ = 1 후방 Euler)
        - Kinematic 잔차 F_K = β·Ψ(A2) + C1·A2 + C2
        - C1 = Δx/Δt, C2 = -C1·A2^k - Q1
    Parameters:
        - A2: 구간 하류단 단면적 A2^{k+1} [m²] (찾는 값)
        - A2_old: 이전 시각 하류단 단면적 A2^k [m²]
        - Q1: 구간 상류단 유입 Q1^{k+1} [m³/s]
        - beta: √S0 / n
        - sec: 구간 단면 정보
        - dx, dt: Δx [m], Δt [s]
    Returns:
        - F_K [m³/s]
    """
    C1 = dx / dt
    C2 = -C1 * A2_old - Q1
    return beta * section_factor(A2, sec) + C1 * A2 + C2


def kinematic_derivative(A2, beta, sec, dx, dt):
    """
    Function: kinematic_derivative
        - Kinematic 풀이: F_K 의 도함수 f′(A) = β·Ψ′(A) + C1 (매뉴얼 4.2)
        - Ψ′(A) = [Ψ(A + ΔA) - Ψ(A - ΔA)] / 2ΔA, ΔA = 0.001·A_full (식 5-15, A - ΔA 는 0 아래로 내려가지 않음)
    Parameters:
        - A2: 구간 하류단 단면적 [m²]
        - beta, sec, dx, dt: kinematic 과 같음
    Returns:
        - f′(A2) [m/s]
    """
    dA = PSI_DA * sec["A_full"]
    a_lo, a_hi = max(A2 - dA, 0.0), A2 + dA
    return beta * (section_factor(a_hi, sec) - section_factor(a_lo, sec)) / (a_hi - a_lo) + dx / dt


def kinematic_step(net, A2_old, Qext, dt):
    """
    Function: kinematic_step
        - Kinematic 풀이: 식 4-8 을 구간마다 상류부터 (매뉴얼 4.2)
        - 찾는 구간: 원형관은 [A_max, A_full] 먼저, 부호가 같으면 [0, A_max], Box 는 [0, A_full]
        - 구간을 못 찾으면 양 끝 F_K 가 모두 + 이면 A2 = 0, 모두 - 이면 A2 = A_full
        - 초기 추정 A2^k, 수렴 |ΔA| < 0.001·A_full
    Parameters:
        - net: build_network 결과
        - A2_old: 이전 시각 구간 하류단 단면적 A2^k [m²]
        - Qext: 노드별 외부 유입 Q_ext^{k+1} [m³/s]
        - dt: Δt [s]
    Returns:
        - A2, Q2, Y2: 구간마다 하류단 단면적 [m²], 유량 [m³/s], 수심 [m]
    """
    nL = net["nL"]
    A2, Q2, Y2 = np.zeros(nL), np.zeros(nL), np.zeros(nL)
    for j in range(nL): # 링크 번호 순 = 상류부터
        sec, beta, dx = net["sec"][j], net["beta"][j], net["dx"][j]
        u = net["up"][j]
        Q1 = Qext[u] + sum(Q2[k] for k in net["in_links"][u]) # 상류 노드로 들어온 유량
        f = lambda a: kinematic(a, A2_old[j], Q1, beta, sec, dx, dt)
        df = lambda a: kinematic_derivative(a, beta, sec, dx, dt)
        A_full = sec["A_full"]
        A_max = section_props(max_flow_depth(sec), sec)[0][0]
        lo, hi = (A_max, A_full) if A_max < A_full else (0.0, A_full)
        f_lo, f_hi = f(lo), f(hi)
        if f_lo * f_hi > 0 and A_max < A_full:
            lo, hi = 0.0, A_max
            f_lo, f_hi = f(lo), f_lo
        if f_lo > 0 and f_hi > 0:
            A2[j] = 0.0
        elif f_lo < 0 and f_hi < 0:
            A2[j] = A_full
        else:
            A2[j] = newton_bisection(f, df, lo, hi, A2_old[j], KIN_TOL * A_full)
        Y2[j] = depth_from_area(A2[j], sec)
        Q2[j] = beta * section_factor(A2[j], sec) # Q2 = β·Ψ(A2)
    return A2, Q2, Y2
