"""
==========================
File: sve_network/code/fdm.py
- SWMM 방식 링크·노드 차분식 (Rossman, 2017, SWMM Reference Manual Vol. II)
- 후방 오일러 θ = 1 (모든 값을 t+Δt 에서 평가)
- 기호는 매뉴얼과 같게 씀: H 수두, Y 수심, Z 관저고, A 단면적, W 수면폭, R 동수반경,
  Ā·Ū·R̄ 링크 평균값, Ā′·R̄′ 상류 가중값, σ 상류 가중계수, AS 노드 수면적,
  c1·c2 관성 스위치, C1·C2 운동파 계수, β = √S0/n, Ψ = A·R^(2/3), 첨자 1·2 = 링크 상류단·하류단

Date: 2026.12.01
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- props(sec, Y)                       : 수심 Y -> A, W, R (단면 함수 한 곳에서 부름)
- link_terms(...)                     : 링크 한 개(구간)의 ΔQ 항과 양 끝 노드 수면적 (식 3-14a~c, 3-16~3-21)
- link_residual(...)                  : 링크 잔차 (식 3-14, Roll-up 스위치 c1, c2)
- node_residual(...)                  : 노드 잔차 (식 3-15a, θ = 1)
- nr_bisection(f, lo, hi, x0, eps)    : Newton + 이분법 근 찾기 (매뉴얼 부록 A)
- kinematic_step(...)                 : 운동파 한 시간 단계 (식 4-8, 구간마다 상류부터)

===========================
식 (SWMM Reference Manual Vol. II, Rossman, 2017)
- 링크식 (3-14, 0 = 꼴): F = c1·(Q - Qᵗ) + Q·ΔQ_friction - c2·ΔQ_inertia - ΔQ_pressure
    ΔQ_inertia  (3-14a) = σ·[2Ū·(Ā - Āᵗ) + Ū²·(A2 - A1)/L·Δt]
    ΔQ_pressure (3-14b) = -g·Ā′·(H2 - H1)/L·Δt
    ΔQ_friction (3-14c) = g·n²·|Ū|·Δt / R̄′^(4/3)
- 노드식 (3-15a): AS·(H - Hᵗ) - Δt·ΣQ = 0
- 운동파 (4-8): C1·A2 + C2 + β·Ψ(A2) = 0,  C1 = L/Δt,  C2 = -(L/Δt)·A2ᵗ - Q1
- Box관 상판 (5-9): Y > 0.97·Yfull 이면 윤변에 상판 폭을 서서히 더함

===========================
모델별 스위치
- DYNAMIC  : c1 = c2 = 1 (식 3-14 그대로)
- DIFFUSIVE: c1 = c2 = 0 (관성 제거 -> 수면경사 = 마찰경사)
- KINEMATIC: 링크·노드 연립 대신 식 4-8 을 구간마다 풂

===========================
사용 예
    from fdm import props, link_terms, link_residual, node_residual, kinematic_step

===========================
"""
import numpy as np

from common import G
from section import circle_props, box_props

SWITCH = {"DYNAMIC": (1.0, 1.0), "DIFFUSIVE": (0.0, 0.0)} # (c1, c2)
FUDGE_A = 0.0001 * 0.3048 ** 2 # SWMM FUDGE 0.0001 ft² -> 0으로 나누기 방지용 최소 단면적 [m²]
FUDGE_R = 0.0001 * 0.3048 # SWMM FUDGE 0.0001 ft -> 최소 동수반경 [m]


def props(sec, Y):
    """
    Function: props
        - 수심 Y 에서 단면적 A, 수면폭 W, 동수반경 R 을 구하는 함수 (배열 가능)
        - Y 는 0 ~ Yfull 로 제한 (식 3-16, 최소 수심 없음)
        - Box관은 Y > 0.97·Yfull 에서 윤변에 상판을 더함 (식 5-9)
        - sec["surcharge"] == "SLOT" 이면 관정 위로 폭 W_s 의 가상 슬롯을 이어 붙임
          (A = A_full + W_s·(Y - Y_full), W = W_s, R = R_full)
        - sec 가 링크별 단면 list 면 Y 와 같은 순서로 링크마다 자기 단면을 씀 (관경이 다른 관망)
    Parameters:
        - sec: 단면 정보 (make_section) 또는 링크별 단면 list
        - Y: 수심 [m]
    Returns:
        - A: 단면적 [m²]
        - W: 수면폭 [m]
        - R: 동수반경 [m]
    """
    if isinstance(sec, (list, tuple)):
        Y = np.atleast_1d(np.asarray(Y, dtype=float))
        A, W, R = np.empty_like(Y), np.empty_like(Y), np.empty_like(Y)
        groups = {}
        for j, s in enumerate(sec):
            """같은 단면끼리 묶어 한 번에 계산"""
            groups.setdefault(id(s), (s, []))[1].append(j)
        for s, idx in groups.values():
            """단면 묶음마다 단면 값 계산"""
            A[idx], W[idx], R[idx] = props(s, Y[idx])
        return A, W, R
    Y_in = np.atleast_1d(np.asarray(Y, dtype=float))
    Y = np.clip(Y_in, 0.0, sec["y_full"])
    if sec["shape"] == "circle":
        A, P, W = circle_props(Y, sec["D"])
    else:
        A, P, W = box_props(Y, sec["B"], sec["Hb"])
        wet_top = Y > 0.97 * sec["y_full"] # 수면이 상판에 닿기 시작 (식 5-9)
        P = np.where(wet_top, P + sec["B"] * (Y / sec["y_full"] - 0.97) / 0.03, P)
    R = np.divide(A, P, out=np.zeros_like(A), where=P > 0)
    if sec.get("surcharge") == "SLOT": # 과부하 SLOT (SWMM SURCHARGE_METHOD SLOT)
        W_s = sec["slot"] * sec["width"] # 가상 슬롯 폭 (관 폭의 1 %)
        W = np.maximum(W, W_s) # 만관 근처에서 수면폭이 0 이 되지 않게
        over = Y_in > sec["y_full"]
        A = np.where(over, sec["A_full"] + W_s * (Y_in - sec["y_full"]), A) # 관정 위: 슬롯에 쌓이는 단면적
    return A, W, R


def link_terms(sec, n, Q, H1, H2, z1, z2, L, A_bar_old, dt):
    """
    Function: link_terms
        - 링크(구간) 한 개의 차분 항을 계산하는 함수 (배열로 넣으면 모든 링크를 한 번에)
        - 식 3-16: 양 끝 수심 Y1, Y2 와 평균 수심 Ȳ
        - 식 3-17, 3-18: Froude 수와 상류 가중계수 σ
        - 식 3-19, 3-20: 상류 가중 면적 Ā′, 동수반경 R̄′
        - 식 3-14a~c: ΔQ_inertia, ΔQ_pressure, ΔQ_friction
        - 식 3-21: 링크가 양 끝 노드에 주는 수면적 AS_up, AS_dn
    Parameters:
        - sec, n: 단면, Manning 조도계수 (SI 라 η = n)
        - Q: 링크 유량 Q^(t+Δt)
        - H1, H2, z1, z2: 상류단·하류단 수두와 관저고
        - L: 링크 길이 (= Δx)
        - A_bar_old: 직전 시간의 Ā^t
        - dt: Δt
    Returns:
        - dict(dQ_inertia, dQ_pressure, dQ_friction, AS_up, AS_dn, A_bar, sigma)
    """
    Y1, Y2 = H1 - z1, H2 - z2 # 상류단·하류단 수심 (3-16)
    Yb = 0.5 * (Y1 + Y2) # 평균 수심 Ȳ
    A1, W1, R1 = props(sec, Y1)
    A2, W2, _ = props(sec, Y2)
    Ab, Wb, Rb = props(sec, Yb) # Ā, W̄, R̄ = 단면 함수(Ȳ)
    Ab_ = np.maximum(Ab, FUDGE_A) # 0으로 나누기 방지 (SWMM FUDGE)
    Ub = Q / Ab_ # Ū = Q/Ā
    Fr = np.abs(Ub) / np.sqrt(G * Ab_ / np.maximum(Wb, FUDGE_R)) # Froude 수 (3-17)
    sigma = np.where(Fr <= 0.5, 1.0, np.where(Fr < 1.0, 2.0 * (1.0 - Fr), 0.0)) # 3-18
    Ap = A1 + sigma * (Ab - A1) # Ā′ (3-19)
    Rp = R1 + sigma * (Rb - R1) # R̄′ (3-20)
    dQ_inertia = sigma * (2.0 * Ub * (Ab - A_bar_old) + Ub ** 2 * (A2 - A1) / L * dt) # 3-14a
    dQ_pressure = -G * Ap * (H2 - H1) / L * dt # 3-14b
    dQ_friction = G * n ** 2 * np.abs(Ub) * dt / np.maximum(Rp, FUDGE_R) ** (4.0 / 3.0) # 3-14c (Q 에 곱하는 계수)
    AS_up = (W1 + Wb) / 2.0 * L / 2.0 # 상류 노드 수면적 (3-21)
    AS_dn = (Wb + W2) / 2.0 * L / 2.0 # 하류 노드 수면적
    return {"dQ_inertia": dQ_inertia, "dQ_pressure": dQ_pressure, "dQ_friction": dQ_friction,
            "AS_up": AS_up, "AS_dn": AS_dn, "A_bar": Ab, "sigma": sigma}


def link_residual(model, Q, Q_old, terms):
    """
    Function: link_residual
        - 링크 잔차 (식 3-14 를 0 = 꼴로, Roll-up 스위치 c1, c2)
        - F = c1·(Q - Qᵗ) + Q·ΔQ_friction - c2·ΔQ_inertia - ΔQ_pressure
    Parameters:
        - model: "DYNAMIC" / "DIFFUSIVE"
        - Q, Q_old: 링크 유량 Q^(t+Δt), Q^t
        - terms: link_terms 의 결과
    Returns:
        - F_link: 링크마다 잔차
    """
    c1, c2 = SWITCH[model]
    return (c1 * (Q - Q_old) + Q * terms["dQ_friction"]
            - c2 * terms["dQ_inertia"] - terms["dQ_pressure"])


def node_residual(AS, H, H_old, sumQ, dt):
    """
    Function: node_residual
        - 노드 잔차를 구하는 함수 (식 3-15a, θ = 1)
        - F = AS·(H - Hᵗ) - Δt·ΣQ
    Parameters:
        - AS: 노드 수면적 [m²]
        - H, H_old: 노드 수두 H^(t+Δt), H^t [m]
        - sumQ: 노드 순유입 ΣQ [m³/s]
        - dt: Δt
    Returns:
        - F_node: 노드마다 잔차
    """
    return AS * (H - H_old) - dt * sumQ


def nr_bisection(f, lo, hi, x0, eps, fd_eps, maxit=60):
    """
    Function: nr_bisection
        - f(x) = 0 의 근을 [lo, hi] 안에서 찾는 함수 (매뉴얼 부록 A, rtsafe)
        - 도함수 f′ 는 전방 차분, Newton 이 구간을 벗어나거나 느리면 이분법
    Parameters:
        - f: 함수
        - lo, hi: 근을 포함하는 구간
        - x0: 초기 추정
        - eps: |Δx| 허용치
        - fd_eps: 차분 상대 간격
        - maxit: 최대 반복
    Returns:
        - x: 근
    """
    x_lo, x_hi = (lo, hi) if f(lo) < 0 else (hi, lo)
    x = min(max(x0, min(lo, hi)), max(lo, hi))
    dx_old = dx = abs(hi - lo)
    fx = f(x)
    for _ in range(maxit):
        """Newton 한 걸음, 구간을 벗어나면 이분법 한 걸음"""
        h = fd_eps * max(1.0, abs(x)) # 차분 간격
        dfx = (f(x + h) - fx) / h # 차분 도함수 f'(x)
        if ((x - x_hi) * dfx - fx) * ((x - x_lo) * dfx - fx) >= 0 or abs(2 * fx) > abs(dx_old * dfx):
            dx_old, dx = dx, 0.5 * (x_hi - x_lo) # 이분법
            x = x_lo + dx
        else:
            dx_old, dx = dx, fx / dfx # Newton
            x = x - dx
        if abs(dx) < eps:
            return x
        fx = f(x)
        if fx < 0:
            x_lo = x
        else:
            x_hi = x
    return x


def kinematic_step(sec, net, A2_old, Qext, dt, fd_eps):
    """
    Function: kinematic_step
        - 운동파 한 시간 단계 (식 4-8, θ = φ = 1 후방 오일러)
        - 구간마다 상류부터: C1·A2 + C2 + β·Ψ(A2) = 0,  C1 = L/Δt (4-9),  C2 = -(L/Δt)·A2ᵗ - Q1 (4-10)
        - Q1 = 외부 유입 + 상류 노드로 들어온 링크의 Q2 (합류 처리), Q2 = β·Ψ(A2)
        - 근은 수심 Y2 로 찾음 (Box관 A = W·Y, 원형관도 Y 에 대해 단조증가), 수렴 |ΔA| < 0.001·A_full (p.66)
        - 구간 유입 Q1 이 관 최대 유량 Q_max = β·Ψ(Y_max) 를 넘으면 넘는 만큼은 상류 노드 범람으로 잃음 (SWMM kinwave)
    Parameters:
        - sec: (사용 안 함, 링크별 단면은 net["sec"])
        - net: build_network 결과
        - A2_old: 구간 하류단 단면적 A2^t
        - Qext: 노드별 외부 유입 Q_in(t+Δt)
        - dt: Δt
        - fd_eps: 차분 상대 간격
    Returns:
        - A2_new, Q2_new, Y2_new: 구간마다 하류단 단면적, 유량, 수심
        - q_flood: 이번 시각 범람 유량 합 [m³/s]
    """
    nL = net["nL"]
    A2_new, Q2_new, Y2_new = np.zeros(nL), np.zeros(nL), np.zeros(nL)
    q_flood = 0.0
    for j in range(nL):
        """링크 번호 순 = 상류부터 (위상정렬): 구간 j 의 A2, Q2 를 구함"""
        sec = net["sec"][j] # 구간 j 의 단면
        y_hi = 0.938 * sec["y_full"] if sec["shape"] == "circle" else sec["y_full"]
        eps = 0.001 * sec["A_full"] / sec["width"] # |ΔA| < 0.001 A_full 를 수심으로
        u = net["up"][j] # 상류 노드
        Q1 = Qext[u] + sum(Q2_new[k] for k in net["in_links"][u]) # 링크 유입 (합류 포함)
        L, beta = net["dx"][j], net["beta"][j] # 구간 길이, β
        A_hi, _, R_hi = props(sec, y_hi)
        Q_max = beta * A_hi[0] * R_hi[0] ** (2.0 / 3.0) # 관 최대 유량 β·Ψ(Y_max)
        if Q1 > Q_max:
            q_flood += Q1 - Q_max # 넘는 유입은 상류 노드 범람
            Q1 = Q_max
        C1 = L / dt # 식 4-9
        C2 = -(L / dt) * A2_old[j] - Q1 # 식 4-10

        def f(Y):
            """
            Function: f
                - 운동파 식 4-8 의 값을 구하는 함수 (0 이 되는 Y 가 근)
                - C1·A2 + C2 + β·Ψ(A2),  A2 = A(Y)
            Parameters:
                - Y: 구간 하류단 수심 [m]
            Returns:
                - 식 4-8 의 값
            """
            A, _, R = props(sec, Y)
            return C1 * A[0] + C2 + beta * A[0] * R[0] ** (2.0 / 3.0)

        Y2 = nr_bisection(f, 0.0, y_hi, net["Y2_guess"][j], eps, fd_eps)
        A, _, R = props(sec, Y2)
        Y2_new[j], A2_new[j] = Y2, A[0]
        Q2_new[j] = beta * A[0] * R[0] ** (2.0 / 3.0) # Q2 = β·Ψ(A2)
        net["Y2_guess"][j] = Y2
    return A2_new, Q2_new, Y2_new, q_flood
