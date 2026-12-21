"""
==========================
File: code/single/section.py
- 단면 (원형관, Box관) 의 기하 함수: 수심 Y -> A, P, W, R, 단면적 -> 수심, 단면계수 Ψ, 등류수심, 한계수심

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- make_section(shape, D, B, Hb)                   : 단면 정보 dict (원형 / Box)
- circle_area(th, D)                              : 원형관 중심각 θ 의 단면적
- circle_props(Y, D)                              : 원형관 A, P, W
- box_props(Y, B, Hb)                             : Box관 A, P, W
- section_props(Y, sec)                           : 단면 종류에 맞춰 A, P, W, R
- newton_bisection(f, df, lo, hi, x0, eps, maxit) : Newton + 이분법 근 찾기 (매뉴얼 부록 A)
- max_flow_depth(sec)                             : Manning 유량이 최대인 수심 (원형 0.938D, Box 관 높이)
- depth_from_area(A, sec)                         : 단면적 A -> 수심 Y
- section_factor(A, sec)                          : 단면계수 Ψ(A) = A·R^(2/3)
- manning_q(Y, sec, n, S0)                        : Manning 등류 유량
- normal_depth(Q, sec, n, S0)                     : 등류수심 Y_N (이분법)
- critical_depth(Q, sec)                          : 한계수심 Y_c (이분법)

==========================
사용처
- boundary.py               : normal_depth, critical_depth (방류구 수심, 초기 등류수심)
- fdm.py                    : section_props (노드 식 W, 링크 식 A, R), newton_bisection, max_flow_depth, depth_from_area, section_factor (Kinematic)
- simulate.py               : normal_depth (Kinematic 노드 수심)
- run/single_pipe.py        : make_section (단면 정의)

==========================
"""
import numpy as np

from .config import G, CIRCLE_QMAX, DEPTH_TOL


def make_section(shape, D=None, B=None, Hb=None):
    """
    Function: make_section
        - 단면 정보를 dict 하나로 묶는 함수 (이후 함수는 단면 종류와 상관없이 sec 만 받음)
    Parameters:
        - shape: "circle" / "box"
        - D: 원형관 관경 [m]
        - B, Hb: Box관 폭, 높이 [m]
    Returns:
        - sec: {"shape", "D" 또는 "B" · "Hb", "y_full": 관 높이, "A_full": 만관 단면적, "width": 관 폭}
    """
    if shape == "circle":
        return {"shape": "circle", "D": D, "y_full": D, "A_full": np.pi * D ** 2 / 4.0, "width": D}
    if shape == "box":
        return {"shape": "box", "B": B, "Hb": Hb, "y_full": Hb, "A_full": B * Hb, "width": B}
    raise ValueError(f"unknown shape: {shape}")


def circle_area(th, D):
    """
    Function: circle_area
        - 원형관 중심각 θ 의 단면적 A = D²/8·(θ - sin θ)
    Parameters:
        - th: 중심각 θ [rad] (0 ~ 2π)
        - D: 관경 [m]
    Returns:
        - A [m²]
    """
    return D ** 2 / 8.0 * (th - np.sin(th))


def circle_props(Y, D):
    """
    Function: circle_props
        - 원형관 수심 Y 의 단면적, 윤변, 수면 폭
    Parameters:
        - Y: 수심 [m] (0 ~ D, 배열 가능)
        - D: 관경 [m]
    Returns:
        - A = D²/8·(θ - sin θ), P = D·θ/2, W = D·sin(θ/2),  θ = 2·arccos(1 - 2Y/D)
    """
    th = 2.0 * np.arccos(np.clip(1.0 - 2.0 * Y / D, -1.0, 1.0)) # 수면이 중심에서 이루는 각
    A = circle_area(th, D)
    P = D * th / 2.0
    W = D * np.sin(th / 2.0) # = 2·√(Y(D - Y))
    return A, P, W


def box_props(Y, B, Hb):
    """
    Function: box_props
        - Box관 수심 Y 의 단면적, 윤변, 수면 폭
    Parameters:
        - Y: 수심 [m] (0 ~ Hb, 배열 가능)
        - B, Hb: 폭, 높이 [m]
    Returns:
        - A = B·Y, P = B + 2Y, W = B
    """
    Y = np.asarray(Y, dtype=float)
    return B * Y, B + 2.0 * Y, np.full_like(Y, B)


def _props(Y, sec):
    """단면 종류에 맞는 함수로 A, P, W"""
    if sec["shape"] == "circle":
        return circle_props(Y, sec["D"])
    return box_props(Y, sec["B"], sec["Hb"])


def section_props(Y, sec):
    """
    Function: section_props
        - 단면 종류에 맞춰 A, P, W, R 을 구하는 함수
        - 수심은 0 ~ 관 높이로 자름 (별도 최소 수심 없음, 합의), Y = 0 이면 R = 0
    Parameters:
        - Y: 수심 [m] (배열 가능)
        - sec: make_section 의 단면 정보
    Returns:
        - A, P, W: 단면적 [m²], 윤변 [m], 수면 폭 [m]
        - R: 동수반경 = A / P [m]
    """
    Y = np.clip(np.atleast_1d(np.asarray(Y, dtype=float)), 0.0, sec["y_full"])
    A, P, W = (np.array(v, dtype=float) for v in _props(Y, sec))
    R = np.divide(A, P, out=np.zeros_like(A), where=P > 0)
    return A, P, W, R


def newton_bisection(f, df, lo, hi, x0, eps, maxit=60):
    """
    Function: newton_bisection
        - f(x) = 0 의 근을 [lo, hi] 안에서 찾음 (매뉴얼 부록 A, Newton-Raphson-Bisection)
        - Newton 이 구간을 벗어나거나 느리게 줄면 이분법
    Parameters:
        - f, df: 함수, 도함수
        - lo, hi: 근을 포함하는 구간 (f(lo), f(hi) 부호가 다름)
        - x0: 초기 추정 (구간 밖이면 구간 가운데)
        - eps: |Δx| 허용치
        - maxit: 최대 반복
    Returns:
        - x: 근
    """
    x_lo, x_hi = (lo, hi) if f(lo) < 0 else (hi, lo)
    x = x0 if min(lo, hi) <= x0 <= max(lo, hi) else 0.5 * (lo + hi)
    dx_old = dx = abs(hi - lo)
    fx, dfx = f(x), df(x)
    for _ in range(maxit):
        if ((x - x_hi) * dfx - fx) * ((x - x_lo) * dfx - fx) >= 0 or abs(2 * fx) > abs(dx_old * dfx):
            dx_old, dx = dx, 0.5 * (x_hi - x_lo) # 이분법
            x = x_lo + dx
        else:
            dx_old, dx = dx, fx / dfx # Newton
            x = x - dx
        if abs(dx) < eps:
            return x
        fx, dfx = f(x), df(x)
        if fx < 0:
            x_lo = x
        else:
            x_hi = x
    return x


def max_flow_depth(sec):
    """
    Function: max_flow_depth
        - Manning 유량 (단면계수 Ψ) 이 최대인 수심 (매뉴얼 5.1.7)
        - 원형관은 0.938D 위에서 Ψ 가 다시 줄어듦 (같은 유량에 수심이 두 개), Box 는 관 높이
    Parameters:
        - sec: 단면 정보
    Returns:
        - Y_max [m]
    """
    return CIRCLE_QMAX * sec["y_full"] if sec["shape"] == "circle" else sec["y_full"]


def depth_from_area(A, sec):
    """
    Function: depth_from_area
        - 단면적 A -> 수심 Y (A(Y) 의 역함수)
        - Box: Y = A / B
        - 원형: A(θ) - A = 0 을 newton_bisection 으로 풀고 (도함수 dA/dθ = D²/8·(1 - cos θ)), Y = D/2·(1 - cos(θ/2))
    Parameters:
        - A: 단면적 [m²]
        - sec: 단면 정보
    Returns:
        - Y [m] (0 ~ 관 높이)
    """
    if A <= 0.0:
        return 0.0
    if A >= sec["A_full"]:
        return sec["y_full"]
    if sec["shape"] == "box":
        return A / sec["B"]
    D = sec["D"]
    f = lambda th: circle_area(th, D) - A
    df = lambda th: D ** 2 / 8.0 * (1.0 - np.cos(th))
    th = newton_bisection(f, df, 0.0, 2.0 * np.pi, 2.0 * np.pi * A / sec["A_full"], DEPTH_TOL)
    return D / 2.0 * (1.0 - np.cos(th / 2.0))


def section_factor(A, sec):
    """
    Function: section_factor
        - 단면계수 Ψ(A) = A·R(A)^(2/3) (Manning 유량 Q = β·Ψ(A), 식 4-6)
    Parameters:
        - A: 단면적 [m²]
        - sec: 단면 정보
    Returns:
        - Ψ [m^(8/3)]
    """
    a, _, _, R = section_props(depth_from_area(A, sec), sec)
    return a[0] * R[0] ** (2.0 / 3.0)


def manning_q(Y, sec, n, S0):
    """
    Function: manning_q
        - 수심 Y 의 Manning 등류 유량 Q = (1/n)·A·R^(2/3)·S0^(1/2)
    Parameters:
        - Y: 수심 [m]
        - sec: 단면 정보
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - Q [m³/s]
    """
    A, _, _, R = section_props(Y, sec)
    return A * R ** (2.0 / 3.0) * np.sqrt(S0) / n


def normal_depth(Q, sec, n, S0):
    """
    Function: normal_depth
        - 유량 Q 의 등류수심 Y_N (이분법)
        - Manning 유량이 최대인 수심 (max_flow_depth) 까지만 탐색 (원형관은 그 위에서 해가 두 개)
    Parameters:
        - Q: 유량 [m³/s]
        - sec: 단면 정보
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - Y_N [m] (관 용량을 넘으면 관 높이)
    """
    if Q <= 0:
        return 0.0
    y_hi = max_flow_depth(sec)
    if Q >= manning_q(y_hi, sec, n, S0)[0]:
        return sec["y_full"]
    lo, hi = 0.0, y_hi
    while hi - lo > DEPTH_TOL * sec["y_full"]:
        mid = 0.5 * (lo + hi)
        if manning_q(mid, sec, n, S0)[0] < Q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def critical_depth(Q, sec):
    """
    Function: critical_depth
        - 유량 Q 의 한계수심 Y_c (이분법), 한계 조건 Fr² = Q²·W / (g·A³) = 1
    Parameters:
        - Q: 유량 [m³/s]
        - sec: 단면 정보
    Returns:
        - Y_c [m]
    """
    if Q <= 0:
        return 0.0

    def fr2(Y):
        A, _, W, _ = section_props(Y, sec)
        return Q ** 2 * W[0] / (G * A[0] ** 3)

    lo, hi = 1e-9, 0.999 * sec["y_full"]
    if fr2(hi) > 1.0:
        return hi
    while hi - lo > DEPTH_TOL * sec["y_full"]:
        mid = 0.5 * (lo + hi) # Fr² > 1 이면 사류 (수심이 한계수심보다 얕음)
        if fr2(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
