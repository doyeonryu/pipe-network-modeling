"""
==========================
File: sve_network/code/section.py
- 링크(관) 단면 계산 함수 모음 (원형관, Box관)
- 수심 y 로부터 단면적 A, 윤변 P, 수면폭 T, 동수반경 R 을 구함
- 관망 구성, 경계조건, 차분식과 무관한 순수 기하 함수만 둠
- 링크 수를 늘리거나 관망으로 넓혀도 그대로 사용

Date: 2026.11.15
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- make_section(shape, D, B, Hb, slot) : 단면 정보 dict 생성 (원형 / Box)
- circle_props(y, D)              : 원형관 수심 y 에서 A, P, T
- box_props(y, B, Hb)             : Box관 수심 y 에서 A, P, T
- _props(y, sec)                  : 단면 종류에 따라 circle_props / box_props 선택
- section_props(y, sec)           : 단면 종류에 따라 A, P, T, R 반환 (최소 수심 · 슬롯 연장 포함)
- manning_q(y, sec, n, S0)        : 수심 y 에서 Manning 등류 유량
- normal_depth(Q, sec, n, S0)     : 유량 Q 의 Manning 등류수심 (이분법)
- critical_depth(Q, sec)          : 유량 Q 의 한계수심 (Q²T / gA³ = 1, 이분법)
- gvf_profile(Q, sec, n, S0, L, y_end, x, inertia) : 정상 점변류 수면곡선 (정상류 검증용)

===========================
식
- 원형관: θ = 2·arccos(1 - 2y/D),  A = D²/8·(θ - sin θ),  P = D·θ/2,  T = D·sin(θ/2)
- Box관: A = B·y,  P = B + 2y,  T = B
- Manning 등류: Q = (1/n)·A·R^(2/3)·S0^(1/2),  R = A/P
- 한계수심: Q²·T / (g·A³) = 1

===========================
조건
- 자유수면 흐름만 (수심 y < 관 높이). 만관(압력류)은 다루지 않음
- section_props 는 마른 관에서 A = 0 이 되지 않도록 최소 수심 y_min 으로 제한
    y < y_min 이면 A 를 지수함수로 이어 붙여 항상 A > 0, dA/dy > 0 (Newton 반복 중 수심이 음수가 되어도 계산 유지)
- y > 관 높이면 폭이 관 폭의 slot 배(기본 1 %)인 좁은 슬롯으로 이어 붙임 (계산이 멈추지 않게 하는 장치, 결과에서 만관 여부 확인)

===========================
사용 예
    from section import make_section, section_props, normal_depth

===========================
"""
import numpy as np

from common import G

SLOT = 0.01 # 만관 이상에서 슬롯 폭 / 관 폭 (기본값, make_section 의 slot 으로 바꿀 수 있음)


def make_section(shape, D=None, B=None, Hb=None, slot=SLOT):
    """
    Function: make_section
        - 단면 정보를 dict 하나로 묶는 함수
        - 이후 함수들은 단면 종류와 상관없이 sec 하나만 받음
    Parameters:
        - shape: 단면 종류 ("circle" / "box")
        - D: 원형관 관경 [m] (circle)
        - B, Hb: Box관 폭, 높이 [m] (box)
        - slot: 만관 이상 슬롯 폭 / 관 폭 (기본 0.01)
    Returns:
        - sec: {"shape", "D" 또는 "B"·"Hb", "y_full": 관 높이, "A_full": 만관 단면적, "width": 관 폭, "slot"}
    """
    if shape == "circle":
        return {"shape": "circle", "D": D, "y_full": D, "A_full": np.pi * D ** 2 / 4.0, "width": D, "slot": slot}
    if shape == "box":
        return {"shape": "box", "B": B, "Hb": Hb, "y_full": Hb, "A_full": B * Hb, "width": B, "slot": slot}
    raise ValueError(f"unknown shape: {shape}")


def circle_props(y, D):
    """
    Function: circle_props
        - 원형관에서 수심 y 일 때의 단면 값을 구하는 함수
        - 중심각 θ = 2·arccos(1 - 2y/D)
    Parameters:
        - y: 수심 [m] (배열 가능, 0 ~ D)
        - D: 관경 [m]
    Returns:
        - A: 단면적 = D²/8·(θ - sin θ) [m²]
        - P: 윤변 = D·θ/2 [m]
        - T: 수면폭 = D·sin(θ/2) [m]
    """
    th = 2.0 * np.arccos(np.clip(1.0 - 2.0 * y / D, -1.0, 1.0))
    A = D ** 2 / 8.0 * (th - np.sin(th))
    P = D * th / 2.0
    T = D * np.sin(th / 2.0)
    return A, P, T


def box_props(y, B, Hb):
    """
    Function: box_props
        - Box관(직사각형)에서 수심 y 일 때의 단면 값을 구하는 함수
    Parameters:
        - y: 수심 [m] (배열 가능, 0 ~ Hb)
        - B: 폭 [m]
        - Hb: 높이 [m]
    Returns:
        - A: 단면적 = B·y [m²]
        - P: 윤변 = B + 2y [m]
        - T: 수면폭 = B [m]
    """
    y = np.asarray(y, dtype=float)
    return B * y, B + 2.0 * y, np.full_like(y, B)


def _props(y, sec):
    """
    Function: _props
        - 단면 종류에 따라 circle_props / box_props 를 골라 부르는 함수 (0 ≤ y ≤ y_full)
    Parameters:
        - y: 수심 [m] (배열 가능)
        - sec: make_section 의 단면 정보
    Returns:
        - A, P, T: 단면적, 윤변, 수면폭
    """
    if sec["shape"] == "circle":
        return circle_props(y, sec["D"])
    return box_props(y, sec["B"], sec["Hb"])


def section_props(y, sec, y_min=1e-3):
    """
    Function: section_props
        - 단면 종류(sec["shape"])에 따라 circle_props / box_props 를 골라 계산하는 함수
        - y_min ≤ y ≤ 관 높이: 실제 단면 값
        - y < y_min: A = A_min·exp((y - y_min)·T_min / A_min) 로 이어 붙임 (A > 0 유지, 마른 관에서 0으로 나누기 방지)
        - y > 관 높이: 폭 sec["slot"]·관 폭 인 슬롯으로 이어 붙임 (A 가 계속 증가, R 은 만관 값)
    Parameters:
        - y: 수심 [m] (배열 가능)
        - sec: make_section 의 단면 정보
        - y_min: 최소 수심 [m]
    Returns:
        - A, P, T: 단면적, 윤변, 수면폭
        - R: 동수반경 = A / P [m]
    """
    y = np.atleast_1d(np.asarray(y, dtype=float))
    yf = sec["y_full"]
    yc = np.clip(y, y_min, yf)
    A, P, T = (np.array(v, dtype=float) for v in _props(yc, sec))
    slot = sec.get("slot", SLOT)
    T = np.maximum(T, slot * sec["width"]) # 원형관 만관에서 T = 0 방지

    lo = y < y_min # 마른 쪽: 지수 연장
    if np.any(lo):
        A0, P0, T0 = (np.array(v, dtype=float) for v in _props(np.array([y_min]), sec))
        f = np.exp((y[lo] - y_min) * T0[0] / A0[0])
        A[lo] = A0[0] * f
        P[lo] = P0[0]
        T[lo] = T0[0] * f

    hi = y > yf # 만관 위: 슬롯 연장
    if np.any(hi):
        A[hi] = sec["A_full"] + slot * sec["width"] * (y[hi] - yf)
        T[hi] = slot * sec["width"]

    R = A / P
    return A, P, T, R


def manning_q(y, sec, n, S0):
    """
    Function: manning_q
        - 수심 y 에서 Manning 공식으로 등류 유량을 구하는 함수
    Parameters:
        - y: 수심 [m]
        - sec: 단면 정보
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - Q = (1/n)·A·R^(2/3)·S0^(1/2) [m³/s]
    """
    A, _, _, R = section_props(y, sec, y_min=1e-9)
    return A * R ** (2.0 / 3.0) * np.sqrt(S0) / n


def normal_depth(Q, sec, n, S0):
    """
    Function: normal_depth
        - 유량 Q 가 흐를 때의 Manning 등류수심을 이분법으로 구하는 함수
        - 하류 자유 유출 경계, 초기조건, 정상류 검증에 사용
        - 원형관은 유량이 최대인 수심 0.938D 까지만 탐색
    Parameters:
        - Q: 유량 [m³/s]
        - sec: 단면 정보
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - y_n: 등류수심 [m] (관 용량을 넘으면 관 높이)
    """
    if Q <= 0:
        return 0.0
    y_hi = 0.938 * sec["y_full"] if sec["shape"] == "circle" else sec["y_full"]
    if Q >= manning_q(y_hi, sec, n, S0)[0]:
        return sec["y_full"]
    lo, hi = 0.0, y_hi
    for _ in range(60):
        """이분법: Manning 유량이 Q 가 되는 등류수심을 찾는다"""
        mid = 0.5 * (lo + hi)
        if manning_q(mid, sec, n, S0)[0] < Q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def critical_depth(Q, sec):
    """
    Function: critical_depth
        - 유량 Q 의 한계수심을 이분법으로 구하는 함수
        - 한계 조건: Fr² = Q²·T / (g·A³) = 1
        - 하류 자유 유출 경계(유출 수심 = min(한계수심, 등류수심))에 사용
    Parameters:
        - Q: 유량 [m³/s]
        - sec: 단면 정보
    Returns:
        - y_c: 한계수심 [m]
    """
    if Q <= 0:
        return 0.0

    def fr2(y):
        """
        Function: fr2
            - 수심 y 에서 Froude 수의 제곱을 구하는 함수
            - Fr² = Q²·T / (g·A³)
        Parameters:
            - y: 수심 [m]
        Returns:
            - Fr²
        """
        A, _, T, _ = section_props(y, sec, y_min=1e-9)
        return Q ** 2 * T[0] / (G * A[0] ** 3)

    lo, hi = 1e-9, 0.999 * sec["y_full"]
    if fr2(hi) > 1.0:
        return hi
    for _ in range(60):
        """이분법: Fr² = 1 이 되는 한계수심을 찾는다"""
        mid = 0.5 * (lo + hi)
        if fr2(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gvf_profile(Q, sec, n, S0, L, y_end, x, inertia=True):
    """
    Function: gvf_profile
        - 정상 점변류(GVF) 수면곡선을 하류 끝 수심에서 상류로 적분하는 함수 (정상류 검증용)
        - inertia = True : dy/dx = (S0 - Sf) / (1 - Fr²)    (dynamic 의 정상 해)
        - inertia = False: dy/dx = S0 - Sf                  (diffusive 의 정상 해, 대류항 없음)
        - 한계수심에서 1 - Fr² = 0 이라 x 대신 y 로 적분: dx/dy = (1 - Fr²) / (S0 - Sf), RK4
    Parameters:
        - Q: 유량 [m³/s]
        - sec, n, S0: 단면, 조도계수, 관 경사
        - L: 관 길이 [m]
        - y_end: 하류 끝 (x = L) 수심 [m]
        - x: 수심을 구할 위치 [m] (배열)
        - inertia: 대류항 포함 여부
    Returns:
        - y: x 위치의 수심 [m] (등류수심에 가까워져 상류 끝까지 닿지 않으면 그 뒤는 등류수심)
    """
    y_n = normal_depth(Q, sec, n, S0)

    def dxdy(y):
        """
        Function: dxdy
            - 수면곡선 기울기의 역수를 구하는 함수
            - dx/dy = (1 - Fr²) / (S0 - Sf),  Sf = n²·Q² / (A²·R^(4/3))
            - inertia = False 이면 Fr² = 0
        Parameters:
            - y: 수심 [m]
        Returns:
            - dx/dy
        """
        A, P, T, R = section_props(y, sec, y_min=1e-9)
        Sf = n ** 2 * Q ** 2 / (A[0] ** 2 * R[0] ** (4.0 / 3.0))
        fr2 = Q ** 2 * T[0] / (G * A[0] ** 3) if inertia else 0.0
        return (1.0 - fr2) / (S0 - Sf)

    ys, xs = [y_end], [L]
    y_top = y_n * (1 - 1e-6)
    h = (y_top - y_end) / 4000
    yk, xk = y_end, L
    while yk < y_top - 1e-12 and xk > 0:
        """RK4: 수심을 h 씩 올리며 위치 x 를 상류로 적분"""
        k1 = dxdy(yk)
        k2 = dxdy(yk + h / 2)
        k3 = dxdy(yk + h / 2)
        k4 = dxdy(min(yk + h, y_top))
        xk = xk + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        yk = yk + h
        ys.append(yk)
        xs.append(xk)
    xs, ys = np.array(xs[::-1]), np.array(ys[::-1]) # x 증가 순서
    return np.where(np.asarray(x) < xs[0], y_n, np.interp(x, xs, ys))
