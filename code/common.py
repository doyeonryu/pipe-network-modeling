"""
==========================
File: sve_network/code/common.py
- 여러 파일이 공통으로 불러 쓰는 상수 · 함수 모음
- 문제(관망 구성, 경계조건)와 무관한 순수 계산 함수만 둠
    단면 기하, Manning 등류수심, 유입 수문곡선, Newton 풀이, 결과 저장 경로

Date: 2026.11.08
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- geom(y, D)                        : 원형관 수심 y 에서 단면적 A, 윤변 P, 수면폭 T
- manning_q(y, D, n, S0)            : 수심 y 에서 Manning 등류 유량
- normal_depth(Q, D, n, S0)         : 유량 Q 의 Manning 등류수심 (이분법)
- hydrograph(t, base, peak, t_start, t_peak, t_stop) : 삼각형 유입 수문곡선
- newton(resid, x0, tol, maxit)     : 잔차 r(x) = 0 을 만족하는 x (유한차분 야코비안, 보폭 줄이기)
- result_path(name)                 : ../result/{name} 의 절대 경로 (폴더 없으면 생성)

===========================
식
- 원형관: θ = 2·arccos(1 - 2y/D),  A = D²/8·(θ - sin θ),  P = D·θ/2,  T = D·sin(θ/2)
- Manning 등류: Q = (1/n)·A·R^(2/3)·S0^(1/2),  R = A/P
- Newton: x ← x - J⁻¹·r(x),  J = ∂r/∂x (유한차분)

===========================
사용 예
    from common import G, geom, normal_depth, hydrograph, newton, result_path

===========================
"""
import os
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8") # Windows 터미널에서 한글 출력 깨짐 방지

G = 9.81 # 중력가속도 [m/s²]


# ------------------------------------------------------------------
# 원형관 단면, 등류
# ------------------------------------------------------------------
def geom(y, D):
    """
    Function: geom
        - 원형관에서 수심 y 일 때의 단면 값을 구하는 함수
        - 마찰 항(Sf)과 노드 수면적(As)의 재료
    Parameters:
        - y: 수심 [m] (배열 가능)
        - D: 관경 [m]
    Returns:
        - A: 물이 차지하는 단면적 [m²]
        - P: 윤변 (물이 닿는 벽 길이) [m]
        - T: 수면폭 [m]
    """
    y = np.clip(y, 1e-6, D) # 0 과 D 사이로 제한
    th = 2.0 * np.arccos(np.clip(1.0 - 2.0 * y / D, -1.0, 1.0)) # 중심각
    A = D ** 2 / 8.0 * (th - np.sin(th))
    P = D * th / 2.0
    T = D * np.sin(th / 2.0)
    return A, P, T


def manning_q(y, D, n, S0):
    """
    Function: manning_q
        - 수심 y 에서 Manning 공식으로 등류 유량을 구하는 함수
    Parameters:
        - y: 수심 [m]
        - D: 관경 [m]
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - Q = (1/n)·A·R^(2/3)·S0^(1/2) [m³/s]
    """
    A, P, _ = geom(y, D)
    return A * (A / P) ** (2.0 / 3.0) * np.sqrt(S0) / n


def normal_depth(Q, D, n, S0):
    """
    Function: normal_depth
        - 유량 Q 가 흐를 때의 Manning 등류수심을 이분법으로 구하는 함수
        - 초기조건, 하류 경계조건, 정상류 검증에 사용
    Parameters:
        - Q: 유량 [m³/s]
        - D: 관경 [m]
        - n: Manning 조도계수
        - S0: 관 경사
    Returns:
        - y_n: 등류수심 [m]  (원형관 최대 유량 수심 0.938D 를 넘으면 D)
    """
    if Q <= 0:
        return 1e-4
    y_hi = 0.938 * D # 원형관 유량이 최대가 되는 수심
    if Q >= manning_q(y_hi, D, n, S0):
        return D
    lo, hi = 1e-6, y_hi
    for _ in range(80):
        """이분법: 등류 유량이 Q 가 되는 수심을 구간을 반씩 줄여 찾는다"""
        mid = 0.5 * (lo + hi)
        if manning_q(mid, D, n, S0) < Q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------
# 유입 수문곡선
# ------------------------------------------------------------------
def hydrograph(t, base, peak, t_start, t_peak, t_stop):
    """
    Function: hydrograph
        - 삼각형 유입 수문곡선 [m³/s]
        - t_start 까지 base, t_peak 에서 peak, t_stop 에 다시 base
    Parameters:
        - t: 시각 [s]
        - base: 기저 유량 [m³/s]
        - peak: 첨두 유량 [m³/s]
        - t_start, t_peak, t_stop: 상승 시작 · 첨두 · 끝 시각 [s]
    Returns:
        - Q_in: 유입 유량 [m³/s]
    """
    if t <= t_start or t >= t_stop:
        return base
    if t <= t_peak:
        return base + (peak - base) * (t - t_start) / (t_peak - t_start)
    return base + (peak - base) * (t_stop - t) / (t_stop - t_peak)


# ------------------------------------------------------------------
# 비선형 연립방정식 풀이
# ------------------------------------------------------------------
def newton(resid, x0, tol=1e-6, maxit=30):
    """
    Function: newton
        - 잔차 r(x) = 0 이 되는 x 를 반복으로 찾는 함수
        - 야코비안 J = ∂r/∂x 는 x 를 성분마다 조금씩 흔들어 유한차분으로 계산 (꽉 찬 행렬)
        - x ← x - J⁻¹·r. 잔차가 오히려 커지면 보폭을 절반으로 줄임
        - 선형이면 1회로 끝나고, 비선형이면 수렴할 때까지 반복
    Parameters:
        - resid: 잔차 함수 r(x)
        - x0: 초기 추정
        - tol: 허용치 (max|r| < tol)
        - maxit: 최대 반복
    Returns:
        - x: 수렴한 값
        - ok: 수렴 여부
        - it: 반복 횟수
    """
    x = np.array(x0, dtype=float)
    r = resid(x)
    for it in range(maxit):
        """Newton 반복: 수렴 확인 -> 자코비안 -> 수정량 계산"""
        if np.max(np.abs(r)) < tol:
            return x, True, it
        J = np.empty((len(x), len(x)))
        for j in range(len(x)):
            """미지수 j 하나만 조금 바꿔 잔차 변화로 자코비안 j 열을 채운다"""
            h = 1e-7 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (resid(xp) - r) / h
        dx = np.linalg.solve(J, -r)
        step, nr = 1.0, np.linalg.norm(r)
        while True: # 보폭 줄이기
            """잔차가 줄어들 때까지 보폭을 절반씩 줄임"""
            xn = x + step * dx
            rn = resid(xn)
            if np.linalg.norm(rn) < nr or step < 1 / 64:
                break
            step *= 0.5
        x, r = xn, rn
    return x, bool(np.max(np.abs(r)) < tol), maxit


# ------------------------------------------------------------------
# 결과 저장 경로
# ------------------------------------------------------------------
def result_path(name):
    """
    Function: result_path
        - 결과 그림 저장 경로. code/ 의 한 단계 위 result/ 폴더 (없으면 생성)
    Parameters:
        - name: 파일 이름 (예: "result.png")
    Returns:
        - out: 절대 경로
    """
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "result", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return os.path.normpath(out)
