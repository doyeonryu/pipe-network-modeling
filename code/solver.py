"""
==========================
File: sve_network/code/solver.py
- 비선형 연립방정식 F(U) = 0 을 Newton-Raphson 으로 푸는 코드
- 자코비안은 차분으로 만듦 (미지수 하나씩 바꿔 한 열씩)
- 수렴 판정은 SWMM 과 같게 수두 변화량: max|δH| ≤ HEAD_TOL (SWMM Reference Manual Vol. II p.47)

Date: 2026.12.01
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- fd_jacobian(fun, U, F0, fd_eps)                         : 전방 차분 자코비안
- newton_step(fun, U0, nH, head_tol, max_trials, fd_eps)  : Newton-Raphson 한 시간 단계

===========================
식
- 차분 자코비안: J[:, c] ≈ (F(U + h·e_c) - F(U)) / h,  h = fd_eps·max(1, |U_c|)
- Newton 갱신: J·δ = -F  ->  U ← U + λ·δ  (λ = 1, ½, ¼, … 잔차가 줄 때까지 감쇠)
- 수렴: max|δH| ≤ head_tol (U[:nH] 이 수두 H)
- 미수렴이면 잔차가 가장 작았던 값을 돌려줌

============================
사용 예
from solver import fd_jacobian, newton_step
U, k, ok = newton_step(fun, U_old, nN, HEAD_TOL, MAX_TRIALS, FD_EPS)

============================
"""
import numpy as np


def fd_jacobian(fun, U, F0, fd_eps):
    """
    Function: fd_jacobian
        - 전방 차분으로 자코비안을 만드는 함수
        - J[:, c] ≈ (F(U + h·e_c) - F(U)) / h,  h = fd_eps·max(1, |U_c|)
        - 미지수 하나씩 바꿔 한 열씩 채움
    Parameters:
        - fun: 잔차 함수 F(U)
        - U: 현재 추정값
        - F0: F(U)
        - fd_eps: 차분 상대 간격 (10⁻⁷)
    Returns:
        - J: 자코비안 (식 개수 × 미지수 개수)
    """
    J = np.zeros((len(F0), len(U)))
    for c in range(len(U)):
        """미지수(열) c 만 h 만큼 바꿔 잔차 변화로 J 의 c 열을 채움"""
        h = fd_eps * max(1.0, abs(U[c]))
        Up = U.copy()
        Up[c] += h
        J[:, c] = (fun(Up) - F0) / h
    return J


def newton_step(fun, U0, nH, head_tol, max_trials, fd_eps):
    """
    Function: newton_step
        - 한 시간 단계의 Newton-Raphson 함수
        - ① 잔차 F ② 차분 자코비안 J ③ J·δ = -F ④ U ← U + λ·δ ⑤ 수렴 판정
        - 초기 추정 = 직전 시간 값, 수렴: max|δH| ≤ head_tol
        - 잔차가 줄지 않으면 보폭 λ 를 절반씩 줄임 (감쇠, 최대 6번)
        - 행렬을 못 풀거나 max_trials 안에 수렴하지 않으면 잔차가 가장 작았던 값을 돌려줌
    Parameters:
        - fun: 잔차 함수 F(U)
        - U0: 초기 추정
        - nH: 노드 수 (U[:nH] = H, U[nH:] = Q)
        - head_tol: 수두 허용오차
        - max_trials: 최대 반복
        - fd_eps: 차분 상대 간격
    Returns:
        - U: 해
        - k: 반복 횟수
        - ok: 수렴 여부
    """
    U = U0.copy()
    F = fun(U)
    best_U, best_F = U.copy(), np.linalg.norm(F)
    for k in range(1, max_trials + 1):
        """Newton 반복: 잔차 -> 자코비안 -> J·δ = -F 풀기 -> (감쇠) 갱신 -> |δH| 판정"""
        J = fd_jacobian(fun, U, F, fd_eps)
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return best_U, k, False # 행렬을 못 풀면 미수렴 (잔차가 가장 작았던 값)
        if not np.all(np.isfinite(delta)):
            return best_U, k, False
        lam = 1.0
        for _ in range(6):
            """감쇠: 잔차가 줄어들 때까지 보폭을 절반으로 (1, ½, ¼, …)"""
            U_try = U + lam * delta
            F_try = fun(U_try)
            if np.all(np.isfinite(F_try)) and np.linalg.norm(F_try) < np.linalg.norm(F):
                break
            lam *= 0.5
        U, F = U_try, F_try
        if np.all(np.isfinite(F)) and np.linalg.norm(F) < best_F:
            best_U, best_F = U.copy(), np.linalg.norm(F)
        if lam == 1.0 and np.max(np.abs(delta[:nH])) <= head_tol:
            return U, k, True
        if lam < 1.0 and np.max(np.abs(lam * delta[:nH])) <= head_tol and np.linalg.norm(F) <= best_F:
            return U, k, True
    return best_U, max_trials, False
