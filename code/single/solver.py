"""
==========================
File: code/single/solver.py
- 비선형 연립방정식 F(U) = 0 을 Newton-Raphson 으로 풂 (차분 자코비안, 열 묶음)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- column_groups(pattern)                                                 : 같이 바꿔도 되는 열 묶음
- fd_jacobian(fun, U, F0, groups, pattern, fd_eps)                       : 전방 차분 자코비안 (열 묶음)
- newton_step(fun, U0, nH, groups, pattern, head_tol, max_trials, fd_eps): 한 시간 단계 Newton-Raphson

==========================
사용처
- simulate.py               : column_groups, newton_step (Diffusive · Dynamic 시간 반복)

==========================
"""
import numpy as np

from .config import HEAD_TOL, MAX_TRIALS, FD_EPS


def column_groups(pattern):
    """
    Function: column_groups
        - 같이 바꿔도 되는 열 (미지수) 끼리 묶음 (탐욕 색칠)
        - 두 열이 같은 행 (식) 에 함께 들어가면 다른 묶음, 아니면 같은 묶음
    Parameters:
        - pattern: 희소 패턴 (식 x 미지수, bool), pattern[r, c] = 식 r 이 미지수 c 를 씀
    Returns:
        - groups: 묶음 list, 묶음마다 열 번호 list
    """
    pattern = np.asarray(pattern, dtype=bool)
    groups, used = [], [] # 묶음별 열 번호, 묶음별 이미 쓰인 행
    for c in range(pattern.shape[1]):
        rows = pattern[:, c]
        for g, u in zip(groups, used):
            if not np.any(u & rows): # 겹치는 행이 없는 첫 묶음에 넣음
                g.append(c)
                u |= rows
                break
        else:
            groups.append([c])
            used.append(rows.copy())
    return groups


def fd_jacobian(fun, U, F0, groups, pattern, fd_eps=FD_EPS):
    """
    Function: fd_jacobian
        - 전방 차분 자코비안 J[:, c] ≈ (F(U + h·e_c) - F(U)) / h, h = fd_eps·max(1, |U_c|)
        - 묶음 안의 열을 한꺼번에 바꾸고, 잔차 변화를 열마다 자기 행 (패턴) 에 나눠 채움
    Parameters:
        - fun: 잔차 함수 F(U)
        - U: 현재 추정값
        - F0: F(U)
        - groups: column_groups 결과
        - pattern: 희소 패턴
        - fd_eps: 차분 상대 간격
    Returns:
        - J: 자코비안 (식 x 미지수)
    """
    J = np.zeros((len(F0), len(U)))
    for g in groups:
        h = fd_eps * np.maximum(1.0, np.abs(U[g]))
        Up = U.copy()
        Up[g] += h
        dF = fun(Up) - F0
        for c, hc in zip(g, h):
            rows = pattern[:, c]
            J[rows, c] = dF[rows] / hc
    return J


def newton_step(fun, U0, nH, groups, pattern, head_tol=HEAD_TOL, max_trials=MAX_TRIALS, fd_eps=FD_EPS):
    """
    Function: newton_step
        - 한 시간 단계 Newton-Raphson: F -> J -> J·δ = -F -> U + δ -> 수렴 판정 반복
        - 초기 추정 = 이전 시각 값, 수렴: max|δH| ≤ head_tol (SWMM p.47), 감쇠 없음
        - max_trials 안에 수렴하지 않으면 마지막 값을 돌려줌 (SWMM 과 같음)
    Parameters:
        - fun: 잔차 함수 F(U)
        - U0: 초기 추정 (이전 시각 U^k)
        - nH: 노드 수 (U[:nH] = H, U[nH:] = Q)
        - groups, pattern: 열 묶음, 희소 패턴
        - head_tol: 수두 허용오차 [m]
        - max_trials: 최대 반복
        - fd_eps: 차분 상대 간격
    Returns:
        - U: 해 U^{k+1}
        - it: 반복 횟수
        - ok: 수렴 여부
    """
    U = U0.copy()
    F = fun(U)
    for it in range(1, max_trials + 1):
        J = fd_jacobian(fun, U, F, groups, pattern, fd_eps)
        delta = np.linalg.solve(J, -F)
        U = U + delta
        F = fun(U)
        if np.max(np.abs(delta[:nH])) <= head_tol:
            return U, it, True
    return U, max_trials, False
