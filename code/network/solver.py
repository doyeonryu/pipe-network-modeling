"""
==========================
File: code/network/solver.py
- 관망 Newton: 단일관 Newton (single/solver.py newton_step, 감쇠 없음) 에 Armijo 감쇠를 더함 (과부하 수렴용)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- newton_step(fun, U0, nH, groups, pattern, damping)  : 감쇠 Newton (차분 자코비안은 single fd_jacobian)

==========================
단일관 (single) 에서 확장
- newton_step          <- single/solver.py newton_step   : Armijo 감쇠 (λ = 1, ½, …) 를 더함 (damping = False 면 단일관과 같음),
                                                            행렬을 못 풀거나 값이 발산하면 직전 값을 돌려주고 미수렴 처리

그대로 쓰는 모듈
- single/solver.py 의 column_groups, fd_jacobian

==========================
사용처
- simulate.py               : newton_step (Diffusive · Dynamic 한 시간 단계)

==========================
"""
import numpy as np

from single.config import HEAD_TOL, MAX_TRIALS, FD_EPS
from single.solver import fd_jacobian
from .config import ARMIJO, ARMIJO_STEPS


def newton_step(fun, U0, nH, groups, pattern, damping=True,
                head_tol=HEAD_TOL, max_trials=MAX_TRIALS, fd_eps=FD_EPS):
    """
    Function: newton_step
        - F -> J (열 묶음 차분) -> J·δ = −F -> U + λ·δ -> 수렴 판정 반복
        - damping = True: ‖F(U + λδ)‖ ≤ (1 − α·λ)·‖F(U)‖ 가 될 때까지 λ 를 절반씩 (Armijo, 1966; Pawlowski et al., 2006, 최대 ARMIJO_STEPS 번)
        - damping = False: λ = 1 (single/solver.py newton_step 과 같음)
        - 수렴: 감쇠 전 Newton 보폭 max|δH| ≤ head_tol (작은 λ 로 거짓 수렴 방지)
        - max_trials 안에 수렴하지 않으면 마지막 값, 행렬을 못 풀거나 발산하면 직전 값 (미수렴)
    Parameters:
        - fun: 잔차 함수 F(U)
        - U0: 초기 추정 (이전 시각 U^k)
        - nH: 노드 수 (U[:nH] = H)
        - groups, pattern: 열 묶음, 희소 패턴
        - damping: Armijo 감쇠 사용 여부
        - head_tol, max_trials, fd_eps: 수렴 조건, 최대 반복, 차분 간격 (single config)
    Returns:
        - U: 해 U^{k+1}
        - it: 반복 횟수
        - ok: 수렴 여부
    """
    U = U0.copy()
    F = fun(U)
    for it in range(1, max_trials + 1):
        J = fd_jacobian(fun, U, F, groups, pattern, fd_eps)
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return U, it, False
        if not np.all(np.isfinite(delta)):
            return U, it, False
        F_norm = np.linalg.norm(F)
        lam = 1.0
        for _ in range(ARMIJO_STEPS if damping else 1):
            U_try = U + lam * delta
            F_try = fun(U_try)
            if not damping or (np.all(np.isfinite(F_try)) and np.linalg.norm(F_try) <= (1.0 - ARMIJO * lam) * F_norm):
                break
            lam *= 0.5
        if not np.all(np.isfinite(F_try)):
            return U, it, False
        U, F = U_try, F_try
        if np.max(np.abs(delta[:nH])) <= head_tol:
            return U, it, True
    return U, max_trials, False
