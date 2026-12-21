"""
==========================
File: code/single/simulate.py
- 시간 반복 (t = 0 -> T, Δt 씩) 과 연속오차

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- stored_volume(net, H)                     : 관 안 저류량 Σ Ā·Δx
- kinematic_depths(net, Y2, Q2, Qext)       : Kinematic 노드 수심 (표시용)
- run(net, model, qext, ts, Q0, Y0)         : 한 모델 시간 반복 -> 시계열, 연속오차

==========================
사용처
- run/single_pipe.py        : run (모델별 계산)
==========================
"""
import numpy as np

from .section import normal_depth
from .fdm import link_props, kinematic_step
from .network import residual, bar_area, jac_pattern
from .solver import column_groups, newton_step


def stored_volume(net, H):
    """
    Function: stored_volume
        - 관 안 저류량 V = Σ Ā·Δx (구간 평균 단면적 x 길이, 통과노드 A_SN = 0)
    Parameters:
        - net: build_network 결과
        - H: 노드 수두 [m]
    Returns:
        - V [m³]
    """
    return float(np.sum(bar_area(net, H) * net["dx"]))


def kinematic_depths(net, Y2, Q2, Qext):
    """
    Function: kinematic_depths
        - Kinematic 노드 수심 (결과 표시용, 계산에는 쓰지 않음)
        - 노드 수심 = 붙은 구간 끝 수심 중 최댓값
        - 들어오는 구간: 하류단 수심 Y2, 나가는 구간: 상류단 수심 Y1 = Y(Ψ⁻¹(Q1/β)) = Q1 의 등류수심
    Parameters:
        - net: build_network 결과
        - Y2, Q2: 구간 하류단 수심 [m], 유량 [m³/s]
        - Qext: 노드별 외부 유입 [m³/s]
    Returns:
        - Y: 노드 수심 [m]
    """
    Y = np.zeros(net["nN"])
    for j in range(net["nL"]):
        u, d = net["up"][j], net["dn"][j]
        Q1 = Qext[u] + sum(Q2[k] for k in net["in_links"][u])
        Y1 = normal_depth(Q1, net["sec"][j], net["n"][j], net["S0"][j])
        Y[u] = max(Y[u], Y1)
        Y[d] = max(Y[d], Y2[j])
    return Y


def run(net, model, qext, ts, Q0, Y0):
    """
    Function: run
        - 한 모델을 ts[0] -> ts[-1] 까지 Δt 씩 계산
        - KINEMATIC: kinematic_step (구간마다 식 4-8)
        - DIFFUSIVE · DYNAMIC: newton_step 으로 residual = 0, 단계가 끝나면 다음 단계의 Ā^k 갱신
        - 끝나면 유입 · 유출 · 저류량으로 연속오차
    Parameters:
        - net: build_network 결과
        - model: "KINEMATIC" / "DIFFUSIVE" / "DYNAMIC"
        - qext: 시각 t -> 노드별 외부 유입 함수
        - ts: 시각 배열 [s] (간격 = Δt)
        - Q0, Y0: 초기 구간 유량 [m³/s], 노드 수심 [m]
    Returns:
        - out: {"t", "Q" (시각 x 구간), "Y" (시각 x 노드), "Q_in", "Q_out", "iters", "fail",
                "V_in", "V_out", "V0", "V_end", "mass_err"}
    """
    dt = ts[1] - ts[0]
    nN = net["nN"]
    Q_hist, Y_hist, iters, fail = [Q0.copy()], [Y0.copy()], [0], 0

    if model == "KINEMATIC":
        A2 = link_props(net, Y0[net["dn"]])[0] # 구간 하류단 단면적 (하류 노드 수심)
        V0 = float(np.sum(A2 * net["dx"]))
        for t in ts[1:]:
            A2, Q2, Y2 = kinematic_step(net, A2, qext(t), dt)
            Q_hist.append(Q2)
            Y_hist.append(kinematic_depths(net, Y2, Q2, qext(t)))
            iters.append(0)
        V_end = float(np.sum(A2 * net["dx"]))
    else:
        U = np.concatenate([net["z"] + Y0, Q0]) # 미지수 [H, Q]
        A_bar = bar_area(net, U[:nN])
        pattern = jac_pattern(net)
        groups = column_groups(pattern)
        V0 = stored_volume(net, U[:nN])
        for t in ts[1:]:
            U_old, A_bar_old, Qe = U, A_bar, qext(t) # 이전 시각 값, 새 시각 유입
            fun = lambda V: residual(net, model, V, U_old, A_bar_old, Qe, dt)
            U, it, ok = newton_step(fun, U_old, nN, groups, pattern)
            A_bar = bar_area(net, U[:nN]) # 다음 단계의 Ā^k
            Q_hist.append(U[nN:].copy())
            Y_hist.append(U[:nN] - net["z"])
            iters.append(it)
            fail += not ok
        V_end = stored_volume(net, U[:nN])

    Q = np.array(Q_hist)
    j_out = net["out_link"][net["out"][0]] # 방류구로 들어가는 구간
    Q_in = np.array([qext(t).sum() for t in ts])
    V_in = float(np.sum(dt * Q_in[1:])) # 후방 Euler: 새 시각 유량 x Δt
    V_out = float(np.sum(dt * Q[1:, j_out]))
    return {"t": ts, "Q": Q, "Y": np.array(Y_hist), "Q_in": Q_in, "Q_out": Q[:, j_out],
            "iters": np.array(iters), "fail": fail,
            "V_in": V_in, "V_out": V_out, "V0": V0, "V_end": V_end,
            "mass_err": 100.0 * ((V_in + V0) - (V_out + V_end)) / (V_in + V0)}
