"""
==========================
File: code/single/boundary.py
- 경계 조건과 초기 조건 설정
    : 상류 유입 수문곡선, 방류구 수심, 기저유량 등류 초기 상태

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- q_in(t, q_base, q_amp, t_in) : 상류 유입 Q_in(t) = q_base + q_amp·sin(πt/t_in)
- qext_at(net, t, inflow)       : 노드별 외부 유입 (유입 노드에만 Q_in)
- outfall_depth(Q, sec, n, S0)  : 방류구 수심 min(Y_c, Y_N) (식 3-15b)
- initial_state(net, Qext_base) : 기저유량 등류 초기 유량 · 수심

==========================
사용처
- network.py                : outfall_depth (방류구 수두 H = Z + Y)
- run/single_pipe.py        : qext_at, initial_state (유입, 초기 상태)

==========================
"""
import numpy as np

from .section import normal_depth, critical_depth


def q_in(t, q_base, q_amp, t_in):
    """
    Function: q_in
        - 상류 유입 수문곡선 (값은 run 입력 블록의 Q_BASE, Q_AMP, T_IN)
        - 0 ≤ t ≤ t_in: Q_in = q_base + q_amp·sin(πt / t_in), 그 뒤 q_base
    Parameters:
        - t: 시각 [s]
        - q_base: 기저유량 [m³/s]
        - q_amp: 사인 진폭 [m³/s] (첨두 q_base + q_amp, t = t_in / 2)
        - t_in: 유입 지속 시간 [s]
    Returns:
        - Q_in [m³/s]
    """
    return q_base + (q_amp * np.sin(np.pi * t / t_in) if 0.0 <= t <= t_in else 0.0)


def qext_at(net, t, inflow):
    """
    Function: qext_at
        - 노드별 외부 유입 배열 (유입 노드 J1 에만 Q_in(t), 나머지 0)
    Parameters:
        - net: build_network 결과
        - t: 시각 [s] (후방 Euler 라 새 시각 t^{k+1} 을 넣음)
        - inflow: q_in 의 값 dict(q_base, q_amp, t_in) (run 의 make_inflow)
    Returns:
        - Qext: 노드별 외부 유입 [m³/s]
    """
    return np.where(net["inflow"], q_in(t, **inflow), 0.0)


def outfall_depth(Q, sec, n, S0):
    """
    Function: outfall_depth
        - 방류구 수심 (SWMM free outfall, 식 3-15b): Y = min(Y_c, Y_N)
    Parameters:
        - Q: 방류구로 들어오는 유량 [m³/s]
        - sec: 마지막 구간의 단면 정보
        - n, S0: 마지막 구간의 조도계수, 경사
    Returns:
        - Y_out [m]
    """
    return min(critical_depth(Q, sec), normal_depth(Q, sec, n, S0))


def initial_state(net, Qext_base):
    """
    Function: initial_state
        - 기저유량 등류 초기 상태
        - 구간 유량: 상류부터 상류 노드 외부 유입 + 들어온 링크 유량 (단일관은 모두 Q0)
        - 노드 수심: 나가는 링크 (방류구는 들어오는 링크) 유량의 등류수심
    Parameters:
        - net: build_network 결과
        - Qext_base: 노드별 기저 외부 유입 [m³/s]
    Returns:
        - Q0: 구간 링크 유량 [m³/s]
        - Y0: 노드 수심 [m]
    """
    Q0 = np.zeros(net["nL"])
    for j in range(net["nL"]): # 링크 번호 순 = 상류부터
        u = net["up"][j]
        Q0[j] = Qext_base[u] + sum(Q0[k] for k in net["in_links"][u])

    Y0 = np.zeros(net["nN"])
    for i in range(net["nN"]):
        out_l = np.where(net["up"] == i)[0]
        j = int(out_l[0]) if len(out_l) else int(net["in_links"][i][0])
        Y0[i] = normal_depth(Q0[j], net["sec"][j], net["n"][j], net["S0"][j])
    return Q0, Y0
