"""
==========================
File: sve_network/code/boundary.py
- 경계조건과 초기조건을 만드는 코드
- 상류 유입 수문곡선, 하류 유출 수심, 초기조건 (마른 관 / 기저유량 등류)

Date: 2026.11.15
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- sine_inflow(t, peak, duration, base)     : 사인형 유입 수문곡선 (기저 유량 선택)
- outfall_depth(Q, sec, n, S0, kind)       : 유출 노드 수심 (자유 유출 / 등류)
- dry_initial(Z, y_min)                    : 마른 관 초기 수위·유량
- link_flows(net, Qext)                    : 일정 유입일 때 구간 링크 유량 (합류 포함)
- node_depths(net, Q)                      : 링크 유량의 등류수심으로 노드 수심
- initial_state(net, Qext_base)            : 관망(합류 포함) 기저유량 등류 초기조건
- base_initial(Z, Q_base, sec, n, S0)      : 기저 유량이 흐르는 관(젖은 관) 초기 수위·유량

===========================
조건
- 하류: 자유 유출 (SWMM free outfall: 유출 수심 = min(한계수심, 등류수심))
- 초기: 기저 유량이 흐르는 등류 상태 (initial_state, 합류 포함) 또는 마른 관 (dry_initial)

============================
식
- 사인 유입: Q_in(t) = max(base, peak·sin(πt / duration))  (0 ≤ t ≤ duration)
- 자유 유출 수심: y_out = min(Yc, YN)  (식 3-15b)
- 링크 유량: Q_j = Q_ext(상류 노드) + Σ 들어온 링크 유량 (상류부터)

============================
사용 예
from boundary import outfall_depth, initial_state
Q0, Y0 = initial_state(net, Qext_base)

============================
"""
import numpy as np

from section import normal_depth, critical_depth


def sine_inflow(t, peak, duration, base=0.0):
    """
    Function: sine_inflow
        - 사인형 유입 수문곡선
        - 0 ≤ t ≤ duration: Q = peak·sin(π·t / duration), 그 외: 0
        - 기저 유량 base 가 있으면 Q = max(base, 사인 유입) (첨두는 peak 그대로)
    Parameters:
        - t: 시각 [s]
        - peak: 첨두 유량 [m³/s]
        - duration: 유입 지속 시간 [s] (첨두는 duration/2)
        - base: 기저 유량 [m³/s] (0 = 마른 관 조건)
    Returns:
        - Q_in: 유입 유량 [m³/s]
    """
    q = peak * np.sin(np.pi * t / duration) if 0.0 <= t <= duration else 0.0
    return max(base, q)


def outfall_depth(Q, sec, n, S0, kind="free"):
    """
    Function: outfall_depth
        - 유출 노드에서의 수심을 정하는 함수 (하류 경계조건)
        - free  : min(한계수심, 등류수심)  (SWMM free outfall, dynamic / diffusive)
        - normal: 등류수심                (kinematic, 하류 영향이 상류로 전달되지 않음)
    Parameters:
        - Q: 유출 유량 [m³/s]
        - sec: 단면 정보 (section.make_section)
        - n: Manning 조도계수
        - S0: 관 경사
        - kind: 유출 조건 종류 ("free" / "normal")
    Returns:
        - y_out: 유출 수심 [m]
    """
    y_n = normal_depth(Q, sec, n, S0)
    if kind == "normal":
        return y_n
    return min(critical_depth(Q, sec), y_n)


def dry_initial(Z, y_min):
    """
    Function: dry_initial
        - 마른 관 초기조건을 만드는 함수
        - 수심을 0 대신 아주 작은 y_min 으로 둠 (A = 0 이면 Q²/A, 마찰항에서 0으로 나누기)
    Parameters:
        - Z: 격자점의 관저고 [m] (배열)
        - y_min: 최소 수심 [m]
    Returns:
        - H0: 초기 수위 = Z + y_min [m]
        - Q0: 초기 유량 = 0 [m³/s]
    """
    Z = np.asarray(Z, dtype=float)
    return Z + y_min, np.zeros_like(Z)


def link_flows(net, Qext):
    """
    Function: link_flows
        - 유입 Qext 가 일정하게 흐를 때 구간 링크마다 유량을 구하는 함수
        - 링크 번호 순 = 상류부터, 합류점에서는 들어온 링크 유량을 더함
    Parameters:
        - net: build_network 결과
        - Qext: 노드별 외부 유입 [m³/s]
    Returns:
        - Q: 구간 링크 유량 [m³/s]
    """
    Q = np.zeros(net["nL"])
    for j in range(net["nL"]):
        """링크 번호 순 = 상류부터: 링크 유량 = 상류 노드 외부 유입 + 들어온 링크 유량"""
        u = net["up"][j]
        Q[j] = Qext[u] + sum(Q[k] for k in net["in_links"][u])
    return Q


def node_depths(net, Q):
    """
    Function: node_depths
        - 노드 수심을 붙은 링크 유량의 등류수심으로 정하는 함수
        - 나가는 링크(방류구는 들어오는 링크)의 단면 · 조도 · 경사 사용
    Parameters:
        - net: build_network 결과
        - Q: 구간 링크 유량 [m³/s]
    Returns:
        - Y: 노드 수심 [m]
    """
    Y = np.zeros(net["nN"])
    for i in range(net["nN"]):
        """노드마다 붙은 링크로 등류수심"""
        out_l = np.where(net["up"] == i)[0]
        j = int(out_l[0]) if len(out_l) else int(net["in_links"][i][0])
        Y[i] = normal_depth(Q[j], net["sec"][j], net["n"][j], net["slope"][j])
    return Y


def initial_state(net, Qext_base):
    """
    Function: initial_state
        - 기저유량 등류 초기조건을 만드는 함수 (단일관 · 관망 공통, 합류 포함)
    Parameters:
        - net: build_network 결과
        - Qext_base: 노드별 기저 외부 유입 [m³/s]
    Returns:
        - Q0: 구간 링크 유량 [m³/s]
        - Y0: 노드 수심 [m]
    """
    Q0 = link_flows(net, Qext_base)
    return Q0, node_depths(net, Q0)


def base_initial(Z, Q_base, sec, n, S0):
    """
    Function: base_initial
        - 기저 유량이 흐르는 관(젖은 관) 초기조건을 만드는 함수
        - 관 전체가 기저 유량의 Manning 등류수심이라고 둠
          (하류 끝은 첫 단계에 자유 유출 수심으로 내려가며, 이 강하가 상류로 퍼짐)
    Parameters:
        - Z: 격자점의 관저고 [m] (배열)
        - Q_base: 기저 유량 [m³/s]
        - sec, n, S0: 단면, 조도계수, 관 경사
    Returns:
        - H0: 초기 수위 = Z + y_n(Q_base) [m]
        - Q0: 초기 유량 = Q_base [m³/s]
    """
    Z = np.asarray(Z, dtype=float)
    y_n = normal_depth(Q_base, sec, n, S0)
    return Z + y_n, np.full_like(Z, Q_base)
