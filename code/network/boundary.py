"""
==========================
File: code/network/boundary.py
- 관망 유입: 노드마다 다른 유입 수문곡선 (단일관은 유입 노드 하나)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- qext_nodes(net, t, inflows) : 노드별 외부 유입, 유입 노드마다 q_in(t, 그 노드의 q_base, q_amp, t_in)
- qext_series(net, t, series) : 노드별 외부 유입, 시계열 (시각, 유량) 직선 보간 (소유역 유출)

==========================
단일관 (single)에서 확장한 모듈
- qext_nodes        <- single/boundary.py qext_at
    - qext_at: 유입 노드 모두에 같은 수문곡선 하나
- qext_series       (새 함수)
    - 단일관은 사인 유입만, 관망 RAINFALL 은 소유역 유출 시계열을 노드에 넣음

그대로 쓰는 모듈
- single/boundary.py 의 q_in, outfall_depth, initial_state (합류점 유량 합 포함)

==========================
사용처
- run/pipe_network.py     : qext_nodes (유입, 초기 기저유량), qext_series (RAINFALL 소유역 유출)

==========================
"""
import numpy as np

from single.boundary import q_in


def qext_nodes(net, t, inflows):
    """
    Function: qext_nodes
        - 노드별 외부 유입 Q_ext: inflows 에 있는 노드만 q_in(t, **inflows[노드]), 나머지 0
        - t = 0 이면 기저유량 (초기 등류 single initial_state 에 넣음)
    Parameters:
        - net: build_network 결과
        - t: 시각 [s]
        - inflows: {노드 이름: dict(q_base, q_amp, t_in)}
    Returns:
        - Qext: 노드별 외부 유입 [m³/s]
    """
    return np.array([q_in(t, **inflows[nm]) if nm in inflows else 0.0 for nm in net["names"]])


def qext_series(net, t, series):
    """
    Function: qext_series
        - 노드별 외부 유입을 시계열에서 직선 보간 (SWMM 도 유출 시각 사이 유출을 직선 보간해 관망에 넣음)
    Parameters:
        - net: build_network 결과
        - t: 시각 [s]
        - series: {노드 이름: (시각 [s], 유량 [m³/s])}
    Returns:
        - Qext: 노드별 외부 유입 [m³/s] (series 에 없는 노드 0)
    """
    return np.array([np.interp(t, *series[nm]) if nm in series else 0.0 for nm in net["names"]])
