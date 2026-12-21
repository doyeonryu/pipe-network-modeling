"""
==========================
File: code/network/fdm.py
- 관망 단면 값: 단일관 단면 값 (single/fdm.py link_props_single) 에 과부하 SLOT 을 이어 붙임
- 이 파일을 불러오면 single/ 의 link_props 가 link_props_network 로 바뀜
  (single/ 의 surface_area, momentum_terms, bar_area, stored_volume 이 슬롯 단면 값을 씀)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- slot_width(sec, Y)                 : Preissmann 슬롯 폭 (SWMM 5.2 Sjöberg 수정식)
- link_props_network(net, Y)         : link_props_single + 슬롯 (수면 폭, 관정 위 단면적)

==========================
단일관 (single) 에서 확장
- link_props_network   <- single/fdm.py link_props_single : 수심을 관정에서 자르던 단면 값에 슬롯을 이어 붙임
                          (Y/Y_full ≥ 0.985257 이면 W = 슬롯 폭, Y > Y_full 이면 A = A_full + W_slot·(Y − Y_full), R 은 만관 값)
                          single 의 link_props 자리를 바꿔 끼워 surface_area, momentum_terms, bar_area, stored_volume 이 이 값을 씀
- slot_width           (새 함수)                          : 단일관은 과부하가 없어 슬롯이 없음

그대로 쓰는 모듈
-  single/fdm.py 의 surface_area, net_inflow, continuity, momentum_terms, diffusive, dynamic, SWITCH, kinematic_step

==========================
사용처
- single/fdm.py, single/network.py, single/simulate.py : link_props 자리 (이 파일 끝에서 바꿈)
- simulate.py               : link_props_network (Kinematic 초기 단면적)

==========================
"""
import numpy as np

import single.fdm
import single.network
import single.simulate
from single.fdm import link_props_single
from .config import SLOT_CUTOFF, SLOT_UPPER, SLOT_COEF, SLOT_MIN


def slot_width(sec, Y):
    """
    Function: slot_width
        - Preissmann 슬롯 폭 (SWMM 5.2 부록 식 2, Rossman & Simon, 2022: Sjöberg (1982) 수정식)
        - Y/Y_full < 0.985257: 슬롯 없음 (0)
        - 0.985257 ≤ Y/Y_full ≤ 1.78: W_slot = W_max·0.5423·exp(-(Y/Y_full)^2.4)
        - Y/Y_full > 1.78: W_slot = 0.01·W_max
    Parameters:
        - sec: 단면 정보 (make_section)
        - Y: 수심 [m] (관정 위 포함, 배열 가능)
    Returns:
        - W_s: 슬롯 폭 [m]
    """
    yn = np.asarray(Y, dtype=float) / sec["y_full"]
    W_s = sec["width"] * np.where(yn > SLOT_UPPER, SLOT_MIN, SLOT_COEF * np.exp(-np.maximum(yn, 0.0) ** 2.4))
    return np.where(yn < SLOT_CUTOFF, 0.0, W_s)


def link_props_network(net, Y):
    """
    Function: link_props_network
        - 관망 단면 값: link_props_single (수심을 관정에서 자름) 에 SLOT 을 이어 붙임
        - sec["surcharge"] == "SLOT" 인 구간만: Y/Y_full ≥ 0.985257 이면 W = W_slot,
          Y > Y_full 이면 A = A_full + W_slot·(Y − Y_full), R 은 만관 값 그대로
        - 슬롯이 없는 구간 (단일관) 은 link_props_single 과 같음
    Parameters:
        - net: build_network 결과
        - Y: 구간마다 수심 [m] (길이 nL, 관정 위 포함)
    Returns:
        - A, W, R: 단면적 [m²], 수면 폭 [m], 동수반경 [m]
    """
    Y = np.asarray(Y, dtype=float)
    A, W, R = link_props_single(net, Y)
    for sec in {id(s): s for s in net["sec"] if s.get("surcharge") == "SLOT"}.values():
        idx = np.array([s is sec for s in net["sec"]]) # 이 단면을 쓰는 구간
        y = Y[idx]
        W_s = slot_width(sec, y)
        W[idx] = np.where(y >= SLOT_CUTOFF * sec["y_full"], W_s, W[idx]) # 슬롯 구간: 수면 폭 = 슬롯 폭
        A[idx] = np.where(y > sec["y_full"], sec["A_full"] + W_s * (y - sec["y_full"]), A[idx]) # 관정 위: 슬롯 단면적
    return A, W, R


# single/ 의 단면 값 함수를 관망용으로 바꿈 (단일관 구간은 값이 같음)
for _module in (single.fdm, single.network, single.simulate):
    _module.link_props = link_props_network
