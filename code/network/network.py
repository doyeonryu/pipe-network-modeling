"""
==========================
File: code/network/network.py
- 관망 격자: 링크별 구간 수 (Courant 기준), 맨홀 지표 (범람 판정)
- 관망 잔차: 단일관 잔차 (single/network.py residual) 에 범람 노드 식을 더함
- CFL 분석: 계산 결과의 링크별 Courant 수

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- courant_nseg(length, sec, n, S0, dt)                         : Courant 수 ≈ 1 이 되는 링크 구간 수 (만관 기준)
- split_links(nodes, links)                                    : 링크 표를 링크별 구간 수로 미리 나눈 노드 · 링크 표
- manhole_rim(net, nodes)                                      : 노드별 지표 Z + Y_max (범람 판정, 방류구 · 깊이 없음은 inf)
- residual(net, model, U, U_old, A_bar_old, Qext, dt, flood)   : single/network.py residual + 범람 노드 H − 지표 = 0
- courant_number(net, out)                                     : 시각 · 구간마다 C_r = (|Ū| + √(gĀ/W̄))·Δt/Δx

==========================
단일관 (single) 에서 확장
- residual             <- single/network.py residual     : 단일관 잔차를 그대로 부르고 범람 노드 행만 H − 지표 = 0 으로 바꿈
- split_links          (새 함수, build_network 앞 단계)  : single/network.py build_network 은 모든 링크가 같은 구간 수 n_seg,
                                                            관망은 링크마다 구간 수가 달라 링크 표를 미리 나눠 n_seg = 1 로 넣음
- courant_nseg         (새 함수)                          : 단일관은 구간 수를 입력값 5 로 고정, 관망은 Courant ≈ 1 로 정함
- manhole_rim          (새 함수)                          : 단일관은 맨홀 깊이 · 범람이 없음
- courant_number       (새 함수)                          : CFL 분석 (관망에서만)

그대로 쓰는 모듈
- single/network.py 의 build_network, outfall_head, bar_area, jac_pattern

==========================
사용처
- run/pipe_network.py       : courant_nseg, split_links, manhole_rim (격자), courant_number (CFL 분석)
- simulate.py               : residual (Newton 에 넣는 식)

==========================
"""
import numpy as np

from single.config import G, FUDGE_A, FUDGE_R
from single.section import section_props
from single.network import residual as residual_single
from .fdm import link_props_network


def courant_nseg(length, sec, n, S0, dt):
    """
    Function: courant_nseg
        - Courant 수 C ≈ 1 이 되도록 링크 구간 수를 정함 (Pachaly et al., 2022: C 가 1 에서 크게 벗어나지 않아야 SWMM 결과가 좋음)
        - Courant 길이 L_c = (V_full + √(g·Y_full))·Δt (SWMM 관 길이 보정과 같은 만관 기준)
        - 구간 수 N = max(1, round(L / L_c)) -> Δx = L/N, C = L_c/Δx
    Parameters:
        - length: 링크 길이 [m]
        - sec: 단면 정보 (make_section)
        - n: Manning 조도계수
        - S0: 관 경사
        - dt: Δt [s]
    Returns:
        - N: 구간 수
        - C: 그 때의 Courant 수 (만관 기준)
    """
    R_full = section_props(sec["y_full"], sec)[3][0]
    V_full = R_full ** (2.0 / 3.0) * np.sqrt(S0) / n
    L_c = (V_full + np.sqrt(G * sec["y_full"])) * dt
    N = max(1, int(round(length / L_c)))
    return N, L_c / (length / N)


def split_links(nodes, links):
    """
    Function: split_links
        - 링크 표를 링크별 구간 수 (links[이름]["n_seg"]) 로 미리 나눔 -> single/network.py build_network(…, n_seg=1) 에 넣음
        - 내부 격자점 = 통과노드: 관저고 선형 보간, 외부 유입 없음, 맨홀 깊이 = 양 끝 노드 중 작은 값
        - 구간 이름: {링크}_{k} (k = 1 … n_seg)
    Parameters:
        - nodes: {이름: dict(kind, z, inflow, ymax(선택))}
        - links: {이름: dict(up, dn, length, sec, n, n_seg)}
    Returns:
        - nodes2, links2: 나눈 노드 표, 구간 링크 표
    """
    nodes2, links2 = dict(nodes), {}
    for ln, L in links.items():
        up, dn, ns = L["up"], L["dn"], L["n_seg"]
        z_up, z_dn = nodes[up]["z"], nodes[dn]["z"]
        ymax = min(nodes[up].get("ymax", np.inf), nodes[dn].get("ymax", np.inf))
        chain = [up] + [f"{ln}_n{k:02d}" for k in range(1, ns)] + [dn]
        for k in range(1, ns):
            nodes2[chain[k]] = dict(kind="JUNCTION", z=z_up + (z_dn - z_up) * k / ns, inflow=False, ymax=ymax)
        for k in range(ns):
            links2[f"{ln}_{k + 1}"] = dict(up=chain[k], dn=chain[k + 1], length=L["length"] / ns, sec=L["sec"], n=L["n"])
    return nodes2, links2


def manhole_rim(net, nodes):
    """
    Function: manhole_rim
        - 노드별 맨홀 지표 = Z + Y_max (수두가 여기에 닿으면 범람)
        - 방류구와 Y_max 가 없는 노드는 inf (범람 없음)
    Parameters:
        - net: build_network 결과
        - nodes: 노드 표 (split_links 의 nodes2)
    Returns:
        - rim: 노드별 지표 [m]
    """
    rim = net["z"] + np.array([nodes[nm].get("ymax", np.inf) for nm in net["names"]])
    rim[net["out"]] = np.inf
    return rim


def residual(net, model, U, U_old, A_bar_old, Qext, dt, flood):
    """
    Function: residual
        - 관망 잔차: 단일관 잔차 (노드 식 3-15a, 방류구 3-15b, 링크 식 3-14) 에 범람 노드 식을 더함
        - 범람 노드 (flood = True): H − 지표 = 0, 넘친 순유입 ΣQ 는 잃음 (SWMM 기본, 범람 면적 0, Rossman, 2017, §3.3.6)
        - 과부하는 SLOT (fdm.link_props_network) 이라 노드 식이 그대로 이어짐
    Parameters:
        - net: build_network 결과 (net["rim"] = manhole_rim)
        - model: "DIFFUSIVE" / "DYNAMIC"
        - U, U_old: 미지수 [H, Q] (k+1, k)
        - A_bar_old: 이전 시각 Ā^k
        - Qext: 노드별 외부 유입 Q_ext^{k+1}
        - dt: Δt [s]
        - flood: 노드별 범람 상태 (시간 단계마다 고정, 수렴 후 바뀌면 다시 풂: Rossman et al., 2020, EPANET 2.2 Status Checks)
    Returns:
        - F: 잔차 (nN + nL)
    """
    F = residual_single(net, model, U, U_old, A_bar_old, Qext, dt)
    nN = net["nN"]
    F[:nN] = np.where(flood, U[:nN] - net["rim"], F[:nN])
    return F


def courant_number(net, out):
    """
    Function: courant_number
        - CFL 분석: 시각 · 구간마다 C_r = (|Ū| + √(gĀ/W̄))·Δt / Δx
        - Ȳ = 양 끝 노드 수심 평균, Ā, W̄ 는 관망 단면 값 (슬롯 포함)
    Parameters:
        - net: build_network 결과
        - out: simulate.run 결과 (t, Q, Y)
    Returns:
        - Cr: (시각 x 구간) Courant 수
    """
    dt = out["t"][1] - out["t"][0]
    Cr = np.empty_like(out["Q"])
    for k, (Q, Y) in enumerate(zip(out["Q"], out["Y"])):
        A, W, _ = link_props_network(net, 0.5 * (Y[net["up"]] + Y[net["dn"]]))
        A = np.maximum(A, FUDGE_A)
        Cr[k] = (np.abs(Q) / A + np.sqrt(G * A / np.maximum(W, FUDGE_R))) * dt / net["dx"]
    return Cr
