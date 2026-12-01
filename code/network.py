"""
==========================
File: sve_network/code/network.py
- SWMM 노드–링크 관망: 노드 표 · 링크 표 -> 계산 격자 -> 잔차 F(U)
- 입력 링크를 N_SEG 구간으로 나누고 내부 격자점을 통과노드(JUNCTION, ASN = 0)로 둠
- 노드 유량 수지는 결합 행렬 C 로 계산: ΣQ = C·Q + Qext (관망으로 넓혀도 그대로 씀)

Date: 2026.12.01
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- build_network(nodes, links, n_seg, sec, n) : 노드 표·링크 표 -> 격자 (구간 링크, 통과노드, 결합 행렬 C)
- outfall_head(sec, net, i, Q_last)          : 방류구 수두 Z + min(Yc, YN) (식 3-15b)
- bar_area(sec, net, H)                      : 링크 평균 단면적 Ā (다음 단계의 Āᵗ)
- residual(sec, net, model, U, U_old, A_bar_old, Qext, dt) : 노드식(3-15a, 3-15b) + 링크식(3-14) 잔차 F(U)
- flood_rate(net, H, Q, Qext)                : 범람 유량 Σ max(ΣQ, 0) (지표까지 찬 노드)
- stored_volume(sec, net, H)                 : 저류량 Σ 링크 Ā·L + Σ 노드 A_SN·Y (SWMM 연속오차용)

===========================
미지수
- U = [H (노드 nN 개), Q (구간 링크 nL 개)]
- 예: 링크 2 개 × 5 구간 -> H 11 개 + Q 10 개 = 21 개
- 방류구의 H 도 미지수로 두고 잔차 H - (Z + min(Yc, YN)) = 0 (식 3-15b) 을 함께 풂

===========================
식 (SWMM Reference Manual Vol. II, Rossman, 2017)
- 노드식 (3-15a): AS·(H - Hᵗ) - Δt·ΣQ = 0,  AS = max(AS_MIN, ASN + Σ 링크 반쪽 수면적) (3-21, 3-22)
- 과부하 노드 (3-26, EXTRAN): -Δt·ΣQ = 0
- 범람 노드: H - (Z + Ymax) = 0
- 방류구 (3-15b): H - (Z + min(Yc, YN)) = 0
- 링크식 (3-14): c1·(Q - Qᵗ) + Q·ΔQ_friction - c2·ΔQ_inertia - ΔQ_pressure = 0

===========================
사용 예
    from network import build_network, residual, bar_area

===========================
"""
import numpy as np

from boundary import outfall_depth
from fdm import props, link_terms, link_residual, node_residual

AS_MIN = 12.566 * 0.3048 ** 2 # 최소 수면적 12.566 ft² = 1.167 m² (식 3-22)


def build_network(nodes, links, n_seg, sec, n):
    """
    Function: build_network
        - 노드 표 · 링크 표를 계산 격자로 바꾸는 함수
        - 링크마다 n_seg 구간: 내부 격자점 = 통과노드 (관저고 선형 보간, 외부 유입 없음)
        - 위상정렬: 들어오는 링크가 없는 노드부터 번호 (상류 번호 < 하류 번호)
        - 결합 행렬 C (nN × nL): 링크가 노드에서 나가면 -1, 들어오면 +1
    Parameters:
        - nodes: {이름: dict(kind="JUNCTION"/"OUTFALL", z=관저고, inflow=외부 유입 여부, ymax=맨홀 최대 깊이(선택))}
          (ymax 가 없으면 범람 판정 안 함. 내부 통과노드는 양 끝 노드 ymax 중 작은 값)
        - links: {이름: dict(up=상류 노드, dn=하류 노드, length=길이, sec=단면(선택), n=조도(선택))}
        - n_seg: 링크마다 구간 수 N
        - sec, n: 기본 단면, Manning 조도계수 (링크 표에 sec, n 이 없을 때)
    Returns:
        - net: 격자 정보 dict
    """
    names, kind, z, inflow, ymax = list(nodes), {}, {}, {}, {}
    for nm, nd in nodes.items():
        """입력 노드의 종류 · 관저고 · 외부 유입 여부 · 맨홀 최대 깊이"""
        kind[nm], z[nm], inflow[nm] = nd["kind"], nd["z"], nd["inflow"]
        ymax[nm] = nd.get("ymax", np.inf)
    seg = [] # (이름, 상류, 하류, 길이, 단면, 조도)
    for ln, L in links.items():
        """입력 링크마다 n_seg 구간으로 나누고 내부 격자점을 통과노드로 추가"""
        z_up, z_dn = nodes[L["up"]]["z"], nodes[L["dn"]]["z"]
        sec_l, n_l = L.get("sec", sec), L.get("n", n) # 링크별 단면 · 조도
        chain = [L["up"]]
        for k in range(1, n_seg):
            """내부 격자점 = 통과노드 (관저고 선형 보간, ASN = 0)"""
            nm = f"{ln}_n{k:02d}"
            names.append(nm)
            kind[nm], z[nm], inflow[nm] = "JUNCTION", z_up + (z_dn - z_up) * k / n_seg, False
            ymax[nm] = min(ymax[L["up"]], ymax[L["dn"]]) # 통과 맨홀 최대 깊이
            chain.append(nm)
        chain.append(L["dn"])
        for k in range(n_seg):
            """구간 링크: 이웃한 두 노드를 잇는 길이 L/n_seg 의 관"""
            seg.append((f"{ln}_s{k + 1:02d}", chain[k], chain[k + 1], L["length"] / n_seg, sec_l, n_l))

    indeg = {nm: 0 for nm in names}
    for _, u, d, *_ in seg:
        """들어오는 링크 수 (위상정렬용)"""
        indeg[d] += 1
    order, ready = [], [nm for nm in names if indeg[nm] == 0]
    while ready:
        """위상정렬: 들어오는 링크가 없는 노드부터 차례로 번호를 매김"""
        nm = ready.pop(0)
        order.append(nm)
        for _, u, d, *_ in seg:
            """nm 에서 나가는 링크의 하류 노드를 차례로 꺼냄"""
            if u == nm:
                indeg[d] -= 1
                if indeg[d] == 0:
                    ready.append(d)
    idx = {nm: i for i, nm in enumerate(order)}
    seg.sort(key=lambda s: idx[s[1]]) # 링크 번호도 상류부터

    nN, nL = len(order), len(seg)
    net = {"names": order, "links": [s[0] for s in seg], "nN": nN, "nL": nL,
           "kind": [kind[nm] for nm in order], "z": np.array([z[nm] for nm in order]),
           "inflow": np.array([inflow[nm] for nm in order]),
           "up": np.array([idx[s[1]] for s in seg]), "dn": np.array([idx[s[2]] for s in seg]),
           "dx": np.array([s[3] for s in seg])}
    net["slope"] = (net["z"][net["up"]] - net["z"][net["dn"]]) / net["dx"]
    net["sec"] = [s[4] for s in seg] # 구간 링크별 단면
    net["n"] = np.array([s[5] for s in seg], dtype=float) # 구간 링크별 Manning n
    net["beta"] = np.sqrt(net["slope"]) / net["n"] # 링크별 β = √S / n (식 4-6)
    C = np.zeros((nN, nL))
    for j in range(nL):
        """결합 행렬: 링크 j 가 상류 노드에서 나가고(-1) 하류 노드로 들어옴(+1)"""
        C[net["up"][j], j] = -1.0
        C[net["dn"][j], j] = +1.0
    net["C"] = C
    net["in_links"] = [list(np.where(net["dn"] == i)[0]) for i in range(nN)]
    net["out"] = [i for i in range(nN) if net["kind"][i] == "OUTFALL"] # 방류구 (미지수 아님)
    net["free"] = [i for i in range(nN) if net["kind"][i] != "OUTFALL"] # H 를 푸는 노드
    net["out_link"] = {i: int(np.where(net["dn"] == i)[0][0]) for i in net["out"]}
    net["ASN"] = np.zeros(nN) # 노드 자체 수면적 A_SN (통과노드 0)
    yfull = np.array([s["y_full"] for s in net["sec"]])
    top = np.zeros(nN)
    np.maximum.at(top, net["up"], yfull)
    np.maximum.at(top, net["dn"], yfull)
    net["crown"] = net["z"] + top # 노드에 붙은 가장 높은 관의 관정 (과부하 판정)
    net["extran"] = not all(sc.get("surcharge") == "SLOT" for sc in net["sec"]) # 과부하: EXTRAN (식 3-26) / SLOT
    net["rim"] = net["z"] + np.array([ymax[nm] for nm in order]) # 맨홀 지표 (범람 판정, 없으면 inf)
    net["rim"][net["out"]] = np.inf # 방류구는 범람 없음
    net["Y2_guess"] = 0.5 * yfull
    net["_ycache"] = {}
    return net


def outfall_head(sec, net, i, Q_last):
    """
    Function: outfall_head
        - 방류구 수두를 구하는 함수 (식 3-15b, 자유유출)
        - H = Z + Y*,  Y* = min(Yc, YN)
        - YN, Yc 는 방류구로 들어오는 링크의 단면 · 조도 · 경사로 계산
        - 같은 Q 는 저장해 다시 씀 (Newton 반복 중 같은 계산 반복 방지)
    Parameters:
        - sec: (사용 안 함, 링크별 단면은 net["sec"])
        - net: build_network 결과
        - i: 방류구 노드 번호
        - Q_last: 방류구로 들어오는 링크 유량 [m³/s]
    Returns:
        - H: 방류구 수두 [m]
    """
    j = net["out_link"][i]
    key = (i, float(Q_last))
    if key not in net["_ycache"]:
        if len(net["_ycache"]) > 5000:
            net["_ycache"].clear()
        net["_ycache"][key] = outfall_depth(max(key[1], 0.0), net["sec"][j], net["n"][j], net["slope"][j], "free")
    return net["z"][i] + net["_ycache"][key]


def bar_area(sec, net, H):
    """
    Function: bar_area
        - 링크 평균 단면적을 구하는 함수 (다음 시간 단계의 Āᵗ)
        - Ā = A(Ȳ),  Ȳ = (Y1 + Y2)/2, 링크마다 자기 단면 사용
    Parameters:
        - sec: (사용 안 함, 링크별 단면은 net["sec"])
        - net: build_network 결과
        - H: 노드 수두 [m]
    Returns:
        - A: 링크마다 평균 단면적 Ā [m²]
    """
    Y = H - net["z"]
    A, _, _ = props(net["sec"], 0.5 * (Y[net["up"]] + Y[net["dn"]])) # 링크마다 자기 단면
    return A


def residual(sec, net, model, U, U_old, A_bar_old, Qext, dt):
    """
    Function: residual
        - 전체 잔차 F(U) = [노드식 nN 개, 링크식 nL 개] (미지수 U = [H nN 개, Q nL 개] 와 같은 순서)
        - 노드식 (J1 · 통과노드, 3-15a): AS·(H - Hᵗ) - Δt·ΣQ,  AS = max(AS_MIN, ASN + Σ 링크 반쪽 수면적),  ΣQ = C·Q + Qext
        - 과부하 노드 (H > 관정, 3-26, EXTRAN 일 때만): 자유수면이 없으므로 저류 항 없이 -Δt·ΣQ = 0
          (SLOT 이면 관정 위도 같은 노드식, 단면 함수가 슬롯으로 이어 붙임)
          (SWMM 은 반복 대입으로 ΔH = -ΣQ / Σ∂Q/∂H, Newton 은 ΣQ = 0 을 직접 풂)
        - 범람 노드 (H ≥ 지표 Z + Ymax 이고 ΣQ > 0): H - (Z + Ymax) = 0, 넘친 유량 ΣQ 는 잃음 (SWMM 기본, 범람 면적 0)
        - 방류구 (O1, 3-15b): H - (Z + Y*),  Y* = min(Yc, YN) (마지막 링크 Q 로 계산)
        - 링크식 (3-14): c1·(Q - Qᵗ) + Q·ΔQ_friction - c2·ΔQ_inertia - ΔQ_pressure
    Parameters:
        - sec: (사용 안 함, 링크별 단면은 net["sec"])
        - net: build_network 결과
        - model: "DYNAMIC" / "DIFFUSIVE"
        - U, U_old: 미지수 [H, Q] (t+Δt, t)
        - A_bar_old: 링크 평균 단면적 Āᵗ
        - Qext: 노드별 외부 유입 Q_in(t+Δt)
        - dt: Δt
    Returns:
        - F: 잔차 (길이 = 미지수 개수 nN + nL)
    """
    nN = net["nN"]
    H, H_old = U[:nN], U_old[:nN]
    Q, Q_old = U[nN:], U_old[nN:]
    up, dn = net["up"], net["dn"]
    terms = link_terms(net["sec"], net["n"], Q, H[up], H[dn], net["z"][up], net["z"][dn],
                       net["dx"], A_bar_old, dt)
    F = np.empty(len(U))
    AS = net["ASN"].copy() # A_SN (통과노드 0)
    np.add.at(AS, up, terms["AS_up"]) # 링크 양 끝 노드에 수면적 (3-21)
    np.add.at(AS, dn, terms["AS_dn"])
    sumQ = net["C"] @ Q + Qext # ΣQ = C·Q + 외부 유입
    F[:nN] = node_residual(np.maximum(AS_MIN, AS), H, H_old, sumQ, dt) # 노드식 (3-15a)
    # 과부하 · 범람 상태: 시간 반복(run)이 단계 시작 때 정해 net["_sur"], net["_flood"] 에 고정해 둠
    # (Newton 반복 중 식이 바뀌며 흔들리지 않게). 고정값이 없으면 지금 H 로 판정
    surcharged = net.get("_sur") if net.get("_sur") is not None else (H > net["crown"]) & net["extran"]
    flooded = net.get("_flood") if net.get("_flood") is not None else (H >= net["rim"]) & (sumQ > 0.0)
    F[:nN] = np.where(surcharged, -dt * sumQ, F[:nN]) # 과부하 식 (3-26): 저류 없이 ΣQ = 0
    F[:nN] = np.where(flooded, H - net["rim"], F[:nN]) # 범람: 수두를 지표에 고정, 넘친 ΣQ 는 범람량
    for i in net["out"]:
        """방류구 행은 수두 조건으로 바꿈 (3-15b)"""
        F[i] = H[i] - outfall_head(sec, net, i, Q[net["out_link"][i]])
    F[nN:] = link_residual(model, Q, Q_old, terms) # 링크식 (3-14)
    return F


def flood_rate(net, H, Q, Qext):
    """
    Function: flood_rate
        - 범람 유량을 구하는 함수
        - 지표까지 찬 노드에서 넘치는 순유입 Σ max(ΣQ, 0)
    Parameters:
        - net: build_network 결과
        - H: 노드 수두 [m]
        - Q: 구간 링크 유량 [m³/s]
        - Qext: 노드별 외부 유입 [m³/s]
    Returns:
        - q_flood: 범람 유량 [m³/s]
    """
    sumQ = net["C"] @ Q + Qext
    at_rim = H >= net["rim"] - 1e-9
    return float(np.sum(np.maximum(sumQ, 0.0)[at_rim]))


def stored_volume(sec, net, H):
    """
    Function: stored_volume
        - 관망 저류량을 구하는 함수 (SWMM 연속오차와 같은 정의)
        - V = Σ 링크 Ā·L + Σ 노드 A_SN·Y (방류구 제외)
    Parameters:
        - sec: (사용 안 함, 링크별 단면은 net["sec"])
        - net: build_network 결과
        - H: 노드 수두 [m]
    Returns:
        - V: 저류량 [m³]
    """
    V_link = float(np.sum(bar_area(sec, net, H) * net["dx"]))
    Y = H - net["z"]
    V_node = float(np.sum((net["ASN"] * Y)[net["free"]]))
    return V_link + V_node
