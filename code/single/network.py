"""
==========================
File: code/single/network.py
- 노드 표 · 링크 표 -> 계산 격자로 설정(구간 링크, 통과노드, 결합 행렬 C)
- 격자 전체의 잔차 F(U) = [노드 식, 방류구 식, 링크 식] (Diffusive · Dynamic 의 Newton 에 넣는 식)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- build_network(nodes, links, n_seg)                      : 노드 표 · 링크 표 -> 격자 net (노드 11, 구간 링크 10)
- outfall_head(net, i, Q_last)                            : 방류구 수두 H = Z + min(Y_c, Y_N) (식 3-15b)
- bar_area(net, H)                                        : 구간 평균 단면적 Ā = A(Ȳ) (다음 단계의 Ā^k)
- residual(net, model, U, U_old, A_bar_old, Qext, dt)     : 잔차 F(U), 미지수 U = [H 11, Q 10]
- jac_pattern(net)                                       : 자코비안에서 0 이 아닐 수 있는 칸 (노드 · 링크 연결)

==========================
사용처
- run/single_pipe.py        : build_network (노드 · 링크 표 -> 계산 격자)
- simulate.py               : residual (Newton 에 넣는 식), bar_area (Ā^k 갱신), jac_pattern (열 묶음)

==========================
"""
import numpy as np

from .boundary import outfall_depth
from .fdm import link_props, surface_area, net_inflow, continuity, momentum_terms, SWITCH


def build_network(nodes, links, n_seg):
    """
    Function: build_network
        - 노드 표 · 링크 표를 계산 격자로 바꾸는 함수
        - 링크마다 n_seg 구간으로 나누고 내부 격자점을 통과노드로 둠
        - 구간은 자기 링크의 단면 · 조도를 그대로 가짐
        - 상류부터 번호를 매김 (상류 번호 < 하류 번호)
        - 결합 행렬 C (nN x nL): 링크가 노드에서 나가면 -1, 들어오면 +1 -> ΣQ = C·Q + Q_ext
    Parameters:
        - nodes: {이름: dict(kind="JUNCTION"/"OUTFALL", z=관저고, inflow=외부 유입 여부)}
        - links: {이름: dict(up=상류 노드, dn=하류 노드, length=길이, sec=단면 정보, n=Manning 조도계수)}
        - n_seg: 링크마다 구간 수
    Returns:
        - net: 격자 정보 dict
    """
    names = list(nodes)
    kind = {nm: nd["kind"] for nm, nd in nodes.items()}
    z = {nm: nd["z"] for nm, nd in nodes.items()}
    inflow = {nm: nd["inflow"] for nm, nd in nodes.items()}
    seg = [] # (이름, 상류 노드, 하류 노드, 길이, 단면, 조도)
    for ln, L in links.items():
        z_up, z_dn = z[L["up"]], z[L["dn"]]
        chain = [L["up"]]
        for k in range(1, n_seg):
            """통과노드: 관저고는 양 끝 사이 선형 보간, 외부 유입 없음"""
            nm = f"{ln}_n{k:02d}"
            names.append(nm)
            kind[nm], z[nm], inflow[nm] = "JUNCTION", z_up + (z_dn - z_up) * k / n_seg, False
            chain.append(nm)
        chain.append(L["dn"])
        for k in range(n_seg):
            seg.append((f"{ln}_s{k + 1:02d}", chain[k], chain[k + 1], L["length"] / n_seg, L["sec"], L["n"]))

    # 상류부터 번호 매기기: 들어오는 링크가 없는 노드부터 꺼내고, 꺼낸 노드의 하류를 차례로 추가
    indeg = {nm: 0 for nm in names}
    for _, u, d, *_ in seg:
        indeg[d] += 1
    order, ready = [], [nm for nm in names if indeg[nm] == 0]
    while ready:
        nm = ready.pop(0)
        order.append(nm)
        for _, u, d, *_ in seg:
            if u == nm:
                indeg[d] -= 1
                if indeg[d] == 0:
                    ready.append(d)
    idx = {nm: i for i, nm in enumerate(order)}
    seg.sort(key=lambda s: idx[s[1]])

    nN, nL = len(order), len(seg)
    net = {"names": order, "links": [s[0] for s in seg], "nN": nN, "nL": nL,
           "kind": [kind[nm] for nm in order],
           "z": np.array([z[nm] for nm in order]),
           "inflow": np.array([inflow[nm] for nm in order]),
           "up": np.array([idx[s[1]] for s in seg]),
           "dn": np.array([idx[s[2]] for s in seg]),
           "dx": np.array([s[3] for s in seg])}
    net["S0"] = (net["z"][net["up"]] - net["z"][net["dn"]]) / net["dx"]
    net["sec"] = [s[4] for s in seg]
    net["n"] = np.array([s[5] for s in seg], dtype=float)
    net["beta"] = np.sqrt(net["S0"]) / net["n"] # Kinematic β = √S0 / n (식 4-6)

    C = np.zeros((nN, nL))
    for j in range(nL):
        C[net["up"][j], j] = -1.0 # 상류 노드에서 나감
        C[net["dn"][j], j] = +1.0 # 하류 노드로 들어옴
    net["C"] = C
    net["in_links"] = [list(np.where(net["dn"] == i)[0]) for i in range(nN)]
    net["out"] = [i for i in range(nN) if net["kind"][i] == "OUTFALL"] # 노드 식 대신 방류구 식 (3-15b)
    net["free"] = [i for i in range(nN) if net["kind"][i] != "OUTFALL"] # 노드 식 (3-15a) 으로 푸는 노드
    net["out_link"] = {i: int(np.where(net["dn"] == i)[0][0]) for i in net["out"]} # 방류구 Yc, YN 계산용
    net["ASN"] = np.zeros(nN) # 맨홀 자체 수면적 (단일관 0)
    return net

def outfall_head(net, i, Q_last):
    """
    Function: outfall_head
        - 방류구 경계 조건 (식 3-15b, 자유 유출)
        - H = Z + min(Y_c, Y_N), Y_c · Y_N 은 방류구로 들어오는 구간의 단면 · 조도 · 경사로 계산
        - 같은 유량의 결과는 저장해 다시 씀
    Parameters:
        - net: build_network 결과
        - i: 방류구 노드 번호
        - Q_last: 방류구로 들어오는 구간 유량 [m³/s]
    Returns:
        - H: 방류구 수두 [m]
    """
    j = net["out_link"][i]
    cache = net.setdefault("_ycache", {})
    key = (i, float(Q_last))
    if key not in cache:
        cache[key] = outfall_depth(max(key[1], 0.0), net["sec"][j], net["n"][j], net["S0"][j])
    return net["z"][i] + cache[key]


def bar_area(net, H):
    """
    Function: bar_area
        - 구간 평균 단면적 Ā = A(Ȳ), Ȳ = (Y1 + Y2)/2 (식 3-16)
        - 시간 단계가 끝나면 다음 단계 관성 항의 Ā^k 로 씀
    Parameters:
        - net: build_network 결과
        - H: 노드 수두 [m]
    Returns:
        - A_bar: 구간마다 평균 단면적 [m²]
    """
    Y = H - net["z"]
    A_bar, _, _ = link_props(net, 0.5 * (Y[net["up"]] + Y[net["dn"]]))
    return A_bar


def residual(net, model, U, U_old, A_bar_old, Qext, dt):
    """
    Function: residual
        - 격자 전체 잔차 F(U) = [노드 식, 방류구 식, 링크 식] (Newton 이 0 으로 만드는 식)
        - 노드 (J1 ~ 통과노드): continuity (식 3-15a)
        - 방류구 (O1): H - outfall_head (식 3-15b)
        - 구간 링크: SWITCH[model] = diffusive 또는 dynamic (식 3-14)
    Parameters:
        - net: build_network 결과
        - model: "DIFFUSIVE" / "DYNAMIC"
        - U, U_old: 미지수 [H, Q] 의 새 값 U^{k+1} (Newton 현재 값), 이전 시각 값 U^k
        - A_bar_old: 이전 시각 구간 평균 단면적 Ā^k [m²]
        - Qext: 노드별 외부 유입 Q_ext^{k+1} [m³/s]
        - dt: Δt [s]
    Returns:
        - F: 잔차 (길이 nN + nL, U 와 같은 순서)
    """
    nN = net["nN"]
    H, H_old = U[:nN], U_old[:nN]
    Q, Q_old = U[nN:], U_old[nN:]
    F = np.empty(len(U))

    AS = surface_area(net, H)
    sumQ = net_inflow(net, Q, Qext)
    F[:nN] = continuity(AS, H, H_old, sumQ, dt) # 노드 식
    for i in net["out"]: # 방류구 행은 경계 조건으로 바꿈
        F[i] = H[i] - outfall_head(net, i, Q[net["out_link"][i]])

    terms = momentum_terms(net, H, Q, A_bar_old, dt)
    F[nN:] = SWITCH[model](Q, Q_old, terms) # 링크 식
    return F


def jac_pattern(net):
    """
    Function: jac_pattern
        - 자코비안에서 0 이 아닐 수 있는 칸 (희소 패턴), 노드 · 링크 연결로 정함
        - 노드 식 i: H_i, 붙은 구간 j 의 Q_j, 그 구간 양 끝 H (A_S 가 W(Y1), W(Ȳ) 로 H 를 씀)
        - 링크 식 j: Q_j, 양 끝 H (방류구 식은 H_i 와 들어오는 Q 만 써서 위 패턴 안에 들어감)
    Parameters:
        - net: build_network 결과
    Returns:
        - P: bool 배열 (식 nN + nL x 미지수 nN + nL), P[r, c] = 식 r 이 미지수 c 를 씀
    """
    nN, nL = net["nN"], net["nL"]
    P = np.zeros((nN + nL, nN + nL), dtype=bool)
    P[np.arange(nN), np.arange(nN)] = True # 노드 식 - 자기 H
    for j in range(nL):
        u, d = net["up"][j], net["dn"][j]
        for r in (u, d, nN + j): # 구간 j 의 양 끝 노드 식, 링크 식
            P[r, [u, d, nN + j]] = True
    return P
