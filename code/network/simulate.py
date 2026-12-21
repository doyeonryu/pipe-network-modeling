"""
==========================
File: code/network/simulate.py
- 관망 시간 반복: 단일관 시간 반복 (single/simulate.py run) 에 범람과 Newton 감쇠를 더함
- 연속오차에 범람량을 넣음: 100·[(V_in + V₀) − (V_out + V_flood + V_end)] / (V_in + V₀)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- run(net, model, qext, ts, Q0, Y0, damping)  : 한 모델 시간 반복 -> 시계열, 범람, 연속오차

==========================
단일관 (single) 에서 확장
- run                  <- single/simulate.py run         : 시간 반복 구조는 같고 다음을 더함
                          · Kinematic: 관 용량을 넘은 구간 (A₂ = A_full) 의 넘친 유량을 범람으로 셈
                          · Kinematic 초기 면적: 하류 노드 수심 대신 구간마다 자기 초기 유량의 등류 면적
                            (합류 · 경사가 바뀌는 노드에서 아래 관 수심을 받아 초기 저류가 남는 것을 막음)
                          · Diffusive · Dynamic: 범람 상태를 단계마다 고정, 지표를 넘으면 범람으로 바꿔 다시 풂, 감쇠 Newton
                          · 연속오차에 범람량 V_flood 포함, 결과에 Q_flood, V_flood 추가

그대로 쓰는 모듈
- single/simulate.py 의 stored_volume, kinematic_depths, single/fdm.py kinematic_step,
- single/network.py bar_area, jac_pattern, single/solver.py column_groups

==========================
사용처
- run/pipe_network.py       : run (모델별 계산)

==========================
"""
import numpy as np

from single.section import normal_depth
from single.fdm import kinematic_step
from single.network import bar_area, jac_pattern
from single.simulate import stored_volume, kinematic_depths
from single.solver import column_groups
from .fdm import link_props_network
from .network import residual
from .solver import newton_step


def run(net, model, qext, ts, Q0, Y0, damping=True):
    """
    Function: run
        - 한 모델을 ts[0] -> ts[-1] 까지 계산
        - Kinematic: single/fdm.py kinematic_step, 관 용량을 넘은 유입 (A₂ = A_full 인 구간의 Q₁ − Q₂ − Δx·ΔA₂/Δt) 은 범람
        - Diffusive · Dynamic: 범람 상태를 단계 시작 때 고정하고 감쇠 Newton 으로 풂,
          풀고 난 뒤 지표를 넘은 노드가 생기면 범람으로 바꿔 한 번 더 풂 (Rossman et al., 2020, EPANET 2.2 Status Checks), 순유입이 음수가 되면 다음 단계부터 해제
    Parameters:
        - net: build_network 결과 (net["rim"] = manhole_rim)
        - model: "KINEMATIC" / "DIFFUSIVE" / "DYNAMIC"
        - qext: 시각 t -> 노드별 외부 유입
        - ts: 시각 배열 (간격 = Δt)
        - Q0, Y0: 초기 구간 유량, 노드 수심 (single initial_state)
        - damping: Newton Armijo 감쇠 사용 여부
    Returns:
        - out: {"t", "Q", "Y", "Q_in", "Q_out", "Q_flood", "iters", "fail",
                "V_in", "V_out", "V_flood", "V0", "V_end", "mass_err"}
    """
    dt = ts[1] - ts[0]
    nN = net["nN"]
    Q_hist, Y_hist, iters, fail, Q_flood = [Q0.copy()], [Y0.copy()], [0], 0, [0.0]

    if model == "KINEMATIC":
        A_full = np.array([sec["A_full"] for sec in net["sec"]])
        Y2 = np.array([normal_depth(Q0[j], net["sec"][j], net["n"][j], net["S0"][j]) for j in range(net["nL"])])
        A2 = link_props_network(net, Y2)[0] # 구간 하류단 단면적 = 자기 초기 유량의 등류 면적
        V0 = float(np.sum(A2 * net["dx"]))
        for t in ts[1:]:
            Qe, A2_old = qext(t), A2
            A2, Q2, Y2 = kinematic_step(net, A2_old, Qe, dt)
            Q1 = (Qe + np.bincount(net["dn"], weights=Q2, minlength=nN))[net["up"]] # 구간 상류단 유입
            over = A2 >= A_full # 관 용량을 넘은 구간
            Q_flood.append(float(np.sum((Q1 - Q2 - net["dx"] * (A2 - A2_old) / dt)[over])))
            Q_hist.append(Q2)
            Y_hist.append(kinematic_depths(net, Y2, Q2, Qe))
            iters.append(0)
        V_end = float(np.sum(A2 * net["dx"]))
    else:
        U = np.concatenate([net["z"] + Y0, Q0])
        A_bar = bar_area(net, U[:nN])
        pattern = jac_pattern(net)
        groups = column_groups(pattern)
        V0 = stored_volume(net, U[:nN])
        flood = np.zeros(nN, dtype=bool) # 범람 중인 노드
        for t in ts[1:]:
            U_old, A_bar_old, Qe = U, A_bar, qext(t)
            for _ in range(2): # 지표를 넘은 노드가 생기면 범람으로 바꿔 한 번 더
                fun = lambda V: residual(net, model, V, U_old, A_bar_old, Qe, dt, flood)
                U, it, ok = newton_step(fun, U_old, nN, groups, pattern, damping)
                new = (U[:nN] > net["rim"] + 1e-6) & ~flood
                if not new.any():
                    break
                flood = flood | new
            sumQ = net["C"] @ U[nN:] + Qe
            Q_flood.append(float(np.sum(np.maximum(sumQ, 0.0)[flood]))) # 범람 노드에서 넘친 유량
            flood = flood & (sumQ > 0.0) # 순유입이 음수면 다음 단계부터 해제
            A_bar = bar_area(net, U[:nN])
            Q_hist.append(U[nN:].copy())
            Y_hist.append(U[:nN] - net["z"])
            iters.append(it)
            fail += not ok
        V_end = stored_volume(net, U[:nN])

    Q, Q_flood = np.array(Q_hist), np.array(Q_flood)
    out_links = [net["out_link"][i] for i in net["out"]] # 방류구로 들어가는 구간
    Q_in = np.array([qext(t).sum() for t in ts])
    V_in = float(np.sum(dt * Q_in[1:])) # 후방 Euler: 새 시각 유량 x Δt
    V_out = float(np.sum(dt * Q[1:, out_links]))
    V_flood = float(np.sum(dt * Q_flood[1:]))
    return {"t": ts, "Q": Q, "Y": np.array(Y_hist), "Q_in": Q_in, "Q_out": Q[:, out_links[0]], "Q_flood": Q_flood,
            "iters": np.array(iters), "fail": fail,
            "V_in": V_in, "V_out": V_out, "V_flood": V_flood, "V0": V0, "V_end": V_end,
            "mass_err": 100.0 * ((V_in + V0) - (V_out + V_flood + V_end)) / (V_in + V0)}
