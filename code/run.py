"""
==========================
File: sve_network/code/run.py
- 시간 반복 t = 0 -> T 를 수행하는 코드 (단일관 · 관망 공통)
- KINEMATIC: 구간마다 식 4-8 을 상류부터 풂 (fdm.kinematic_step)
- DIFFUSIVE · DYNAMIC: 매 Δt 마다 미지수 U = [H nN, Q nL] 를 Newton 으로 풂 (solver.newton_step)

Date: 2026.12.01
Author: 유도연
Class: 관망모델링

===========================
함수 구성
- kinematic_node_depths(net, Y2, Qe)                               : 운동파 노드 수심 (표시용)
- run(net, model, qext, ts, Q0, Y0, head_tol, max_trials, fd_eps) : 한 모델 계산 -> 시계열 · 연속오차

===========================
조건
- 과부하 상태 (EXTRAN): 직전 수두로 정해 한 시간 단계 동안 고정
- 범람: 맨홀 지표를 넘은 노드는 수두를 지표에 고정, 넘친 순유입은 범람량 (Diffusive · Dynamic)
        관 용량을 넘은 유입은 범람량 (Kinematic)

============================
식
- 연속오차 (SWMM Flow Routing Continuity):
    100·[(V_in + V0) - (V_out + V_flood + V_end)] / (V_in + V0)
- 저류량: Σ 링크 Ā·L + Σ 노드 A_SN·Y (Kinematic 은 Σ L·A2)
- 유입 · 유출량: 후방 오일러라 t+Δt 유량 × Δt 를 더함

============================
사용 예
from run import run
out = run(net, "DYNAMIC", qext, ts, Q0, Y0, HEAD_TOL, MAX_TRIALS, FD_EPS)

============================
"""
import numpy as np

from section import normal_depth
from fdm import props, kinematic_step
from network import residual, bar_area, stored_volume
from solver import newton_step


def kinematic_node_depths(net, Y2, Qe):
    """
    Function: kinematic_node_depths
        - 운동파 노드 수심을 정하는 함수 (계산에는 쓰지 않는 표시용 값)
        - 들어오는 구간이 있는 노드: 그 구간의 하류단 수심 Y2
        - 들어오는 구간이 없는 노드 (상류 끝): 그 시각 외부 유입의 등류수심 (나가는 구간의 단면 · 조도 · 경사)
    Parameters:
        - net: build_network 결과
        - Y2: 구간 하류단 수심
        - Qe: 노드별 외부 유입
    Returns:
        - Y: 노드 수심
    """
    Y = np.zeros(net["nN"])
    Y[net["dn"]] = Y2
    for i in range(net["nN"]):
        """상류 끝 노드는 외부 유입의 등류수심"""
        if not net["in_links"][i]:
            j = int(np.where(net["up"] == i)[0][0])
            Y[i] = normal_depth(Qe[i], net["sec"][j], net["n"][j], net["slope"][j])
    return Y


def run(net, model, qext, ts, Q0, Y0, head_tol, max_trials, fd_eps):
    """
    Function: run
        - 한 모델을 ts[0] -> ts[-1] 까지 계산하는 함수
        - KINEMATIC: 구간마다 식 4-8, 관 용량을 넘은 유입은 범람
        - DIFFUSIVE · DYNAMIC: 과부하 · 범람 상태를 고정하고 Newton 으로 U^(t+Δt) 를 풂
        - 끝나면 유입 · 유출 · 범람 · 저류량으로 연속오차 계산
    Parameters:
        - net: build_network 결과
        - model: "KINEMATIC" / "DIFFUSIVE" / "DYNAMIC"
        - qext: 시각 t -> 노드별 외부 유입 배열 함수
        - ts: 시각 배열 (간격 = Δt)
        - Q0, Y0: 초기 구간 링크 유량, 노드 수심 (boundary.initial_state)
        - head_tol: Newton 수두 허용오차
        - max_trials: Newton 최대 반복
        - fd_eps: 차분 상대 간격
    Returns:
        - out: {"t", "Q" (시각 × 링크), "Y" (시각 × 노드), "Q_in", "Q_out", "iters", "fail", "Q_flood",
                "V_in", "V_out", "V_flood", "V0", "V_end", "mass_err"}
    """
    dt = ts[1] - ts[0]
    nN = net["nN"]
    Y_hist, Q_hist, it_hist, fail = [], [], [0], 0
    V_flood, flood_hist = 0.0, [0.0] # 범람량 누적, 시각별 범람 유량

    if model == "KINEMATIC":
        Y2 = Y0[net["dn"]]
        A2 = props(net["sec"], Y2)[0] # 초기: 구간 하류단 단면적
        net["Y2_guess"][:] = Y2

        def store(Q2, Y2, t):
            """
            Function: store
                - 운동파 한 시각의 노드 수심 · 구간 유량을 기록하는 함수
                - 저류 = 구간 Σ L·A2 (식 4-7 의 저류 항)
            Parameters:
                - Q2: 구간 하류단 유량
                - Y2: 구간 하류단 수심
                - t: 시각
            Returns:
                - 저류량 [m³]
            """
            Y_hist.append(kinematic_node_depths(net, Y2, qext(t)))
            Q_hist.append(Q2.copy())
            return float(np.sum(net["dx"] * props(net["sec"], Y2)[0]))

        V0 = store(Q0, Y2, ts[0])
        for k in range(1, len(ts)):
            """시간 반복: 구간마다 상류부터 식 4-8 을 풀고 기록"""
            A2, Q2, Y2, qf = kinematic_step(None, net, A2, qext(ts[k]), dt, fd_eps)
            V_flood += dt * qf # 관 용량을 넘은 유입 = 범람
            flood_hist.append(qf)
            V_end = store(Q2, Y2, ts[k])
            it_hist.append(0)
    else:
        U = np.concatenate([net["z"] + Y0, Q0]) # 초기: H = Z + Y0, Q = Q0
        A_bar = bar_area(None, net, U[:nN]) # 초기 Ā

        def store(U):
            """
            Function: store
                - 한 시각의 노드 수심 · 구간 유량을 기록하는 함수
                - 저류 = Σ 링크 Ā·L + Σ 노드 A_SN·Y
            Parameters:
                - U: 미지수 [H nN, Q nL]
            Returns:
                - 저류량 [m³]
            """
            Y_hist.append(U[:nN] - net["z"])
            Q_hist.append(U[nN:].copy())
            return stored_volume(None, net, U[:nN])

        V0 = store(U)
        flood = np.zeros(nN, dtype=bool) # 범람 중인 노드
        for k in range(1, len(ts)):
            """시간 반복: 직전 값 고정 -> 과부하 · 범람 상태 고정 -> Newton 으로 U^(t+Δt) -> 다음 단계의 Āᵗ -> 기록"""
            Qe = qext(ts[k]) # 노드별 유입 Q_ext(t+Δt)
            U_old, A_bar_old = U.copy(), A_bar.copy() # 직전 시간 값
            net["_sur"] = (U_old[:nN] > net["crown"]) & net["extran"] # 과부하 상태 (EXTRAN): 직전 수두로 정해 이 단계 동안 고정
            fun = lambda V: residual(None, net, model, V, U_old, A_bar_old, Qe, dt)
            for _ in range(2):
                """이 단계에서 지표를 넘은 노드가 생기면 범람으로 바꿔 한 번 더 풂"""
                net["_flood"] = flood
                U, it, ok = newton_step(fun, U_old, nN, head_tol, max_trials, fd_eps)
                over = (U[:nN] > net["rim"] + 1e-6) & ~flood
                if not over.any():
                    break
                flood = flood | over
            sumQ = net["C"] @ U[nN:] + Qe
            qf = float(np.sum(np.maximum(sumQ, 0.0)[flood])) # 범람 노드에서 넘친 유량
            flood = flood & (sumQ > 0.0) # 순유입이 음수가 되면 다음 단계부터 범람 해제
            A_bar = bar_area(None, net, U[:nN]) # 다음 단계의 Āᵗ
            V_flood += dt * qf
            flood_hist.append(qf)
            V_end = store(U)
            it_hist.append(it)
            fail += not ok
        net["_sur"] = net["_flood"] = None # 상태 고정 해제

    Q = np.array(Q_hist)
    out_links = [net["out_link"][i] for i in net["out"]] # 방류구로 들어가는 링크
    Q_in = np.array([qext(t).sum() for t in ts]) # 모든 노드 외부 유입 합
    V_in = float(np.sum(dt * Q_in[1:])) # 후방 오일러: t+Δt 유량 × Δt
    V_out = float(np.sum(dt * Q[1:, out_links])) # 모든 방류구로 나간 양
    return {"t": ts, "Q": Q, "Y": np.array(Y_hist), "Q_in": Q_in, "Q_out": Q[:, out_links[0]],
            "iters": np.array(it_hist), "fail": fail, "Q_flood": np.array(flood_hist),
            "V_in": V_in, "V_out": V_out, "V_flood": V_flood, "V0": V0, "V_end": V_end,
            "mass_err": 100.0 * ((V_in + V0) - (V_out + V_flood + V_end)) / (V_in + V0)}
