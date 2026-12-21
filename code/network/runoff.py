"""
==========================
File: code/network/runoff.py
- 강우 -> 소유역 유출: SWMM 5.2 지표 유출 (비선형 저류지) + Modified Green-Ampt 침투 (Mein & Larson, 1973; Kale & Sahoo, 2011)
- 소유역 유출은 관망 수위에 영향을 받지 않으므로 미리 계산해 노드 유입 Q(t) 로 넘김

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- read_rainfall(path)                          : 강우 CSV (10 분 강우량 mm) -> 구간 시작 시각 [s], 강우 강도 [m/s]
- ga_init(suction, ksat, imd)                  : Green-Ampt 매개변수 · 초기 상태 (SWMM grnampt_setParams, grnampt_initState)
- ga_f2(f1, c1, ks, ts)                        : 포화 상층 누적 침투량 (SWMM grnampt_getF2, 적분형 Green-Ampt)
- ga_infil(ga, dt, irate, depth)               : 한 유출 시간 단계의 침투율 (SWMM grnampt_getInfil, Modified Green-Ampt)
- odesolve(y, x1, x2, eps, h1, derivs)         : 적응형 Runge-Kutta 적분 (SWMM odesolve.c, Cash & Karp, 1990 의 4·5 차, 단계 크기 자동 조절)
- ponded_depth(d, inflow, alpha, ds, dt)       : 저류 수심 적분 (SWMM updatePondedDepth, dd/dt = i - α(d - ds)^(5/3))
- subcatch_runoff(sc, t_rain, rain, dt, t_end) : 소유역 하나의 유출 Q(t) 와 물수지

==========================
식 (SWMM 5.2 User's Manual 3.4.1 · 3.4.2, SWMM 5.2 소스 subcatch.c · infil.c)
- 소유역 = 부분 면적 3 개: 불투수 저류 없음 (imperv·zero), 불투수 저류 있음 (imperv·(1 - zero)), 투수 (1 - imperv)
- 부분 면적마다 비선형 저류지: dd/dt = i - f - α·(d - ds)^(5/3), 유출 q = α·(d - ds)^(5/3) [m/s]
    α = W·√S / (A_x·n): A_x 는 불투수 두 부분 = 불투수 면적 전체, 투수 = 투수 면적, Manning 계수 1.0 (SI)
    ds = 저류 깊이 (불투수 저류 없음 부분은 0)
- 침투 f 는 투수 부분만 (Modified Green-Ampt), 증발 · 지하수 · 부분 면적 사이 흐름 없음 (모두 출구로)
- 소유역 유출 Q = Σ q·(부분 면적) [m³/s]

==========================
단일관 (single) 에서 확장
- 모두 새 함수: 단일관은 사인 유입만 (강우-유출 없음), 관망 --inflow RAINFALL 에서만 씀

==========================
SWMM 과 다른 점
- 강우 값은 그 시각에 시작하는 한 간격 (10 분) 동안의 강우량 (SWMM 강우계 VOLUME 형식), 간격 안에서 강도 일정

==========================
사용처
- run/pipe_network.py       : read_rainfall, subcatch_runoff (--inflow RAINFALL)

==========================
"""
import csv
from datetime import datetime

import numpy as np

from .config import M_SI, MEXP, ODETOL, GA_TOL, GA_ZERO

FT = 0.3048 # m / ft (SWMM Green-Ampt 경험식이 ft · in/hr 단위라 그 부분만 환산)

# odesolve 상수 (SWMM odesolve.c)
MAXSTP = 10000
TINY = 1.0e-30
SAFETY = 0.9
PGROW = -0.2
PSHRNK = -0.25
ERRCON = 1.89e-4 # = (5/SAFETY)^(1/PGROW)


def read_rainfall(path):
    """
    Function: read_rainfall
        - 강우 CSV (열: 일련번호, 날짜, 강우 (mm)) 읽기, 값 = 그 시각부터 한 간격 동안의 강우량
    Parameters:
        - path: CSV 경로
    Returns:
        - t: 구간 시작 시각 [s] (첫 기록 = 0)
        - rate: 구간 강우 강도 [m/s]
        - info: dict(start, step [s], total_mm, peak_mm)
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [[c.strip() for c in r] for r in csv.reader(f) if r]
    times = [datetime.fromisoformat(r[1]) for r in rows[1:]]
    depth = np.array([float(r[2]) for r in rows[1:]]) / 1000.0 # m
    t = np.array([(tm - times[0]).total_seconds() for tm in times])
    step = t[1] - t[0]
    info = dict(start=times[0], step=step, total_mm=depth.sum() * 1000, peak_mm=depth.max() * 1000)
    return t, depth / step, info


def ga_init(suction, ksat, imd):
    """
    Function: ga_init
        - Green-Ampt 매개변수와 초기 상태 (SWMM grnampt_setParams, grnampt_initState)
        - 상층 깊이 Lu = 4·√Ks[in/hr] / 12 [ft] (Rossman, 2016, SWMM Vol. I), 회복 상수 kr = Lu[ft] / 90000 [1/s],
          새 사상까지 마르는 시간 T_r = 5400 / Lu[ft] [s] (SWMM 경험식, 회복 계수 1)
    Parameters:
        - suction: 흡인수두 [m]
        - ksat: 포화 투수계수 [m/s]
        - imd: 최대 초기 부족량 (무차원)
    Returns:
        - ga: dict (S, Ks, IMDmax, Lu, Fumax, kr, Tr 와 상태 IMD, F, Fu, Sat, T)
    """
    lu_ft = 4.0 * np.sqrt(ksat / FT * 12.0 * 3600.0) / 12.0 # Ks [m/s] -> [in/hr]
    return dict(S=suction, Ks=ksat, IMDmax=imd, Lu=lu_ft * FT, Fumax=imd * lu_ft * FT,
                kr=lu_ft / 90000.0, Tr=5400.0 / lu_ft,
                IMD=imd, F=0.0, Fu=0.0, Sat=False, T=0.0)


def ga_f2(f1, c1, ks, ts):
    """
    Function: ga_f2
        - 포화 상층의 누적 침투량 F2 (SWMM grnampt_getF2): F2 - F1 - c1·ln((F2 + c1)/(F1 + c1)) = Ks·ts (Newton)
        - ts < 10 s 이고 F1 > 0.01·c1 이면 직접식 F2 = F1 + Ks·(1 + c1/F1)·ts
    Parameters:
        - f1: 처음 누적 침투량 [m]
        - c1: (흡인수두 + 저류 수심)·부족량 [m]
        - ks: 포화 투수계수 [m/s]
        - ts: 시간 [s]
    Returns:
        - f2: 끝 누적 침투량 [m] (최소 F1 + Ks·ts)
    """
    f2min = f1 + ks * ts
    if c1 == 0.0:
        return f2min
    if ts < 10.0 and f1 > 0.01 * c1:
        return max(f1 + ks * (1.0 + c1 / f1) * ts, f2min)
    f2 = f1
    c2 = c1 * np.log(f1 + c1) - ks * ts
    for _ in range(20):
        df2 = (f2 - f1 - c1 * np.log(f2 + c1) + c2) / (1.0 - c1 / (f2 + c1))
        if abs(df2) < GA_TOL:
            return max(f2, f2min)
        f2 -= df2
    return f2min


def _ga_add(ga, dF):
    """누적 침투량 F 와 상층 수분 Fu 에 dF 더함 (Fu ≤ Fumax)"""
    ga["F"] += dF
    ga["Fu"] = min(ga["Fu"] + dF, ga["Fumax"])


def _ga_sat(ga, dt, ia, depth):
    """포화 상층 침투 (SWMM grnampt_getSatInfil): ga_f2 로 F2, 공급보다 많으면 공급만큼 (포화 해제)"""
    if ia < GA_ZERO:
        return 0.0
    ga["T"] = ga["Tr"]
    dF = ga_f2(ga["F"], (ga["S"] + depth) * ga["IMD"], ga["Ks"], dt) - ga["F"]
    if dF > ia * dt:
        dF, ga["Sat"] = ia * dt, False
    _ga_add(ga, dF)
    return dF / dt


def ga_infil(ga, dt, irate, depth):
    """
    Function: ga_infil
        - 한 유출 시간 단계의 침투율 (SWMM grnampt_getInfil · getUnsatInfil · getSatInfil, Modified Green-Ampt)
        - 공급 ia = irate + depth/dt
        - 포화 전: ia ≤ Ks 이면 모두 침투 (Modified: 부족량 IMD 를 바꾸지 않음),
          ia > Ks 이면 Fs = Ks·(S + d)·IMD/(ia - Ks) 까지 모두 침투하고 그 뒤 포화 (ga_f2)
        - 비가 없으면 상층 수분 회복 (kr), T_r 보다 오래 마르면 새 사상 (IMD 다시 계산, F = 0)
    Parameters:
        - ga: ga_init 상태 (바뀜)
        - dt: 유출 시간 단계 [s]
        - irate: 강우 강도 [m/s]
        - depth: 저류 수심 [m]
    Returns:
        - f: 침투율 [m/s]
    """
    ks = ga["Ks"]
    ga["T"] -= dt
    ia = irate + depth / dt
    if ga["Sat"]:
        return _ga_sat(ga, dt, ia, depth)
    if ia < GA_ZERO: # 비 없음: 상층 수분 회복
        if ga["Fu"] <= 0.0:
            return 0.0
        dF = ga["kr"] * ga["Fumax"] * dt
        ga["F"] -= dF
        ga["Fu"] -= dF
        if ga["Fu"] <= 0.0:
            ga.update(Fu=0.0, F=0.0, IMD=ga["IMDmax"])
        elif ga["T"] <= 0.0: # 새 사상
            ga.update(IMD=(ga["Fumax"] - ga["Fu"]) / ga["Lu"], F=0.0)
        return 0.0
    if ia <= ks: # 강우 ≤ Ks: 모두 침투
        _ga_add(ga, ia * dt)
        return ia
    ga["T"] = ga["Tr"]
    Fs = ks * (ga["S"] + depth) * ga["IMD"] / (ia - ks) # 표층 포화에 필요한 침투량
    if ga["F"] > Fs: # 이미 포화
        ga["Sat"] = True
        return _ga_sat(ga, dt, ia, depth)
    if ga["F"] + ia * dt < Fs: # 이 단계 안에 포화 안 됨
        _ga_add(ga, ia * dt)
        return ia
    ts = max(dt - (Fs - ga["F"]) / ia, 0.0) # 이 단계 중 포화된 시간
    F2 = min(ga_f2(Fs, (ga["S"] + depth) * ga["IMD"], ks, ts), Fs + ia * ts)
    dF = F2 - ga["F"]
    _ga_add(ga, dF)
    ga["Sat"] = True
    return dF / dt


def _rkck(y, dydx, x, h, derivs):
    """Cash-Karp Runge-Kutta 한 단계 (SWMM rkck): 5 차 값과 4 · 5 차 차이 (오차 추정)"""
    a2, a3, a4, a5, a6 = 0.2, 0.3, 0.6, 1.0, 0.875
    b21 = 0.2
    b31, b32 = 3.0 / 40.0, 9.0 / 40.0
    b41, b42, b43 = 0.3, -0.9, 1.2
    b51, b52, b53, b54 = -11.0 / 54.0, 2.5, -70.0 / 27.0, 35.0 / 27.0
    b61, b62, b63, b64, b65 = 1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0
    c1, c3, c4, c6 = 37.0 / 378.0, 250.0 / 621.0, 125.0 / 594.0, 512.0 / 1771.0
    dc1, dc3, dc4, dc5, dc6 = c1 - 2825.0 / 27648.0, c3 - 18575.0 / 48384.0, c4 - 13525.0 / 55296.0, -277.0 / 14336.0, c6 - 0.25
    ak2 = derivs(x + a2 * h, y + b21 * h * dydx)
    ak3 = derivs(x + a3 * h, y + h * (b31 * dydx + b32 * ak2))
    ak4 = derivs(x + a4 * h, y + h * (b41 * dydx + b42 * ak2 + b43 * ak3))
    ak5 = derivs(x + a5 * h, y + h * (b51 * dydx + b52 * ak2 + b53 * ak3 + b54 * ak4))
    ak6 = derivs(x + a6 * h, y + h * (b61 * dydx + b62 * ak2 + b63 * ak3 + b64 * ak4 + b65 * ak5))
    ytemp = y + h * (c1 * dydx + c3 * ak3 + c4 * ak4 + c6 * ak6)
    yerr = h * (dc1 * dydx + dc3 * ak3 + dc4 * ak4 + dc5 * ak5 + dc6 * ak6)
    return ytemp, yerr


def _rkqs(y, dydx, x, htry, eps, yscal, derivs):
    """오차를 보며 한 단계 (SWMM rkqs): 오차가 크면 단계를 줄여 다시, 되면 다음 단계 크기 추정"""
    h = htry
    while True:
        ytemp, yerr = _rkck(y, dydx, x, h, derivs)
        errmax = abs(yerr / yscal) / eps
        if errmax > 1.0: # 오차가 큼: 단계를 줄여 다시 (최대 1/10 까지)
            htemp = SAFETY * h * errmax ** PSHRNK
            h = max(htemp, 0.1 * h) if h >= 0 else min(htemp, 0.1 * h)
            if x + h == x:
                return y, x, 0.0, 2
            continue
        hnext = SAFETY * h * errmax ** PGROW if errmax > ERRCON else 5.0 * h
        return ytemp, x + h, hnext, 0


def odesolve(y, x1, x2, eps, h1, derivs):
    """
    Function: odesolve
        - SWMM odesolve_integrate: x1 -> x2 까지 적응형 Runge-Kutta (Cash-Karp) 적분, 허용 오차 eps (상대)
        - 방정식 1 개 (저류 수심) 만 쓰므로 스칼라로 옮김
    Parameters:
        - y: 처음 값
        - x1, x2: 적분 구간
        - eps: 허용 오차
        - h1: 처음 단계 크기
        - derivs: dy/dx = derivs(x, y)
    Returns:
        - y: x2 에서의 값 (실패하면 SWMM 처럼 처음 값 그대로)
    """
    y0, x, h = y, x1, h1
    for _ in range(MAXSTP):
        dydx = derivs(x, y)
        yscal = abs(y) + abs(dydx * h) + TINY
        if (x + h - x2) * (x + h - x1) > 0.0: # 끝을 넘지 않게
            h = x2 - x
        y, x, hnext, err = _rkqs(y, dydx, x, h, eps, yscal, derivs)
        if err:
            return y0
        if (x - x2) * (x2 - x1) >= 0.0:
            return y
        if abs(hnext) <= 0.0:
            return y0
        h = hnext
    return y0


def ponded_depth(d, inflow, alpha, ds, dt):
    """
    Function: ponded_depth
        - 저류 수심 갱신 (SWMM updatePondedDepth): 저류 깊이 ds 까지는 채우기만,
          그 위는 dd/dt = inflow - α·(d - ds)^(5/3) 를 odesolve 로 적분 (허용 오차 ODETOL, 처음 단계 = 남은 시간)
    Parameters:
        - d: 처음 수심 [m]
        - inflow: 순 유입 (강우 - 침투) [m/s]
        - alpha: 유출 계수 α [m^(-2/3)/s]
        - ds: 저류 깊이 [m]
        - dt: 유출 시간 단계 [s]
    Returns:
        - d: 끝 수심 [m] (≥ 0)
    """
    if d + inflow * dt <= ds:
        return max(d + inflow * dt, 0.0)
    tx = dt
    if ds - d > 0.0 and inflow > 0.0: # 저류 깊이까지 채우는 시간
        tx -= (ds - d) / inflow
        d = ds
    if alpha > 0.0 and tx > 0.0:
        d = odesolve(d, 0.0, tx, ODETOL, tx, lambda t, y: inflow - alpha * max(y - ds, 0.0) ** MEXP)
    else:
        d += inflow * max(tx, 0.0)
    return max(d, 0.0)


def subcatch_runoff(sc, t_rain, rain, dt, t_end):
    """
    Function: subcatch_runoff
        - 소유역 하나를 유출 시간 단계 dt 로 0 -> t_end 계산 (SWMM subcatch_getRunoff · getSubareaRunoff)
        - 단계마다 부분 면적 3 개: 침투 (투수만) -> 저류 수심 -> 유출 q = α·(d - ds)^(5/3)
    Parameters:
        - sc: dict(area [m²], width [m], slope, imperv, zero_imperv, n_imperv, n_perv,
                   dstore [m], suction [m], ksat [m/s], imd)
        - t_rain, rain: read_rainfall 의 구간 시작 시각 [s], 강우 강도 [m/s]
        - dt: 유출 시간 단계 [s]
        - t_end: 계산 끝 시각 [s]
    Returns:
        - t: 시각 [s] (0, dt, 2dt, …)
        - Q: 그 시각의 소유역 유출 [m³/s]
        - bal: 물수지 dict(rain, infil, runoff, storage) [m³] 와 err [%]
    """
    A_imp, A_per = sc["imperv"] * sc["area"], (1.0 - sc["imperv"]) * sc["area"]
    subs = [ # (면적, α, 저류 깊이, 침투 여부)
        (A_imp * sc["zero_imperv"], sc["n_imperv"], A_imp, 0.0, False),
        (A_imp * (1.0 - sc["zero_imperv"]), sc["n_imperv"], A_imp, sc["dstore"], False),
        (A_per, sc["n_perv"], A_per, sc["dstore"], True),
    ]
    subs = [(a, M_SI * sc["width"] * np.sqrt(sc["slope"]) / (ax * n) if ax > 0 else 0.0, ds, inf)
            for a, n, ax, ds, inf in subs]
    ga = ga_init(sc["suction"], sc["ksat"], sc["imd"])
    depth = np.zeros(3)
    r_old = np.zeros(3) # 이전 시각 유출 [m/s] (관망에는 시각 사이를 직선 보간해 넣으므로 체적도 사다리꼴)
    t = np.arange(0.0, t_end + dt / 2, dt)
    Q = np.zeros_like(t)
    v_rain = v_inf = v_out = 0.0
    for k in range(1, len(t)):
        i = np.searchsorted(t_rain, t[k - 1], side="right") - 1 # 이 단계 처음 시각의 강우 구간
        p = rain[i] if t[k - 1] < t_rain[-1] + (t_rain[1] - t_rain[0]) else 0.0 # 기록이 끝나면 0
        q = 0.0
        for s, (a, alpha, ds, inf) in enumerate(subs):
            if a <= 0.0:
                continue
            f = ga_infil(ga, dt, p, depth[s]) if inf else 0.0
            if f >= p + depth[s] / dt: # 손실이 가진 물보다 많으면 저류 없음
                depth[s] = 0.0
            else:
                depth[s] = ponded_depth(depth[s], p - f, alpha, ds, dt)
            r = alpha * max(depth[s] - ds, 0.0) ** MEXP
            q += r * a
            v_rain += p * a * dt
            v_inf += f * a * dt
            v_out += (r_old[s] + r) / 2 * a * dt
            r_old[s] = r
        Q[k] = q
    storage = sum(depth[s] * subs[s][0] for s in range(3))
    err = (v_rain - v_inf - v_out - storage) / v_rain * 100 if v_rain > 0 else 0.0
    return t, Q, dict(rain=v_rain, infil=v_inf, runoff=v_out, storage=storage, err=err)
