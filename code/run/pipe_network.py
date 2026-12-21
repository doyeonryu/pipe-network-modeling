"""
==========================
File: code/run/pipe_network.py
- 1D Saint-Venant 방정식으로 합류가 있는 하수 관망의 수위 · 유량 변화를 푸는 실행 파일
- 식 · 풀이는 단일관 확정본 single/ 를 그대로 쓰고, 관망에서 더하는 것만 network/ 에서 불러 씀
    network: 링크별 구간 수 (Courant), 맨홀 지표 · 범람, 노드별 유입, 과부하 SLOT, Newton 감쇠, Courant 수

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

===========================
문제
- EPA SWMM 5.2 User's Manual Fig 2-1 관망 (SI 반올림) 에 노드별 유입이 들어올 때,
  각 노드의 수심 H 와 각 관의 유량 Q 의 시간 변화

    J1 -C1→ J2 -C2→ J4 -C4→ Out1
                     ↑
    J3 -C3───────────┘

- 유입 두 가지 (--inflow, 기본 RAINFALL)
    SIN      : 노드별 사인 유입 (INFLOWS)
    RAINFALL : 강우 (data/rainfall_20220808.csv) -> 소유역 S1 ~ S3 유출 (SWMM 비선형 저류지 + Modified Green-Ampt,
               network/runoff.py) -> J1 ~ J3, 기저유량 q_base 더함

===========================
기본 조건
- 관 길이: 120 m (4개), 경사 C1 1.50 %, C2 0.50 %, C3 1.25 %, C4 0.75 %
- 관저고: J1 29.2, J2 27.4, J3 28.3, J4 26.8, Out1 25.9 m
- 단면: 원형관 D = 0.30 m (C4 만 0.45 m), Manning n = 0.01, 과부하 SLOT
  (--section BOX 로 모든 관을 Box (B = Hb = 표의 D), --pipe 로 관마다 원형 / Box 와 크기를 바꿀 수 있음, Box 도 같은 SLOT 식)
- 맨홀 최대 깊이: 1.2 m (넘으면 범람, 넘친 물은 잃음, SWMM 기본 범람 면적 0)
- 방류구 Out1: FREE (min(한계수심, 등류수심))
- 격자: 링크마다 Courant 수 ≈ 1 (만관 기준) 이 되도록 구간 수를 정함 (--n-seg 를 주면 모든 링크 같은 구간 수)
- 시간 간격: Δt = 10 s, 계산 시간: SIN 12 시간, RAINFALL 강우 기록 + 2 시간 (16 시간)
- SIN 유입: J1 · J2 · J3 에 q_base + q_amp·sin(πt/t_in), q_base = 0.01, q_amp = 0.05 / 0.05 / 0.03 m³/s, t_in = 6 시간
- RAINFALL 소유역: 1.6 ha, 폭 121.9 m, 경사 0.5 %, 불투수 50 / 50 / 25 % (저류 없음 25 %), n 0.01 / 0.10,
  저류 1.3 mm, Green-Ampt 흡인수두 88.9 mm · Ks 12.7 mm/hr · 부족량 0.26, 유출 시간 단계 5 분
- 초기조건: 유입 노드마다 기저유량의 등류 (합류점은 들어온 유량의 합)
- 관 · 유입 값 바꾸기 (주지 않으면 위 값): --length-scale (관 길이 배율, 경사 유지), --slope-scale (경사 배율),
  --n (조도), --q-base (기저유량), --q-amp · --t-in · --inflow-nodes (SIN 진폭 · 지속 시간 · 유입 노드)

===========================
실행 예시

cd code
python run/pipe_network.py                                                 # 강우 유입, 모델 3개 계산, 유출 비교 그림 1장 (--all 과 동일)
python run/pipe_network.py --model KINEMATIC/DIFFUSIVE/DYNAMIC             # 모델 1개 계산, 그림 (Kinematic 외에는 자코비안 그림도)
python run/pipe_network.py --section BOX                                   # 모든 관 Box (B = Hb = 표의 D), 그림 이름에 _box (기본 _circular)
python run/pipe_network.py --pipe C2 BOX 0.4 0.3 --pipe C4 CIRCULAR 0.6    # 관마다 단면 · 크기 바꿈 (원형: D, Box: B Hb), 그림 이름에 바꾼 관 표시
python run/pipe_network.py --inflow SIN                                    # 노드 사인 유입 (모델 3개), 그림 이름에 _sin (기본 _rainfall)
python run/pipe_network.py --all --dt 5                                    # Δt 변경, 구간 수도 다시 정해져 Courant 수 ≈ 1 유지
python run/pipe_network.py --all --dt 20 --n-seg 3                         # 구간 수 고정, Δt 변경 -> Courant 수 증가
python run/pipe_network.py --inflow SIN --inflow-nodes J1 --t-in 1200 --q-amp 0.06 --t-end 7200   # J1 에만 20 분 사인 파 (지연 · 감쇠)
python run/pipe_network.py --length-scale 5 --slope-scale 0.5 --n 0.015    # 관 길이 x5, 경사 x0.5, 조도 0.015 (민감도)
python run/pipe_network.py --inflow SIN --t-in 300 --no-inertial-damping   # 5 분 사인 유입, 관성 감쇠 끔 (SWMM NONE)


===========================
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # (single, network 패키지)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from single import config
from single.config import ROOT, result_path
from single.section import make_section
from single.network import build_network, bar_area, jac_pattern
from single.boundary import initial_state
from single.solver import column_groups, fd_jacobian
from network.network import courant_nseg, split_links, manhole_rim, residual, courant_number
from network.config import RUNOFF_STEP
from network.boundary import qext_nodes, qext_series
from network.runoff import read_rainfall, subcatch_runoff
from network.simulate import run

_FONTS = {f.name for f in font_manager.fontManager.ttflist} # 설치된 글꼴
plt.rcParams["font.family"] = next((f for f in ("Pretendard", "Malgun Gothic") if f in _FONTS), "DejaVu Sans") # 그래프 한글: 설치된 첫 글꼴
plt.rcParams["axes.unicode_minus"] = False

# ── 입력 (관망, SI) ──────────────────────────────────────────────
MODELS = ["KINEMATIC", "DIFFUSIVE", "DYNAMIC"]
COLORS = {"KINEMATIC": "tab:blue", "DIFFUSIVE": "tab:orange", "DYNAMIC": "tab:green"} # 모델별 선 색 (tab10)
STYLES = {"KINEMATIC": "-", "DIFFUSIVE": "--", "DYNAMIC": "-"} # 모델별 선 모양: DIFFUSIVE 와 DYNAMIC 이 거의 같아 겹치므로 DIFFUSIVE 를 점선으로 위에
INFLOW_COLOR = "tab:gray" # 유입 선 색 (tab10)
N_MAN = 0.01 # 관 Manning n
L_PIPE = 120.0 # 관 길이 [m] (400 ft 반올림, 경사 유지)
SHAPES = {"CIRCULAR": "circle", "BOX": "box"} # 단면 이름 -> make_section 의 shape (단일관과 같음)
Y_MAX = 1.2 # 맨홀 최대 깊이 [m] (4 ft)
NODES = { # 노드 표: 종류, 관저고 Z, 외부 유입 (소유역 출구), 맨홀 깊이
    "J1": dict(kind="JUNCTION", z=29.2, inflow=True, ymax=Y_MAX), # S1 출구
    "J2": dict(kind="JUNCTION", z=27.4, inflow=True, ymax=Y_MAX), # S2 출구
    "J3": dict(kind="JUNCTION", z=28.3, inflow=True, ymax=Y_MAX), # S3 출구
    "J4": dict(kind="JUNCTION", z=26.8, inflow=False, ymax=Y_MAX), # 합류 (C2 + C3)
    "Out1": dict(kind="OUTFALL", z=25.9, inflow=False), # 방류구 (FREE)
}
LINKS = { # 링크 표: 상류 · 하류 노드, 길이, 단면 (원형: size = (D,), Box: size = (B, Hb)), 조도
    "C1": dict(up="J1", dn="J2", length=L_PIPE, shape="CIRCULAR", size=(0.30,), n=N_MAN), # 경사 1.50 %, D 0.30 m (1.0 ft)
    "C2": dict(up="J2", dn="J4", length=L_PIPE, shape="CIRCULAR", size=(0.30,), n=N_MAN), # 0.50 %, D 0.30 m
    "C3": dict(up="J3", dn="J4", length=L_PIPE, shape="CIRCULAR", size=(0.30,), n=N_MAN), # 1.25 %, D 0.30 m
    "C4": dict(up="J4", dn="Out1", length=L_PIPE, shape="CIRCULAR", size=(0.45,), n=N_MAN), # 0.75 %, D 0.45 m (1.5 ft)
}
SUBCATCHMENTS = { # 소유역 표 (--inflow RAINFALL: 강우 -> 출구 노드 유입)
    "S1": dict(outlet="J1", area_ha=1.6, width=121.9, slope=0.005, imperv=0.50),
    "S2": dict(outlet="J2", area_ha=1.6, width=121.9, slope=0.005, imperv=0.50),
    "S3": dict(outlet="J3", area_ha=1.6, width=121.9, slope=0.005, imperv=0.25),
}
SUBCATCH_COMMON = dict(n_imperv=0.01, n_perv=0.10, dstore_mm=1.3, zero_imperv=0.25,
                       ga_suction_mm=88.9, ga_ksat_mmhr=12.7, ga_imd=0.26) # Green-Ampt
T_IN = 6 * 3600.0 # SIN 유입 지속 시간 [s] (매뉴얼 2.4: 6 시간 사상)
INFLOWS = { # SIN 노드 유입 (S1 = S2 > S3, C2 만관 넘게), q_base 는 RAINFALL 기저유량으로도 씀
    "J1": dict(q_base=0.01, q_amp=0.05, t_in=T_IN),
    "J2": dict(q_base=0.01, q_amp=0.05, t_in=T_IN),
    "J3": dict(q_base=0.01, q_amp=0.03, t_in=T_IN),
}
RAIN_FILE = "rainfall_20220808.csv" # data/ 의 강우 (2022-08-08 10:00 ~ 23:50, 10 분 강우량 mm)
DT, T_END = 10.0, 12 * 3600.0 # Δt [s], SIN 계산 시간 [s] (매뉴얼 2.4: 12 시간)
RAIN_AFTER = 2 * 3600.0 # RAINFALL 계산 시간 = 강우 기록 + 2 시간 [s]
DAMPING = True # Newton Armijo 감쇠 (관망 과부하 수렴용)


def parse_args(argv=None):
    """
    Function: parse_args
        - 실행 인자: 모델, 모델 3개 전체, Δt, 구간 수 (주지 않으면 Courant 기준), 관 단면 (--section 모든 관, --pipe 관마다, 주지 않으면 LINKS 표)
        - --pipe 는 {관 이름: (단면 이름, 크기)} 로 바꿔 둠
        - 유입: SIN (노드 사인) / RAINFALL (강우 CSV -> 소유역 유출), 계산 시간을 주지 않으면 유입에 맞춤
        - 관 · 유입 값: 길이 · 경사 배율, 조도, 기저유량, SIN 진폭 · 지속 시간 · 유입 노드 (주지 않으면 표 그대로)
    """
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, default=None, help="모델 (없으면 3개 모두)")
    p.add_argument("--all", action="store_true", help="모델 3개 모두 (인자 없이 실행한 것과 같음)")
    p.add_argument("--dt", type=float, default=DT, help="Δt [s]")
    p.add_argument("--inflow", type=str.upper, choices=["SIN", "RAINFALL"], default="RAINFALL",
                   help="유입: RAINFALL (강우 -> 소유역 S1 ~ S3 유출, 기본) / SIN (노드 사인)")
    p.add_argument("--rain", default=os.path.join(ROOT, "data", RAIN_FILE), help="강우 CSV (RAINFALL)")
    p.add_argument("--t-end", type=float, default=None, help="계산 시간 [s] (없으면 SIN 12 시간, RAINFALL 강우 기록 + 2 시간)")
    p.add_argument("--n-seg", type=int, default=None, help="모든 링크 구간 수 (없으면 링크마다 Courant ≈ 1)")
    p.add_argument("--pipe", nargs="+", action="append", default=[], metavar="LINK SHAPE SIZE",
                   help="관 단면 바꾸기 (여러 번 가능): --pipe C2 BOX 0.4 0.3 (B Hb, Hb 빼면 정사각형) / --pipe C4 CIRCULAR 0.6 (D)")
    p.add_argument("--section", type=str.upper, choices=list(SHAPES), default=None,
                   help="모든 관 단면 (없으면 LINKS 표), BOX 는 B = Hb = 표의 D, 관마다는 --pipe 가 우선")
    # 관 · 유입 값 바꾸기 (주지 않으면 표 그대로)
    p.add_argument("--length-scale", type=float, default=1.0, help="모든 관 길이 배율 (경사 유지: 관저고 낙차도 같은 배율)")
    p.add_argument("--slope-scale", type=float, default=1.0, help="모든 관 경사 배율 (Out1 관저고 기준으로 낙차를 줄이거나 늘림)")
    p.add_argument("--n", type=float, default=None, help="모든 관 Manning n (없으면 LINKS 표)")
    p.add_argument("--q-base", type=float, default=None, help="기저유량 [m³/s] (SIN · RAINFALL, 없으면 INFLOWS 표)")
    p.add_argument("--q-amp", type=float, default=None, help="SIN 진폭 [m³/s], 사인 노드 모두 같은 값 (없으면 INFLOWS 표 노드별)")
    p.add_argument("--t-in", type=float, default=None, help="SIN 유입 지속 시간 [s] (없으면 INFLOWS 표 6 시간)")
    p.add_argument("--inflow-nodes", nargs="+", choices=list(INFLOWS), default=None,
                   help="SIN 을 넣을 노드 (나머지는 기저유량만, 없으면 모두)")
    p.add_argument("--no-inertial-damping", action="store_true",
                   help="관성 항 σ 감쇠 끔 (SWMM NONE, 기본은 켬 = PARTIAL)")
    a = p.parse_args(argv)
    for name in ("length_scale", "slope_scale", "n", "t_in"):
        if getattr(a, name) is not None and getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} 는 0 보다 커야 함")
    pipes = {}
    for item in a.pipe:
        ln, shape = item[0], item[1].upper() if len(item) > 1 else ""
        try:
            size = tuple(float(v) for v in item[2:])
        except ValueError:
            size = ()
        if ln not in LINKS or shape not in SHAPES or not 1 <= len(size) <= (1 if shape == "CIRCULAR" else 2) or min(size) <= 0:
            p.error(f"--pipe {' '.join(item)}: 관 이름 ({' / '.join(LINKS)}) 다음에 CIRCULAR D 또는 BOX B [Hb] (m)")
        pipes[ln] = (shape, size)
    a.pipe = pipes
    return a


# ── 격자 · 계산 ───────────────────────────────────────────────────
def node_table(a):
    """노드 표 (--length-scale, --slope-scale): 관저고 Z = Z_Out1 + (Z - Z_Out1) x 길이 배율 x 경사 배율 (모든 관 같은 배율)"""
    z0 = min(nd["z"] for nd in NODES.values()) # 방류구 (가장 낮은 노드)
    f = a.length_scale * a.slope_scale
    return {nm: dict(nd, z=z0 + (nd["z"] - z0) * f) for nm, nd in NODES.items()}


def link_table(a):
    """링크 표 (--length-scale, --n)"""
    return {ln: dict(L, length=L["length"] * a.length_scale, n=a.n or L["n"]) for ln, L in LINKS.items()}


def inflow_table(a):
    """SIN 노드 유입 표 (--q-base, --q-amp, --t-in, --inflow-nodes), RAINFALL 은 이 표의 q_base 만 씀"""
    nodes = a.inflow_nodes or list(INFLOWS)
    return {nm: dict(q_base=q["q_base"] if a.q_base is None else a.q_base,
                     q_amp=(q["q_amp"] if a.q_amp is None else a.q_amp) if nm in nodes else 0.0,
                     t_in=a.t_in or q["t_in"]) for nm, q in INFLOWS.items()}


def pipe_section(shape, size):
    """
    Function: pipe_section
        - 단면 이름 · 크기 -> 단면 정보 (single make_section) + 과부하 SLOT
    Parameters:
        - shape: CIRCULAR / BOX
        - size: 원형 (D,), Box (B, Hb) (Hb 를 빼면 B 와 같음) [m]
    Returns:
        - sec: 단면 정보 (surcharge = "SLOT")
    """
    if shape == "CIRCULAR":
        sec = make_section(SHAPES[shape], D=size[0])
    else:
        sec = make_section(SHAPES[shape], B=size[0], Hb=size[-1])
    return dict(sec, surcharge="SLOT")


def sec_label(sec):
    """단면 표시 (출력 · 그림 제목용): Circular D 0.30 m / Box 0.40 x 0.30 m"""
    if sec["shape"] == "circle":
        return f"Circular D {sec['D']:.2f} m"
    return f"Box {sec['B']:.2f} x {sec['Hb']:.2f} m"


def link_shape(a, ln):
    """관 하나의 (단면 이름, 크기): --pipe > --section (크기는 표 그대로, Box 는 정사각형) > LINKS 표"""
    L = LINKS[ln]
    return a.pipe.get(ln) or ((a.section, L["size"]) if a.section else (L["shape"], L["size"]))


def pipe_tag(a):
    """--pipe 로 바꾼 관 표시 (그림 이름용, 예: _C2-box0.4x0.3), 바꾼 관이 없으면 빈 문자열"""
    return "".join(f"_{ln}-{shape.lower()}{'x'.join(f'{v:g}' for v in size)}" for ln, (shape, size) in a.pipe.items())


def param_tag(a, inflow=True):
    """바꾼 관 · 유입 값 표시 (그림 이름용, 예: _L5_S0.5_n0.015_J1_amp0.06_tin1200), 바꾼 값이 없으면 빈 문자열"""
    tag = "".join(f"_{k}{v:g}" for k, v in (("L", a.length_scale), ("S", a.slope_scale)) if v != 1.0)
    tag += f"_n{a.n:g}" if a.n else ""
    if inflow:
        tag += f"_qb{a.q_base:g}" if a.q_base is not None else ""
        if a.inflow == "SIN":
            tag += "_" + "-".join(a.inflow_nodes) if a.inflow_nodes else ""
            tag += f"_amp{a.q_amp:g}" if a.q_amp is not None else ""
            tag += f"_tin{a.t_in:g}" if a.t_in else ""
    return tag


def run_tag(a, inflow=True):
    """그림 이름 꼬리: _{유입}_{단면} + --pipe 로 바꾼 관 + 바꾼 관 · 유입 값 (예: _rainfall_circular, _sin_box_C2-box0.4x0.3_L5), 자코비안은 유입 없이"""
    return (f"_{a.inflow.lower()}" if inflow else "") + f"_{(a.section or 'circular').lower()}" + pipe_tag(a) + param_tag(a, inflow)


def inflow_note(a):
    """유입 표시 (그림 제목용)"""
    if a.inflow == "RAINFALL":
        return "inflow RAINFALL 2022-08-08 10:00" + (f", baseflow {a.q_base:g} m³/s" if a.q_base is not None else "")
    inf = inflow_table(a)
    on = [nm for nm, q in inf.items() if q["q_amp"] > 0]
    amps = sorted({q["q_amp"] for q in inf.values() if q["q_amp"] > 0})
    return (f"inflow SIN ({'/'.join(on)}, amp {'/'.join(f'{v:g}' for v in amps)} m³/s, "
            f"{inf[on[0]]['t_in'] / 60:g} min, baseflow {inf[on[0]]['q_base']:g})" if on else "inflow SIN (baseflow only)")


def sections_note(a):
    """관 단면 표시 (그림 제목용, 같은 단면끼리 묶음, 예: C1/C2/C3 Circular D 0.30 m, C4 Circular D 0.45 m)"""
    groups = {}
    for ln in LINKS:
        groups.setdefault(sec_label(pipe_section(*link_shape(a, ln))), []).append(ln)
    note = ", ".join(f"{'/'.join(lns)} {lab}" for lab, lns in groups.items())
    extra = [f"{k} x{v:g}" for k, v in (("length", a.length_scale), ("slope", a.slope_scale)) if v != 1.0]
    extra += [f"n {a.n:g}"] if a.n else []
    return note + (", " + ", ".join(extra) if extra else "")


def make_net(a):
    """
    Function: make_net
        - 관 단면 (LINKS 표, --section, --pipe) · 길이 · 경사 · 조도 (node_table, link_table) -> 링크별 구간 수 (Courant 기준 또는 --n-seg) -> 링크 표 나누기
          -> 격자 (single build_network) -> 맨홀 지표
    Parameters:
        - a: parse_args 결과 (dt, n_seg, section, pipe)
    Returns:
        - net: 계산 격자 (net["rim"] 포함)
    """
    nodes, links = node_table(a), {}
    for ln, L in link_table(a).items():
        sec = pipe_section(*link_shape(a, ln))
        S0 = (nodes[L["up"]]["z"] - nodes[L["dn"]]["z"]) / L["length"]
        n_seg = a.n_seg or courant_nseg(L["length"], sec, L["n"], S0, a.dt)[0]
        links[ln] = dict(L, sec=sec, n_seg=n_seg)
    nodes2, links2 = split_links(nodes, links)
    net = build_network(nodes2, links2, 1)
    net["rim"] = manhole_rim(net, nodes2)
    return net


def make_inflow(a):
    """
    Function: make_inflow
        - RAINFALL: 강우 CSV -> 소유역마다 subcatch_runoff (유출 시간 단계 RUNOFF_STEP) -> 출구 노드 유출 시계열
        - 계산 시간을 주지 않았으면 SIN 12 시간, RAINFALL 강우 기록 + 2 시간 (a.t_end 를 정함)
    Parameters:
        - a: parse_args 결과 (inflow, rain, t_end)
    Returns:
        - runoff: RAINFALL 이면 dict(series={노드: (t, Q)}, bal={소유역: 물수지}, info=강우 정보), SIN 이면 None
    """
    if a.inflow == "SIN":
        a.t_end = a.t_end or T_END
        return None
    t_rain, rain, info = read_rainfall(a.rain)
    a.t_end = a.t_end or t_rain[-1] + info["step"] + RAIN_AFTER
    c = SUBCATCH_COMMON
    series, bal = {}, {}
    for name, sc in SUBCATCHMENTS.items():
        par = dict(area=sc["area_ha"] * 1e4, width=sc["width"], slope=sc["slope"], imperv=sc["imperv"],
                   zero_imperv=c["zero_imperv"], n_imperv=c["n_imperv"], n_perv=c["n_perv"], dstore=c["dstore_mm"] / 1000,
                   suction=c["ga_suction_mm"] / 1000, ksat=c["ga_ksat_mmhr"] / 1000 / 3600, imd=c["ga_imd"])
        t, Q, bal[name] = subcatch_runoff(par, t_rain, rain, RUNOFF_STEP, a.t_end)
        series[sc["outlet"]] = (t, Q)
    return dict(series=series, bal=bal, info=info)


def simulate(model, a, runoff=None):
    """
    Function: simulate
        - 초기 등류 (single initial_state, 기저유량) 에서 한 모델을 0 -> t_end 계산
        - 유입: SIN 이면 inflow_table 사인, RAINFALL 이면 기저유량 q_base + 소유역 유출 (시각 사이 직선 보간)
    Parameters:
        - model: KINEMATIC / DIFFUSIVE / DYNAMIC
        - a: parse_args 결과
        - runoff: make_inflow 결과 (RAINFALL), SIN 이면 None
    Returns:
        - net, out: 계산 격자, 시계열 결과 (network run)
    """
    net = make_net(a)
    ts = np.arange(0.0, a.t_end + a.dt / 2, a.dt)
    inflows = inflow_table(a)
    if runoff is None:
        qext = lambda t: qext_nodes(net, t, inflows)
    else:
        base = {nm: dict(q, q_amp=0.0) for nm, q in inflows.items()} # 기저유량만
        qext = lambda t: qext_nodes(net, t, base) + qext_series(net, t, runoff["series"])
    Q0, Y0 = initial_state(net, qext(0.0))
    out = run(net, model, qext, ts, Q0, Y0, DAMPING)
    return net, out


# ── 결과 ──────────────────────────────────────────────────────────
def conduit_links(net, name):
    """관 이름 (C1 …) 에 속한 구간 링크 번호 (상류부터)"""
    return [j for j, s in enumerate(net["links"]) if s.split("_")[0] == name]


def node_crown(net):
    """노드마다 붙은 관 중 가장 높은 관정 Z + Y_full (과부하 판정)"""
    y_full = np.array([sec["y_full"] for sec in net["sec"]])
    top = np.zeros(net["nN"])
    np.maximum.at(top, net["up"], y_full)
    np.maximum.at(top, net["dn"], y_full)
    return net["z"] + top


def report_runoff(runoff):
    """
    Function: report_runoff
        - 강우 (총량, 최대 10 분 강우), 소유역마다 유출 첨두 · 물수지 (강우 = 침투 + 유출 + 저류) 출력
    """
    info = runoff["info"]
    print(f"\n[강우] {info['start']:%Y-%m-%d %H:%M} 부터 {info['step'] / 60:.0f} 분 간격, "
          f"총 {info['total_mm']:.0f} mm, 최대 {info['peak_mm']:.1f} mm / {info['step'] / 60:.0f} 분")
    for name, sc in SUBCATCHMENTS.items():
        t, Q = runoff["series"][sc["outlet"]]
        b = runoff["bal"][name]
        print(f"  {name} -> {sc['outlet']}  유출 첨두 {Q.max():.4f} m³/s at {t[Q.argmax()] / 3600:.2f} h, "
              f"강우 {b['rain']:.0f} = 침투 {b['infil']:.0f} + 유출 {b['runoff']:.0f} + 저류 {b['storage']:.1f} m³ "
              f"(유출률 {b['runoff'] / b['rain']:.2f}, 연속오차 {b['err']:.2f} %)")


def report(model, net, out, a):
    """
    Function: report
        - Out1 유출 첨두, 관별 하류단 첨두 · 최대 Courant 수, 노드 최대 수심 · 과부하 시간,
          범람, 연속오차, Newton 반복 출력
    """
    t, Qo, it = out["t"], out["Q_out"], out["iters"][1:]
    Cr = courant_number(net, out)
    crown = node_crown(net)
    print(f"\n[관망 / {model}]  노드 {net['nN']}개, 구간 링크 {net['nL']}개, 미지수 {net['nN'] + net['nL']}개, Δt = {a.dt:g} s")
    print(f"  유입 합 첨두   {out['Q_in'].max():.4f} m³/s at {t[out['Q_in'].argmax()] / 60:.1f} min")
    print(f"  Out1 유출 첨두 {Qo.max():.4f} m³/s at {t[Qo.argmax()] / 60:.1f} min")
    for name in LINKS:
        js = conduit_links(net, name)
        q = out["Q"][:, js[-1]]
        print(f"    {name} ({sec_label(net['sec'][js[0]])}, {len(js)} 구간, Δx = {net['dx'][js[0]]:.0f} m) 하류단 첨두 {q.max():.4f} m³/s "
              f"at {t[q.argmax()] / 60:.1f} min, 최대 C_r {Cr[1:, js].max():.2f}")
    for nm in NODES:
        i = net["names"].index(nm)
        y = out["Y"][:, i]
        sur = (y + net["z"][i] > crown[i] + 1e-9).sum() * a.dt / 3600
        print(f"    {nm} 최대 수심 {y.max():.3f} m ({y.max() / Y_MAX * 100:.0f} % of 맨홀 {Y_MAX} m), 과부하 {sur:.2f} 시간")
    print(f"  범람  {out['V_flood']:.2f} m³ (최대 {out['Q_flood'].max():.4f} m³/s, {(out['Q_flood'] > 0).sum() * a.dt / 3600:.2f} 시간)")
    print(f"  체적  유입 {out['V_in']:.2f} + 처음 저류 {out['V0']:.2f} = 유출 {out['V_out']:.2f} + 범람 {out['V_flood']:.2f}"
          f" + 끝 저류 {out['V_end']:.2f} m³  -> 연속오차 {out['mass_err']:.3f} %")
    if model != "KINEMATIC":
        print(f"  Newton 평균 {it.mean():.2f}회, 최대 {it.max()}회, 미수렴 {out['fail']}단계")


def plot(model, net, out, a):
    """
    Function: plot
        - 유입 합 · Out1 유출, 관별 하류단 유량 그림 -> output/network/network_{모델}_{유입}_{단면}[_바꾼 관].png
    """
    t = out["t"] / 3600
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(t, out["Q_in"], color=INFLOW_COLOR, lw=1.2, label="Total inflow (J1 + J2 + J3)")
    ax1.plot(t, out["Q_out"], color=COLORS[model], lw=2, label="Outflow (into Out1)")
    ax1.set_xlabel("Time [h]"); ax1.set_ylabel("Flow [m³/s]"); ax1.grid(alpha=0.3); ax1.legend()
    ax1.set_title("Inflow / outflow hydrographs")
    for name in LINKS:
        ax2.plot(t, out["Q"][:, conduit_links(net, name)[-1]], label=name)
    ax2.set_xlabel("Time [h]"); ax2.set_ylabel("Flow [m³/s]"); ax2.grid(alpha=0.3); ax2.legend()
    ax2.set_title("Downstream-end flow by conduit")
    fig.suptitle(f"Pipe network | {model} ({inflow_note(a)}, Δt = {a.dt:g} s,\n{sections_note(a)})", fontweight="bold")
    fig.tight_layout()
    out_png = result_path("network", f"network_{model.lower()}{run_tag(a)}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_all(results, a):
    """
    Function: plot_all
        - 모델 3개의 Out1 유출 비교 그림 -> output/network/network_outflow_all_{유입}_{단면}[_바꾼 관].png
    """
    fig, ax = plt.subplots(figsize=(8, 4.8))
    out0 = results[MODELS[0]]
    ax.plot(out0["t"] / 3600, out0["Q_in"], color=INFLOW_COLOR, lw=1.2, label="Total inflow")
    for model in MODELS:
        out = results[model]
        ax.plot(out["t"] / 3600, out["Q_out"], color=COLORS[model], lw=1.8, ls=STYLES[model], zorder=3 if model == "DIFFUSIVE" else 2, label=model)
    ax.set_xlabel("Time [h]"); ax.set_ylabel("Flow [m³/s]"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Pipe network | Out1 outflow, 3 models\n({inflow_note(a)}, Δt = {a.dt:g} s,\n{sections_note(a)})", fontweight="bold")
    fig.tight_layout()
    out_png = result_path("network", f"network_outflow_all{run_tag(a)}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nsaved: {out_png}")


def plot_jacobian(model, a):
    """
    Function: plot_jacobian
        - 유입 t = t_in/6 의 등류 상태에서 자코비안 J 의 0 이 아닌 칸 그림 -> output/network/network_jacobian_{모델}_{단면}[_바꾼 관].png
    """
    net = make_net(a)
    nN = net["nN"]
    Qe = qext_nodes(net, (a.t_in or T_IN) / 6, inflow_table(a))
    Q, Y = initial_state(net, Qe)
    U0 = np.concatenate([net["z"] + Y, Q])
    A_bar = bar_area(net, U0[:nN])
    flood = np.zeros(nN, dtype=bool)
    fun = lambda V: residual(net, model, V, U0, A_bar, Qe, a.dt, flood)
    pattern = jac_pattern(net)
    J = fd_jacobian(fun, U0, fun(U0), column_groups(pattern), pattern)
    nz = np.abs(J) > 1e-10 * np.abs(J).max()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.spy(nz, markersize=8, color="tab:blue")
    names = [f"H {nm}" for nm in net["names"]] + [f"Q {s}" for s in net["links"]]
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"Node eq. {nm}" for nm in net["names"]] + [f"Link eq. {s}" for s in net["links"]], fontsize=6)
    ax.set_title(f"Pipe network | Jacobian J | {model} ({sections_note(a)}, nonzero {nz.sum()} / {nz.size})", fontsize=10)
    fig.tight_layout()
    out_png = result_path("network", f"network_jacobian_{model.lower()}{run_tag(a, inflow=False)}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def main(argv=None):
    """
    Function: main
        - 실행 인자 -> 모델마다 계산 · 출력 · 그림
        - 모델을 주지 않으면 (또는 --all) 3개 계산 -> 유출 비교 그림 1장
        - 모델을 하나 주면 그것만 계산 -> 그 모델 그림 (Kinematic 제외 자코비안 그림도)
        - RAINFALL 이면 소유역 유출을 먼저 한 번 계산해 모든 모델에 씀
    """
    a = parse_args(argv)
    config.INERTIAL_DAMPING = not a.no_inertial_damping
    print(f"[관성 감쇠] {'켬 (SWMM PARTIAL)' if config.INERTIAL_DAMPING else '끔 (SWMM NONE)'}")
    runoff = make_inflow(a)
    if runoff is not None:
        report_runoff(runoff)
    models = MODELS if a.all or a.model is None else [a.model]
    results = {}
    for model in models:
        net, out = simulate(model, a, runoff)
        report(model, net, out, a)
        results[model] = out
        if len(models) == 1:
            plot(model, net, out, a)
    if len(models) > 1:
        plot_all(results, a)
    elif models[0] != "KINEMATIC":
        plot_jacobian(models[0], a)


if __name__ == "__main__":
    main()
