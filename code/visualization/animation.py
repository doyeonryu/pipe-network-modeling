"""
==========================
File: code/visualization/animation.py
- 계산 결과를 시간 슬라이더로 보는 HTML (plotly.js, 브라우저에서 열기, 인터넷 없어도 됨)
- 조건 (단일관 / 관망, 유입, 단면, 관경, Δt, 격자) 을 메뉴로 고르고, 시각을 슬라이더 · 재생으로 바꿈
- 계산은 실행 파일 (run/single_pipe.py, run/pipe_network.py) 의 함수를 그대로 부르고,
  결과는 output/animation/plotly/{조건}.npz 에 저장해 다음 실행부터 다시 씀 (--recompute 로 다시 계산)
- 새로 계산한 조건은 콘솔에 실행 파일과 같은 결과 출력 (report) 과
  PNG (output/animation/png/{조건}_{시각}.png: 유출 3 모델 + 유입 첨두 근처 확대, 지연 표시) 도 저장
- 한 조건이 실패해도 나머지는 계속 계산 (끝에 실패 목록), 오래 걸리는 cfl_dt5 는 마지막에 계산

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
조건 (SCENARIOS, 모델 3개씩)
- base (기본)
    single_box, single_circular       : 단일관 통일안, SIN
    net_rain_circular                 : 관망 기본 (강우, 원형)
    net_rain_box                      : 관망 강우, 모든 관 Box (B = Hb = D)
    net_sin_circular, net_sin_box     : 관망 사인 유입
    net_rain_design                   : 관망 강우, 권장 관경 (C1 0.5, C2 0.8, C3 0.5, C4 0.8 m)
    net_rain_c2fix                    : 관망 강우, 병목 C2 만 원형 0.8 m
    net_rain_design_box               : 관망 강우, 모두 Box 권장 크기 (C1 0.4, C2 0.65, C3 0.4, C4 0.65 m 정사각형)
    pulse_docx                        : 관망 J1 에만 20 분 사인 파 (첨두 0.06 + 기저), docx 관 그대로, 2 시간 (지연 · 감쇠)
    pulse_L5, pulse_L5_S0.2           : 같은 파, 관 길이 x5 / 관 길이 x5 · 경사 x0.2 (지연 · 감쇠가 커지는 민감도)
- cfl (CFL 분석, 관망 강우 · 원형)
    cfl_dt5, cfl_dt20, cfl_dt30, cfl_dt60 : Δt 변경, 구간 수는 Courant ≈ 1 로 자동
    cfl_seg3_dt10, _dt20, _dt60       : 구간 3 고정, Δt 변경 -> Courant 수 증가
    cfl_seg1_dt10, cfl_seg6_dt10      : Δt 10 s, 관을 나누지 않음 (SWMM 처럼 관 1 개 = 1 구간) / 6 구간 (C ≈ 0.5)

==========================
화면
- 주소 끝에 #조건이름 (예: animation_….html#net_sin_box) 을 붙이면 그 조건으로 시작
- 화면 글자는 한국어 (모델 · 노드 이름은 그대로), PNG 는 영어
- 위 왼쪽: 종단면 (주 경로 J1 -> … -> 출구): 관저, 관정 (회색 띠), 지표 (맨홀), 모델별 수면, 범람 노드 X
    보기 = 표고 (기본, 관 기울기 보임) / 관저 기준 높이 (관 · 지표 간격 확대)
- 위 오른쪽: 종단면 가지 (관망 J3 -> J4)
- 아래 왼쪽: 유입 합 · 출구 유출 (실선), 범람 유량 (점선), 현재 시각 세로선
- 아래 오른쪽: 관별 하류단 유량 (모델 하나, 메뉴로 고름)
- 표: 모델별 첨두, 지연, 감쇠, 범람량, 연속오차, 최대 Courant 수, Newton
  (범람이 있으면 유출이 관 용량에서 평평해져 첨두 시각이 정해지지 않으므로 지연 · 감쇠는 – 로 표시, PNG 도 같음)
- 확대: 그래프 위를 끌기, 더블클릭 = 원래대로, 범례 클릭 = 선 끄기 · 켜기 (확대는 슬라이더를 움직여도 유지)

==========================
실행 예시

cd code
python visualization/animation.py                      # base 조건 (없는 결과만 계산) -> HTML
python visualization/animation.py --set all            # base + cfl (Δt 5 s 는 오래 걸림)
python visualization/animation.py --only net_sin_box   # 이 조건만 계산 (HTML 에는 저장된 결과 모두)
python visualization/animation.py --list               # 조건 목록과 저장 여부
python visualization/animation.py --recompute          # 저장된 결과를 버리고 다시 계산
python visualization/animation.py --frame 300          # 프레임 간격 5 분 (기본 60 s, HTML 이 가벼워짐)
python visualization/animation.py --set all --recompute    # 밤새: 조건 21 개 모두 다시 계산 + PNG + HTML
python visualization/animation.py --png-only           # 계산 없이 저장된 결과로 PNG 만 다시 (HTML 도)

===========================
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE) # (single, network 패키지)
sys.path.insert(0, os.path.join(CODE, "run")) # (single_pipe, pipe_network 실행 파일)

import traceback
import textwrap

import numpy as np

import single_pipe as sp
import pipe_network as pn # (matplotlib Agg, 글꼴 설정도 여기서)
import matplotlib.pyplot as plt
from single.config import ROOT, result_path
from network.network import courant_number

MODELS = ["KINEMATIC", "DIFFUSIVE", "DYNAMIC"]
DESIGN = ["--pipe", "C1", "CIRCULAR", "0.5", "--pipe", "C2", "CIRCULAR", "0.8",
          "--pipe", "C3", "CIRCULAR", "0.5", "--pipe", "C4", "CIRCULAR", "0.8"] # 권장 관경 (첨두 유량 <= 만관 유량)
PULSE = ["--inflow", "SIN", "--inflow-nodes", "J1", "--t-in", "1200", "--q-amp", "0.06", "--t-end", "7200"] # J1 20 분 사인 파
DESIGN_BOX = ["--section", "BOX", "--pipe", "C1", "BOX", "0.4", "--pipe", "C2", "BOX", "0.65",
              "--pipe", "C3", "BOX", "0.4", "--pipe", "C4", "BOX", "0.65"] # Box 권장 크기 (정사각형)
SCENARIOS = { # 조건 이름: (묶음, 경우, 실행 인자, 메뉴 값)
    "single_box": ("base", "single", ["--section", "BOX"],
                   dict(inflow="SIN", section="BOX", pipes="Default", dt="10", grid="5 seg")),
    "single_circular": ("base", "single", ["--section", "CIRCULAR"],
                        dict(inflow="SIN", section="CIRCULAR", pipes="Default", dt="10", grid="5 seg")),
    "net_rain_circular": ("base", "network", [],
                          dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="10", grid="Courant")),
    "net_rain_box": ("base", "network", ["--section", "BOX"],
                     dict(inflow="RAINFALL", section="BOX", pipes="Default", dt="10", grid="Courant")),
    "net_sin_circular": ("base", "network", ["--inflow", "SIN"],
                         dict(inflow="SIN", section="CIRCULAR", pipes="Default", dt="10", grid="Courant")),
    "net_sin_box": ("base", "network", ["--inflow", "SIN", "--section", "BOX"],
                    dict(inflow="SIN", section="BOX", pipes="Default", dt="10", grid="Courant")),
    "net_rain_design": ("base", "network", DESIGN,
                        dict(inflow="RAINFALL", section="CIRCULAR", pipes="Enlarged", dt="10", grid="Courant")),
    "net_rain_c2fix": ("base", "network", ["--pipe", "C2", "CIRCULAR", "0.8"],
                       dict(inflow="RAINFALL", section="CIRCULAR", pipes="C2 enlarged", dt="10", grid="Courant")),
    "net_rain_design_box": ("base", "network", DESIGN_BOX,
                            dict(inflow="RAINFALL", section="BOX", pipes="Enlarged", dt="10", grid="Courant")),
    "pulse_docx": ("base", "network", PULSE,
                   dict(inflow="SIN pulse J1", section="CIRCULAR", pipes="Default", dt="10", grid="Courant")),
    "pulse_L5": ("base", "network", PULSE + ["--length-scale", "5"],
                 dict(inflow="SIN pulse J1", section="CIRCULAR", pipes="Default", dt="10", grid="Courant",
                      geometry="Length x5")),
    "pulse_L5_S0.2": ("base", "network", PULSE + ["--length-scale", "5", "--slope-scale", "0.2"],
                      dict(inflow="SIN pulse J1", section="CIRCULAR", pipes="Default", dt="10", grid="Courant",
                           geometry="Length x5, slope x0.2")),
    "cfl_dt5": ("cfl", "network", ["--dt", "5"],
                dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="5", grid="Courant")),
    "cfl_dt20": ("cfl", "network", ["--dt", "20"],
                 dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="20", grid="Courant")),
    "cfl_dt30": ("cfl", "network", ["--dt", "30"],
                 dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="30", grid="Courant")),
    "cfl_dt60": ("cfl", "network", ["--dt", "60"],
                 dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="60", grid="Courant")),
    "cfl_seg3_dt10": ("cfl", "network", ["--n-seg", "3"],
                      dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="10", grid="3 seg")),
    "cfl_seg3_dt20": ("cfl", "network", ["--n-seg", "3", "--dt", "20"],
                      dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="20", grid="3 seg")),
    "cfl_seg3_dt60": ("cfl", "network", ["--n-seg", "3", "--dt", "60"],
                      dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="60", grid="3 seg")),
    "cfl_seg1_dt10": ("cfl", "network", ["--n-seg", "1"],
                      dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="10", grid="1 seg")),
    "cfl_seg6_dt10": ("cfl", "network", ["--n-seg", "6"],
                      dict(inflow="RAINFALL", section="CIRCULAR", pipes="Default", dt="10", grid="6 seg")),
}
for _v in SCENARIOS.values():
    _v[3].setdefault("geometry", "docx" if _v[1] == "network" else "Agreed") # 관 길이 · 경사 (메뉴 값)
DATA_DIR = os.path.join(ROOT, "output", "animation", "plotly") # 계산 결과 저장 (조건마다 1 개, 다시 씀)
PLOTLY_JS = os.path.join(HERE, "plotly.min.js") # 없으면 인터넷 (CDN) 에서 읽음
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
ZOOM = 0.75 # PNG 확대 패널: 유입 첨두 ± 0.75 시간
SLOW = ["cfl_dt5"] # 오래 걸려 마지막에 계산


# ── 계산 · 저장 ─────────────────────────────────────────────────
def compute(key):
    """
    Function: compute
        - 조건 하나를 모델 3개로 계산 (실행 파일의 simulate 그대로) -> 격자 · 결과 dict
    Returns:
        - res: dict(net, outs={모델: out}, label, case)
    """
    _, case, args, _ = SCENARIOS[key]
    outs = {}
    if case == "single":
        a = sp.parse_args(args)
        for model in MODELS:
            net, sec, outs[model] = sp.simulate(a.section, model, a)
            sp.report(a.section, model, net, sec, outs[model], a)
        label = f"Single pipe | {a.section} ({sp.section_note(a.section, a)}) | {sp.inflow_note(a)}, Δt = {a.dt:g} s"
    else:
        a = pn.parse_args(args)
        runoff = pn.make_inflow(a)
        if runoff is not None:
            pn.report_runoff(runoff)
        for model in MODELS:
            net, outs[model] = pn.simulate(model, a, runoff)
            pn.report(model, net, outs[model], a)
        label = f"Pipe network | {pn.inflow_note(a)}, Δt = {a.dt:g} s | {pn.sections_note(a)}"
    return dict(net=net, outs=outs, label=label, case=case)


def plot_png(key, d):
    """
    Function: plot_png
        - 저장된 결과 (npz dict) -> PNG: 왼쪽 = 출구 유출 3 모델 + 유입 합, 오른쪽 = 유입 첨두 ± ZOOM 확대 (모델별 지연)
        - output/animation/png/{key}_{시각}.png (조건 이름이 파일 이름이라 Δt · 격자가 달라도 덮어쓰지 않음)
    """
    t = d[f"{MODELS[0]}/t"] / 3600
    q_in = d[f"{MODELS[0]}/Q_in"]
    tc = t[q_in.argmax()]
    w = (t >= tc - ZOOM) & (t <= tc + ZOOM)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax in (ax1, ax2):
        ax.plot(t, q_in, color=pn.INFLOW_COLOR, lw=1.2, label="Total inflow")
        for m in MODELS:
            ax.plot(t, d[f"{m}/Q_out"], color=pn.COLORS[m], lw=1.8, ls=pn.STYLES[m], zorder=3 if m == "DIFFUSIVE" else 2, label=m)
        ax.set_xlabel("Time [h]"); ax.set_ylabel("Flow [m³/s]"); ax.grid(alpha=0.3)
    ax1.legend(); ax1.set_title("Outflow at the outlet, 3 models")
    top = max([q_in[w].max()] + [d[f"{m}/Q_out"][w].max() for m in MODELS])
    ax2.set_xlim(max(tc - ZOOM, t[0]), min(tc + ZOOM, t[-1])); ax2.set_ylim(0, top * 1.08)
    lags = ", ".join(f"{m[:3]} – (flood)" if d[f"{m}/stats"][0] > 0 else f"{m[:3]} {(t[d[f'{m}/Q_out'].argmax()] - tc) * 60:.1f}"
                     for m in MODELS) # 범람이 있으면 유출이 관 용량에서 평평해져 첨두 시각이 정해지지 않음
    ax2.set_title(f"Zoom near inflow peak\nlag [min]: {lags}")
    label = json.loads(str(d["meta"]))["label"]
    fig.suptitle("\n".join(textwrap.wrap(f"{label} [{key}]", 110)), fontweight="bold")
    fig.tight_layout()
    out_png = result_path(os.path.join("animation", "png"), f"{key}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_png}")


def save_npz(key, res):
    """계산 결과 -> output/animation/plotly/{key}.npz (격자, 모델별 Y · Q · 유입 · 유출 · 범람 · 통계)"""
    net, outs = res["net"], res["outs"]
    y_full = np.array([s["y_full"] for s in net["sec"]])
    d = dict(names=np.array(net["names"]), links=np.array(net["links"]), up=net["up"], dn=net["dn"],
             dx=net["dx"], z=net["z"], y_full=y_full,
             rim=net.get("rim", np.full(net["nN"], np.inf)),
             meta=np.array(json.dumps(dict(label=res["label"], case=res["case"]))))
    for model, out in outs.items():
        Cr = courant_number(net, out)
        d.update({f"{model}/t": out["t"], f"{model}/Y": out["Y"], f"{model}/Q": out["Q"],
                  f"{model}/Q_in": out["Q_in"], f"{model}/Q_out": out["Q_out"],
                  f"{model}/Q_flood": out.get("Q_flood", np.zeros_like(out["t"])),
                  f"{model}/stats": np.array([out.get("V_flood", 0.0), out["mass_err"], Cr[1:].max(),
                                               out["fail"], out["iters"][1:].mean()])})
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{key}.npz")
    np.savez_compressed(path, **d)
    print(f"  saved: {path}")


# ── HTML 데이터 ─────────────────────────────────────────────────
def paths(names, up, dn):
    """
    Function: paths
        - 종단면 경로: 들어오는 링크가 없는 노드 (상류 끝) 마다 출구까지 링크를 따라감
        - 가장 긴 경로 = 주 경로, 나머지 = 가지 (주 경로와 만나는 노드까지)
    Returns:
        - main, branches: [(노드 번호 list, 링크 번호 list)]
    """
    down = {int(u): j for j, u in enumerate(up)} # 노드 -> 나가는 링크 (트리)
    starts = [i for i in range(len(names)) if i not in set(int(v) for v in dn)]
    walks = []
    for s in starts:
        nodes, links = [s], []
        while nodes[-1] in down:
            j = down[nodes[-1]]
            links.append(j)
            nodes.append(int(dn[j]))
        walks.append((nodes, links))
    walks.sort(key=lambda w: -len(w[1]))
    main = walks[0]
    branches = []
    for nodes, links in walks[1:]:
        k = next(i for i, n in enumerate(nodes) if n in main[0])
        branches.append((nodes[:k + 1], links[:k]))
    return main, branches


def profile_geom(d, nodes, links):
    """경로 하나의 고정 형상: 거리 x, 관저, 관정 (링크마다 끊김 없이), 지표, 실제 노드 이름 표시"""
    x = np.concatenate([[0.0], np.cumsum(d["dx"][links])])
    z = d["z"][nodes]
    cx, cy = [], []
    for k, j in enumerate(links): # 관정: 링크마다 양 끝 (관 크기가 바뀌는 노드에서 계단)
        cx += [x[k], x[k + 1]]
        cy += [z[k] + d["y_full"][j], z[k + 1] + d["y_full"][j]]
    rim = d["rim"][nodes]
    names = [str(d["names"][i]) for i in nodes]
    real = [k for k, nm in enumerate(names) if "_" not in nm]
    pipe = [str(d["links"][j]).split("_")[0] for j in links] # 링크가 속한 관 (C1_2 -> C1)
    pipes = list(dict.fromkeys(pipe))
    mid = [(x[pipe.index(c)] + x[len(pipe) - pipe[::-1].index(c)]) / 2 for c in pipes] # 관 가운데 거리
    return dict(x=rnd(x), inv=rnd(z), cx=rnd(cx), cy=rnd(cy),
                pipe=pipes, pipe_x=rnd(mid, 2), pipe_y=rnd(np.interp(mid, x, z)),
                rim=[None if not np.isfinite(r) else round(float(r), 4) for r in rim],
                label_x=[round(float(x[k]), 2) for k in real], label=[names[k] for k in real],
                label_y=[round(float(z[k]), 4) for k in real])


def rnd(a, n=4):
    """JSON 용 반올림 list"""
    return np.round(np.asarray(a, dtype=float), n).tolist()


LABEL_KO = [("Single pipe", "단일관"), ("Pipe network", "관망 네트워크"), ("inflow RAINFALL", "유입 강우"),
            ("inflow SIN", "유입 사인"), ("steady inflow", "일정 유입"), ("baseflow only", "기저유량만"),
            ("baseflow", "기저유량"), ("peak", "첨두"), ("amp", "진폭"), (" min", " 분"), ("Circular D", "원형 D"),
            ("Box ", "박스 "), ("BOX (", "박스 ("), ("CIRCULAR (", "원형 ("), ("length x", "관 길이 x"), ("slope x", "경사 x")]


def label_ko(label):
    """조건 설명 (실행 파일의 영어 그림 제목) -> HTML 용 한국어 (모델 · 노드 이름, 단위는 그대로)"""
    for en, ko in LABEL_KO:
        label = label.replace(en, ko)
    return label


def scenario_data(key, frame):
    """
    Function: scenario_data
        - 저장된 npz 하나 -> HTML 용 dict (프레임 간격 frame [s] 로 솎음)
    """
    d = dict(np.load(os.path.join(DATA_DIR, f"{key}.npz")))
    meta = json.loads(str(d["meta"]))
    t = d[f"{MODELS[0]}/t"]
    step = max(1, int(round(frame / (t[1] - t[0]))))
    idx = np.arange(0, len(t), step)
    main, branches = paths(d["names"], d["up"], d["dn"])
    conduits = sorted(set(str(s).split("_")[0] for s in d["links"]))
    last = {c: max(j for j, s in enumerate(d["links"]) if str(s).split("_")[0] == c) for c in conduits}
    rim = d["rim"]
    models = {}
    for m in MODELS:
        Y, Q = d[f"{m}/Y"][idx], d[f"{m}/Q"][idx]
        H = Y + d["z"]
        flood = np.isfinite(rim) & (H >= rim - 1e-4)
        q_in, q_out = d[f"{m}/Q_in"], d[f"{m}/Q_out"]
        V_flood, mass_err, cr_max, fail, it_mean = d[f"{m}/stats"]
        i_in, i_out = int(q_in.argmax()), int(q_out.argmax())
        models[m] = dict(
            H=[rnd(H[:, p[0]]) for p in [main] + branches],
            F=[flood[:, p[0]].astype(int).tolist() for p in [main] + branches],
            Q_in=rnd(q_in[idx]), Q_out=rnd(q_out[idx]), Q_flood=rnd(d[f"{m}/Q_flood"][idx]),
            Qc={c: rnd(Q[:, last[c]]) for c in conduits},
            stats=dict(q_in=round(float(q_in[i_in]), 4), t_in=round(float(t[i_in] / 60), 1),
                       q_out=round(float(q_out[i_out]), 4), t_out=round(float(t[i_out] / 60), 1),
                       lag=None if V_flood > 0 else round(float((t[i_out] - t[i_in]) / 60), 1), # 범람: 정해지지 않음
                       ratio=None if V_flood > 0 else round(float(q_out[i_out] / q_in[i_in]), 3),
                       V_flood=round(float(V_flood), 2), mass_err=round(float(mass_err), 3),
                       cr_max=round(float(cr_max), 2), fail=int(fail),
                       it_mean=None if m == "KINEMATIC" else round(float(it_mean), 2)))
    _, case, _, attrs = SCENARIOS[key]
    return dict(key=key, case=case, attrs=attrs, label=label_ko(meta["label"]), t=rnd(t[idx] / 3600, 5),
                profiles=[profile_geom(d, *main)] + [profile_geom(d, *b) for b in branches],
                conduits=conduits, models=models)


# ── HTML ────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>1차원 Saint-Venant | 단일관, 관망 네트워크 애니메이션</title>
__PLOTLY__
<style>
  body { font-family: "Pretendard", "Malgun Gothic", "Segoe UI", sans-serif; margin: 18px 24px; color: #1d1d1f; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  #label { display: inline-block; font-size: 15px; font-weight: 600; color: #0b3d75; background: #eaf2fb;
           border-left: 5px solid #1f77b4; padding: 5px 12px; margin-bottom: 8px; border-radius: 4px; }
  .row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 6px; font-size: 13px; }
  .row label { display: flex; gap: 6px; align-items: center; font-weight: 600; }
  select, button { font: inherit; font-weight: 400; padding: 3px 8px; }
  button { font-weight: 600; min-width: 92px; }
  #slider { flex: 1; min-width: 300px; }
  #tlabel { font-variant-numeric: tabular-nums; min-width: 300px; font-size: 14px; font-weight: 700; color: #0b3d75; }
  #plot { width: 100%; height: 900px; }
  table { border-collapse: collapse; font-size: 13px; margin-top: 6px; font-variant-numeric: tabular-nums; }
  th, td { border: 1px solid #ccc; padding: 3px 10px; text-align: right; }
  th { background: #eef3f8; } td:first-child, th:first-child { text-align: left; font-weight: 600; }
  .note { font-size: 12px; color: #555; margin-top: 6px; line-height: 1.6; }
</style></head><body>
<h1>1차원 Saint-Venant 방정식 | 단일관, 관망 네트워크 수위와 유량</h1>
<div id="label"></div>
<div class="row" id="menus"></div>
<div class="row">
  <button id="play">▶ 재생</button>
  <label>속도 <select id="speed"><option value="1">x1</option><option value="2">x2</option>
    <option value="5" selected>x5</option><option value="10">x10</option></select></label>
  <input type="range" id="slider" min="0" max="0" value="0">
  <span id="tlabel"></span>
</div>
<div id="plot"></div>
<table id="stats"></table>
<div class="note">그래프 위를 끌면 확대, 더블클릭하면 원래대로, 범례를 누르면 그 선을 끄고 켭니다. 슬라이더를 움직여도 확대는 유지됩니다.<br>
  지연 = 출구 유출 첨두 시각 − 총 유입량 첨두 시각, 감쇠 = 유출 첨두 / 유입 첨두.
  범람이 있으면 유출이 관 용량에서 평평해져 첨두 시각이 정해지지 않으므로 – 로 표시합니다.</div>
<script>
const DATA = __DATA__;
const MODELS = ["KINEMATIC", "DIFFUSIVE", "DYNAMIC"];
const MCOL = {KINEMATIC: "#1f77b4", DIFFUSIVE: "#ff7f0e", DYNAMIC: "#2ca02c"};  // tab10
const MDASH = {KINEMATIC: "solid", DIFFUSIVE: "dash", DYNAMIC: "solid"};     // PNG 와 같게: DIFFUSIVE 점선
const DRAW = ["KINEMATIC", "DYNAMIC", "DIFFUSIVE"];                          // 그리는 순서: 점선을 맨 위에
const CCOL = ["#d62728", "#9467bd", "#e377c2", "#17becf"];                     // 관별: 모델 색과 겹치지 않는 tab10
const GRAY = "#7f7f7f", BROWN = "#8c564b";
const ATTRS = [["case", "경우"], ["inflow", "유입"], ["section", "단면"], ["pipes", "관 크기"],
               ["geometry", "관 길이, 경사"], ["dt", "Δt [s]"], ["grid", "격자"]];
const VAL = {   // 메뉴 값 표시 (값 자체는 조건 이름과 같게 둠)
  case: {single: "단일관", network: "관망 네트워크"},
  inflow: {SIN: "사인 (SIN)", RAINFALL: "강우 (RAINFALL)", "SIN pulse J1": "J1 에만 20분 사인 파"},
  section: {CIRCULAR: "원형 (CIRCULAR)", BOX: "박스 (BOX)"},
  pipes: {Default: "기본 (통일안)", Enlarged: "확대 (권장 관경)", "C2 enlarged": "C2 만 확대"},
  geometry: {docx: "통일안", Agreed: "합의 조건", "Length x5": "관 길이 x5", "Length x5, slope x0.2": "관 길이 x5, 경사 x0.2"},
  grid: {Courant: "Courant 수 ≈ 1 (자동)", "1 seg": "관마다 1 구간", "3 seg": "관마다 3 구간", "5 seg": "관마다 5 구간",
         "6 seg": "관마다 6 구간"},
};
const VIEWS = {abs: "표고", rel: "관저 기준 높이"};
let cur = null, k = 0, timer = null, cmodel = "DYNAMIC", view = "abs";

function attrOf(s, a) { return a === "case" ? s.case : s.attrs[a]; }
function values(a) {
  const pool = a === "case" ? DATA : DATA.filter(s => s.case === cur.case);
  return [...new Set(pool.map(s => attrOf(s, a)))];
}
function pick(a, v) {          // a = v 인 조건 중 지금 선택과 가장 많이 같은 것
  let best = null, score = -1;
  for (const s of DATA) {
    if (attrOf(s, a) !== v) continue;
    let sc = ATTRS.filter(([b]) => attrOf(s, b) === attrOf(cur, b)).length;
    if (sc > score) { best = s; score = sc; }
  }
  return best;
}
function menu(name, opts, value, onchange, disabled) {
  const lab = document.createElement("label");
  lab.textContent = name;
  const sel = document.createElement("select");
  for (const [v, txt] of opts) { const o = document.createElement("option"); o.value = v; o.textContent = txt; sel.appendChild(o); }
  sel.value = value; sel.disabled = !!disabled;
  if (disabled) lab.title = "이 경우에는 이 조건이 하나뿐입니다";
  sel.onchange = () => onchange(sel.value);
  lab.appendChild(sel);
  document.getElementById("menus").appendChild(lab);
}
function buildMenus() {
  document.getElementById("menus").innerHTML = "";
  for (const [a, name] of ATTRS) {
    const vals = values(a);
    menu(name, vals.map(v => [v, (VAL[a] || {})[v] || v]), attrOf(cur, a), v => setScenario(pick(a, v)), vals.length < 2);
  }
  menu("관별 유량 모델", MODELS.map(m => [m, m]), cmodel, v => { cmodel = v; draw(); });
  menu("종단면 보기", Object.entries(VIEWS), view, v => { view = v; draw(); });
}
function setScenario(s) {
  const tNow = cur ? cur.t[k] : 0;
  cur = s;
  k = nearest(cur.t, tNow);
  const sl = document.getElementById("slider");
  sl.max = cur.t.length - 1; sl.value = k;
  document.getElementById("label").textContent = cur.label;
  buildMenus(); table(); draw();
}
function nearest(t, v) { let b = 0; for (let i = 0; i < t.length; i++) if (Math.abs(t[i] - v) < Math.abs(t[b] - v)) b = i; return b; }
function interp(xs, ys, x) {   // 직선 보간 (관저 표고)
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}
function lift(p, xs, ys) {     // 보기에 맞춘 높이: rel = 관저 위 높이, abs = 표고
  return view === "abs" ? ys : ys.map((y, i) => y === null ? null : y - interp(p.x, p.inv, xs[i]));
}

function profileTraces(p, ip, xa, ya, legend) {
  const tr = [
    {x: p.x, y: lift(p, p.x, p.inv), name: "관저", mode: "lines", line: {color: "#333", width: 2.5},
     showlegend: legend, legendgroup: "inv"},
    {x: p.cx, y: lift(p, p.cx, p.cy), name: "관정 (회색 띠 = 관)", mode: "lines", line: {color: "#333", width: 1.5},
     fill: "tonexty", fillcolor: "rgba(120,120,120,0.15)", showlegend: legend, legendgroup: "crown"},
  ];
  if (p.rim.some(v => v !== null))
    tr.push({x: p.x, y: lift(p, p.x, p.rim), name: "지표 (관저 + 1.2 m)", mode: "lines+markers",
             line: {color: BROWN, width: 2, dash: "dot"}, marker: {size: 6, color: BROWN},
             connectgaps: false, showlegend: legend, legendgroup: "rim"});
  const w = 0.008 * (p.x[p.x.length - 1] - p.x[0]);       // 맨홀 (J 노드): 관저 ~ 지표 세로 통
  let first = true;
  p.label.forEach((nm, j) => {
    const i = p.x.indexOf(p.label_x[j]), rim = p.rim[i];
    if (rim === null || rim === undefined) return;          // 방류구 (Out) 는 맨홀 없음
    const x0 = p.label_x[j], inv = p.label_y[j], base = view === "abs" ? 0 : inv;
    tr.push({x: [x0 - w, x0 + w, x0 + w, x0 - w, x0 - w], y: [inv, inv, rim, rim, inv].map(v => v - base),
             name: "맨홀", mode: "lines", fill: "toself", fillcolor: "rgba(140,86,75,0.18)",
             line: {color: BROWN, width: 1.5}, hoverinfo: "skip", showlegend: legend && first, legendgroup: "mh"});
    first = false;
  });
  for (const m of DRAW) {
    const H = cur.models[m].H[ip][k], F = cur.models[m].F[ip][k];
    tr.push({x: p.x, y: lift(p, p.x, H), name: m, mode: "lines+markers", line: {color: MCOL[m], width: 3, dash: MDASH[m]},
             legendrank: 1000 + MODELS.indexOf(m),
             marker: {color: MCOL[m], size: F.map(f => f ? 16 : 5), symbol: F.map(f => f ? "x" : "circle")},
             showlegend: legend, legendgroup: m});
  }
  tr.push({x: p.pipe_x, y: lift(p, p.pipe_x, p.pipe_y), mode: "text", text: p.pipe.map(c => "<b>" + c + "</b>"),
           textposition: "bottom center", showlegend: false, hoverinfo: "skip",     // 관 이름: 관별 유량 그래프와 같은 색
           textfont: {size: 13, color: p.pipe.map(c => CCOL[cur.conduits.indexOf(c) % CCOL.length])}});
  tr.push({x: p.label_x, y: lift(p, p.label_x, p.label_y), mode: "text", text: p.label.map(s => "<b>" + s + "</b>"),
           textposition: "bottom center", showlegend: false, hoverinfo: "skip", textfont: {size: 13}});
  return tr.map(t => Object.assign(t, {xaxis: xa, yaxis: ya, type: "scatter"}));
}
function yRange(ps) {
  const all = ps.flatMap(p => lift(p, p.x, p.inv).concat(lift(p, p.cx, p.cy), lift(p, p.x, p.rim).filter(v => v !== null)));
  return [Math.min(...all) - (view === "abs" ? 0.35 : 0.2), Math.max(...all) + 0.2];
}
function draw() {
  const net = cur.profiles.length > 1, t = cur.t, tk = t[k];
  const main = cur.profiles[0], outlet = main.label[main.label.length - 1];
  let traces = profileTraces(main, 0, "x", "y", true);
  if (net) traces = traces.concat(profileTraces(cur.profiles[1], 1, "x2", "y2", false));
  const m0 = cur.models[MODELS[0]];
  traces.push({x: t, y: m0.Q_in, name: "총 유입량", legendrank: 1010, line: {color: GRAY, width: 2}, xaxis: "x3", yaxis: "y3"});
  for (const m of DRAW) {
    traces.push({x: t, y: cur.models[m].Q_out, name: m + " 유출", line: {color: MCOL[m], width: 2.5, dash: MDASH[m]},
                 xaxis: "x3", yaxis: "y3", legendgroup: m, showlegend: false});
    if (cur.models[m].Q_flood.some(v => v > 0))
      traces.push({x: t, y: cur.models[m].Q_flood, name: m + " 범람", line: {color: MCOL[m], width: 1.5, dash: "dot"},
                   xaxis: "x3", yaxis: "y3", legendgroup: m, showlegend: false});
  }
  cur.conduits.forEach((c, i) => traces.push({x: t, y: cur.models[cmodel].Qc[c], name: c,
      line: {color: CCOL[i % CCOL.length], width: 2.2}, xaxis: "x4", yaxis: "y4", legendgroup: "c" + c, legend: "legend2"}));

  const rng = yRange(cur.profiles);                       // 주 경로 · 가지 같은 높이 범위
  const rev = cur.key + view;                             // 조건 · 보기가 바뀔 때만 확대 초기화
  const tLine = ax => ({type: "line", xref: ax, yref: ax.replace("x", "y") + " domain", x0: tk, x1: tk, y0: 0, y1: 1,
                        line: {color: "#333", width: 2, dash: "dash"}});
  const title = (main_, sub, x, y) => ({text: "<b>" + main_ + "</b>" + (sub ? "<br><span style='font-size:12px;color:#555'>" + sub + "</span>" : ""),
                                        x: x, y: y, xref: "paper", yref: "paper", showarrow: false, align: "left",
                                        font: {size: 15, color: "#1d1d1f"}, xanchor: "left", yanchor: "bottom"});
  const ytitle = view === "abs" ? "표고 [m]" : "관저 위 높이 [m]";
  const ax = {titlefont: {size: 13}, tickfont: {size: 12}, gridcolor: "#e6e6e6", zeroline: false};
  const layout = {
    uirevision: rev, margin: {l: 60, r: 15, t: 35, b: 50}, hovermode: "closest", font: {family: "Pretendard, Malgun Gothic, sans-serif"},
    legend: {orientation: "h", x: 0, y: 1.045, font: {size: 13}},
    legend2: {orientation: "h", x: 0.995, xanchor: "right", y: 0.375, yanchor: "top", font: {size: 13},
              bgcolor: "rgba(255,255,255,0.85)", bordercolor: "#ccc", borderwidth: 1},   // 관별 유량 그래프 전용 범례
    xaxis: Object.assign({domain: net ? [0, 0.66] : [0, 1], title: main.label.join("-") + " 거리 [m]", uirevision: rev}, ax),
    yaxis: Object.assign({domain: [0.55, 0.92], title: ytitle, range: rng, uirevision: rev}, ax),
    xaxis3: Object.assign({domain: [0, 0.47], anchor: "y3", title: "시간 [h]", uirevision: rev}, ax),
    yaxis3: Object.assign({domain: [0, 0.38], anchor: "x3", title: "유량 [m³/s]", uirevision: rev}, ax),
    xaxis4: Object.assign({domain: [0.53, 1], anchor: "y4", title: "시간 [h]", matches: "x3", uirevision: rev}, ax),
    yaxis4: Object.assign({domain: [0, 0.38], anchor: "x4", title: "유량 [m³/s]", uirevision: rev}, ax),
    shapes: [tLine("x3"), tLine("x4")],
    annotations: [
      title(main.label.join("-") + " 수면 종단면",
            "회색 띠: 관 (관저에서 관정까지)" + (net ? ", 갈색 통: 맨홀, 갈색 점선: 지표, 큰 X: 범람 노드" : "") + ", 색 선: 현재 시각의 수면", 0, 0.925),
      title("총 유입량과 " + outlet + " 유출량", "굵은 선: 유출, 가는 점선: 범람 유량, 검은 세로 점선: 현재 시각", 0, 0.395),
      title("관별 하류단 유량 (" + cmodel + ")", "관 하류 끝의 유량, 위가 평평한 구간은 관 용량에 막힌 것", 0.53, 0.395)],
  };
  if (net) {
    const b = cur.profiles[1];
    Object.assign(layout, {
      xaxis2: Object.assign({domain: [0.72, 1], anchor: "y2", title: b.label.join("-") + " 거리 [m]", uirevision: rev}, ax),
      yaxis2: Object.assign({domain: [0.55, 0.92], anchor: "x2", range: rng, uirevision: rev}, ax)});
    layout.annotations.push(title(b.label.join("-"), "&nbsp;", 0.72, 0.925));
  }
  Plotly.react("plot", traces, layout, {responsive: true, displaylogo: false});
  const qo = MODELS.map(m => m.slice(0, 3) + " " + cur.models[m].Q_out[k].toFixed(3)).join(", ");
  document.getElementById("tlabel").textContent =
    "t = " + tk.toFixed(2) + " h (" + (tk * 60).toFixed(0) + "분) | " + outlet + " 유출 " + qo + " m³/s";
}
function table() {
  const rows = [["모델", "유입 첨두 [m³/s] (분)", "유출 첨두 [m³/s] (분)", "지연 [분]", "감쇠 (유출/유입 첨두)",
                 "범람량 [m³]", "연속오차 [%]", "최대 Courant 수", "Newton 평균 반복", "Newton 미수렴 단계"]];
  for (const m of MODELS) {
    const s = cur.models[m].stats;
    rows.push([m, s.q_in + " (" + s.t_in + ")", s.q_out + " (" + s.t_out + ")", s.lag === null ? "– (범람)" : s.lag,
               s.ratio === null ? "– (범람)" : s.ratio, s.V_flood, s.mass_err, s.cr_max,
               s.it_mean === null ? "–" : s.it_mean, m === "KINEMATIC" ? "–" : s.fail]);
  }
  document.getElementById("stats").innerHTML = rows.map((r, i) =>
    "<tr>" + r.map(c => i ? "<td>" + c + "</td>" : "<th>" + c + "</th>").join("") + "</tr>").join("");
}
document.getElementById("slider").oninput = e => { k = +e.target.value; draw(); };
document.getElementById("play").onclick = () => {
  const btn = document.getElementById("play");
  if (timer) { clearInterval(timer); timer = null; btn.textContent = "▶ 재생"; return; }
  btn.textContent = "❚❚ 멈춤";
  timer = setInterval(() => {
    k = Math.min(k + +document.getElementById("speed").value, cur.t.length - 1);
    document.getElementById("slider").value = k; draw();
    if (k >= cur.t.length - 1) {                           // 끝나면 멈추고 처음으로
      clearInterval(timer); timer = null; btn.textContent = "▶ 재생";
      setTimeout(() => { if (!timer) { k = 0; document.getElementById("slider").value = 0; draw(); } }, 800);
    }
  }, 100);
};
const hash = decodeURIComponent(location.hash.slice(1));   // 주소 끝 #조건이름 으로 처음 조건
setScenario(DATA.find(s => s.key === hash) || DATA.find(s => s.key === "pulse_L5_S0.2") || DATA.find(s => s.key === "net_rain_circular") || DATA[0]);
</script></body></html>
"""


def write_html(keys, frame):
    """
    Function: write_html
        - 저장된 조건들 -> HTML 하나 (데이터 · plotly.js 를 파일 안에 넣음) -> output/animation/animation_{시각}.html
    """
    data = [scenario_data(k, frame) for k in keys]
    if os.path.exists(PLOTLY_JS):
        with open(PLOTLY_JS, encoding="utf-8") as f:
            js = "<script>" + f.read() + "</script>"
    else:
        js = f'<script src="{PLOTLY_CDN}"></script>'
    html = HTML.replace("__PLOTLY__", js).replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    path = result_path("animation", "animation.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nsaved: {path}  ({os.path.getsize(path) / 1e6:.1f} MB, 조건 {len(keys)} 개)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["base", "cfl", "all"], default="base", help="계산할 조건 묶음 (기본 base)")
    p.add_argument("--only", nargs="+", choices=list(SCENARIOS), default=None, help="이 조건만 계산")
    p.add_argument("--recompute", action="store_true", help="저장된 결과가 있어도 다시 계산")
    p.add_argument("--frame", type=float, default=60.0, help="HTML 프레임 간격 [s] (기본 60)")
    p.add_argument("--list", action="store_true", help="조건 목록과 저장 여부만 출력")
    p.add_argument("--no-png", action="store_true", help="새로 계산한 조건의 PNG 를 만들지 않음")
    p.add_argument("--png-only", action="store_true", help="계산 없이 저장된 결과 모두 PNG 다시 (HTML 도)")
    a = p.parse_args(argv)
    saved = lambda k: os.path.exists(os.path.join(DATA_DIR, f"{k}.npz"))
    if a.list:
        for k, (grp, case, args, _) in SCENARIOS.items():
            print(f"  {'저장됨' if saved(k) else '없음  '}  {grp:4s}  {k:18s}  {case:8s}  {' '.join(args)}")
        return
    load = lambda k: dict(np.load(os.path.join(DATA_DIR, f"{k}.npz")))
    if a.png_only:
        for k in [k for k in SCENARIOS if saved(k)]:
            plot_png(k, load(k))
    else:
        todo = a.only or [k for k, v in SCENARIOS.items() if a.set == "all" or v[0] == a.set]
        todo = [k for k in todo if k not in SLOW] + [k for k in todo if k in SLOW] # 오래 걸리는 것은 마지막
        failed = []
        for k in todo:
            if not (a.recompute or not saved(k)):
                continue
            print(f"\n========== [계산] {k}: {' '.join(SCENARIOS[k][2]) or '(기본)'} ==========", flush=True)
            try:
                save_npz(k, compute(k))
                if not a.no_png:
                    plot_png(k, load(k))
            except (Exception, SystemExit): # 인자 오류 (SystemExit) 도 건너뛰고 계속
                traceback.print_exc()
                failed.append(k)
        if failed:
            print(f"\n실패한 조건: {', '.join(failed)}")
    keys = [k for k in SCENARIOS if saved(k)]
    write_html(keys, a.frame)


if __name__ == "__main__":
    main()
