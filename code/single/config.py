"""
==========================
File: code/single/config.py
- 공통 상수와 저장 경로 정의 

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성 
- G                         : 중력가속도 9.81 [m/s²]
- AS_MIN                    : 노드 최소 수면적 1.16742 [m²] (12.566 ft², 식 3-22)
- FUDGE_A                   : 0 나눗셈 방지 최소 단면적 9.2903e-6 [m²] (0.0001 ft²)
- FUDGE_R                   : 0 나눗셈 방지 최소 동수반경 3.048e-5 [m] (0.0001 ft)
- HEAD_TOL                  : Newton 수렴 |δH| ≤ 0.001524 m (0.005 ft, p.47)
- MAX_TRIALS                : Newton 최대 반복 8 회 (p.47)
- FD_EPS                    : 차분 자코비안 간격 h = 1e-7·max(1, |x|) (통일안)
- BOX_TOP                   : Box 상판이 윤변에 들어가기 시작하는 수심비 0.97 (식 5-9)
- CIRCLE_QMAX               : 원형관 Manning 유량이 최대인 수심비 Y/D = 0.938 (5.1.7)
- KIN_TOL                   : Kinematic 수렴 |ΔA| < 0.001·A_full (4.2)
- PSI_DA                    : Ψ′(A) 중앙 차분 간격 ΔA = 0.001·A_full (식 5-15)
- DEPTH_TOL                 : 수심 역계산 허용치 (관 높이의 1e-10 배, 원형 중심각은 1e-10 rad)
- INERTIAL_DAMPING          : 관성 항에 σ 를 곱함 (True: SWMM 기본 PARTIAL, False: NONE, Rossman, 2017, §3.3.2)
- STAMP                     : 실행 시각 YYYYMMDD_HHMMSS (그림 이름 끝에 붙임, 한 번 실행에 하나)
- ROOT                      : 제출 폴더 최상위 (final/)
- result_path(case, name)   : output/{case}/{이름}_{실행 시각}.png 의 절대 경로 (덮어쓰지 않음, 폴더 없으면 생성)

==========================
사용처
- section.py                : G (한계수심), CIRCLE_QMAX, DEPTH_TOL
- fdm.py                    : G, AS_MIN (노드 식), FUDGE_A, FUDGE_R, BOX_TOP (링크 식), KIN_TOL, PSI_DA (Kinematic), INERTIAL_DAMPING
- run/single_pipe.py, run/pipe_network.py : INERTIAL_DAMPING (--no-inertial-damping 이면 False)
- solver.py                 : HEAD_TOL, MAX_TRIALS, FD_EPS (Newton)
- run/single_pipe.py        : result_path (결과 그림 저장)

==========================
"""
import os
from datetime import datetime

# 물리 상수
G = 9.81 # 중력가속도 [m/s²]

# SWMM 고정값 (매뉴얼의 ft 값을 m 로 환산해 적음)
AS_MIN = 1.16742
FUDGE_A = 9.2903e-6 
FUDGE_R = 3.048e-5
HEAD_TOL = 0.001524
MAX_TRIALS = 8
FD_EPS = 1e-7
BOX_TOP = 0.97
CIRCLE_QMAX = 0.938
KIN_TOL = 0.001
PSI_DA = 0.001
DEPTH_TOL = 1e-10

# 관성 감쇠 (실행 인자 --no-inertial-damping 으로 끔)
INERTIAL_DAMPING = True

# 결과 저장 경로
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # final/
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S") # 실행 시각 (그림 이름 끝에 붙여 덮어쓰지 않음)


def result_path(case, name):
    """
    Function: result_path
        - 결과 그림 저장 경로 output/{case}/{이름}_{STAMP}.{확장자} (폴더 없으면 생성)
        - 실행할 때마다 시각이 달라 이전 그림을 덮어쓰지 않음
    Parameters:
        - case: 결과 폴더 이름 (single / network)
        - name: 파일 이름
    Returns:
        - out: 절대 경로
    """
    stem, ext = os.path.splitext(name)
    out = os.path.join(ROOT, "output", case, f"{stem}_{STAMP}{ext}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return os.path.normpath(out)

