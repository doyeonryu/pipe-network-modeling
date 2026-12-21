"""
==========================
Package: single
- 1D Saint-Venant 방정식을 SWMM (Rossman, 2017) 방식 후방 오일러 FDM 으로 푸는 관망 해석 모듈
- 단일관 (run/single_pipe.py) 실행 파일이 쓰는 모듈, 관망 (run/pipe_network.py) 도 이 식 · 풀이 · 단면을 그대로 쓰고 network 에서 확장 함수만 더함

Author: 유도연
Class: 관망모델링
Last Modified: 2026.12.21

===========================
모듈 구성
- config    : 상수 (g), SWMM 고정값 (A_S 하한, FUDGE, 수렴 조건 등), 결과 저장 경로
- section   : 원형관 · Box관 단면, 단면적 -> 수심, 단면계수 Ψ, 등류수심, 한계수심, Newton + 이분법
- fdm       : 차분식 (노드식 3-15a, 링크식 3-14, Kinematic 4-8)
- network   : 노드 · 링크 표 -> 계산 격자, 결합 행렬, 잔차 F(U), 자코비안 희소 패턴
- boundary  : 상류 유입 수문곡선, 방류구 수심 min(Y_c, Y_N), 초기조건 (기저유량 등류)
- solver    : Newton-Raphson (차분 자코비안, 열 묶음)
- simulate  : 시간 반복, 연속오차

===========================
"""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
