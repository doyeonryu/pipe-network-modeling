"""
==========================
File: code/network/config.py
- 관망에서만 쓰는 상수 (단일관 상수는 single/config.py)

Author: 유도연
Class: 관망 모델링
Last Modified: 2026.12.21

==========================
구성
- SLOT_CUTOFF               : 슬롯이 시작되는 수심비 Y/Y_full 0.985257 (SWMM 5.2 부록 식 2, Rossman & Simon, 2022)
- SLOT_UPPER                : 이 수심비 위로는 슬롯 폭 = 관 폭의 1 % (1.78)
- SLOT_COEF                 : Sjöberg 수정식 계수 0.5423 (W_slot/W_max = 0.5423·exp(-(Y/Y_full)^2.4))
- SLOT_MIN                  : 1.78 위 슬롯 폭 비 0.01
- ARMIJO                    : Armijo 충분 감소 계수 α = 1e-4 (Pawlowski et al., 2006)
- ARMIJO_STEPS              : 보폭을 절반으로 줄이는 최대 횟수 6 (λ = 1, ½, …, 1/32)
- RUNOFF_STEP               : 소유역 유출 시간 단계 300 s (SWMM 기본 Wet Time Step 5 분)
- M_SI, MEXP                : 지표 유출 Manning 계수 1.0 (SI, SWMM US 1.49), 지수 5/3
- ODETOL                    : 저류 수심 적분 허용 오차 0.0001 (SWMM subcatch.c, odesolve 에 넘김)
- GA_TOL, GA_ZERO           : Green-Ampt Newton 수렴 0.00001 ft, 공급 0 판정 1e-10 ft/s (SWMM infil.c, m 로 환산)

==========================
단일관 (single) 에서 확장
- single/config.py 상수는 그대로 쓰고, 관망에만 쓰는 상수를 더함
- SLOT_CUTOFF, SLOT_UPPER, SLOT_COEF, SLOT_MIN   (새 상수)   : 단일관은 과부하가 없어 슬롯 계수가 없음
- ARMIJO, ARMIJO_STEPS                          (새 상수)    : 단일관 통일안은 Newton 감쇠 없음
- RUNOFF_STEP, M_SI, MEXP, ODETOL, GA_TOL, GA_ZERO (새 상수) : 단일관은 사인 유입만 (강우-유출 없음)

==========================
사용처
- fdm.py                    : SLOT_CUTOFF, SLOT_UPPER, SLOT_COEF, SLOT_MIN (과부하 SLOT)
- solver.py                 : ARMIJO, ARMIJO_STEPS (Newton 감쇠)
- runoff.py                 : M_SI, MEXP, ODETOL, GA_TOL, GA_ZERO (강우 -> 소유역 유출)
- run/pipe_network.py       : RUNOFF_STEP

==========================
"""
# 과부하 SLOT (SWMM 5.2, Sjöberg 수정식)
SLOT_CUTOFF = 0.985257
SLOT_UPPER = 1.78
SLOT_COEF = 0.5423
SLOT_MIN = 0.01

# Newton 감쇠 (Armijo backtracking line search)
ARMIJO = 1e-4
ARMIJO_STEPS = 6

# 강우 -> 소유역 유출 (SWMM 5.2 subcatch.c · infil.c)
RUNOFF_STEP = 300.0
M_SI = 1.0
MEXP = 5.0 / 3.0
ODETOL = 0.0001
GA_TOL = 0.00001 * 0.3048
GA_ZERO = 1e-10 * 0.3048
