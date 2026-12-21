"""
==========================
Package: network
- 관망 확장: 단일관 모듈 (single) 에 관망에서 더하는 함수만 모은 모듈 (과부하 SLOT, 범람, 노드별 유입, 강우-유출, Newton 감쇠, Courant 수)
- 관망 (run/pipe_network.py) 실행 파일이 쓰는 모듈, 나머지 식 · 풀이 · 단면은 single 을 그대로 불러 씀

Author: 유도연
Class: 관망모델링
Last Modified: 2026.12.21

===========================
모듈 구성
- config    : 관망 상수 (SLOT 계수, Armijo 계수, 강우-유출 상수)
- fdm       : 슬롯 폭, 관망 단면 값 link_props_network (불러오면 single 의 link_props 를 이것으로 바꿈)
- network   : 링크별 구간 수 (Courant), 링크 표 나누기, 맨홀 지표, 잔차 F(U) + 범람, Courant 수
- boundary  : 노드별 외부 유입 (사인, 시계열)
- runoff    : 강우 -> 소유역 유출 (SWMM 비선형 저류지 + Modified Green-Ampt)
- solver    : Newton-Raphson + Armijo 감쇠
- simulate  : 시간 반복 + 범람, 연속오차 (범람량 포함)

===========================
"""
from . import fdm # noqa: F401  (single 의 link_props 를 link_props_network 로 바꿈)
