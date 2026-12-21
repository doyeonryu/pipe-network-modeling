# 관망 모델링 (Pipe Network Modeling)

> *1차원 Saint-Venant 방정식을 SWMM (Rossman, 2017) 방식의 유한차분법으로 이산화*  
> **과목**: 관망모델링  
> **이름**: 유도연  
> **날짜**: 2026-12-22

## 실행 예시

```bash
pip install -r requirements.txt
cd code

python run/single_pipe.py                          # 단일관 6개 (단면 2 x 모델 3) 전체 실행; 유입: sin 함수
python run/pipe_network.py                         # 관망 네트워크 3개 (모델 3) 전체 실행; 원형관, 유입: 강우 데이터
python run/pipe_network.py --inflow SIN            # 관망 네트워크 3개 (모델 3) 전체 실행; 원형관, 유입: sin 함수
python run/pipe_network.py --no-inertial-damping   # 관성 감쇠 σ 끔 (SWMM NONE, 기본은 켬 = PARTIAL), single_pipe.py 도 같음
```

## 결과 예시

**애니메이션**: [수면 종단면 애니메이션](https://doyeonryu.github.io/pipe-network-modeling/), 조건을 메뉴로 고르고 슬라이더 · 재생으로 시각을 바꿈

**단일관**: 통일안 단일관, 단면 2 개 x 모델 3 개의 방류구 유출 (유입: 사인)
- python run/single_pipe.py 결과

![단일관 유출](output/single/single_outflow_all.png)

**관망 네트워크**: 실측 강우 (2022-08-08), 원형관, 모델 3 개의 Out1 유출
- python run/pipe_network.py 결과

![관망 유출](output/network/network_outflow_all_rainfall_circular.png)

**관망 네트워크 (관경 확대)**: 같은 강우, 관경을 키운 경우 (C1 · C3 D 0.5 m, C2 · C4 D 0.8 m), 범람 없이 모델 비교
- python run/pipe_network.py --pipe C1 CIRCULAR 0.5 --pipe C2 CIRCULAR 0.8 --pipe C3 CIRCULAR 0.5 --pipe C4 CIRCULAR 0.8 결과

![관망 유출 (관경 확대)](output/network/network_outflow_all_rainfall_circular_C1-circular0.5_C2-circular0.8_C3-circular0.5_C4-circular0.8.png)

## 폴더 구성

```
code/                               # 계산 코드
    run/                            # 실행 파일 (단일관, 관망)
    single/                         # 단일관 모듈 (식 · 풀이 · 단면, 관망도 그대로 사용)
    network/                        # 관망 확장 모듈 (단일관에서 확장하는 모듈만)
    visualization/                  # 애니메이션 · 유입 조건 그림
data/                               # 입력 자료
    rainfall_20220808.csv           # 실측 강우 (2022-08-08, 10 분 간격; git에는 올리지 않음)
output/                             # 계산 결과
    single/                         # 단일관 유출 · 자코비안 · 슬롯 그림
    network/                        # 관망 유출 · 범람 · 민감도 · 안정성 그림
    inflow/                         # 유입 조건 그림 (사인, 강우)
    animation/                      # 애니메이션 (animation.html)
docs/                               # GitHub Pages (index.html = output/animation/animation.html 복사본)
presentation/                       # 발표 자료 (git에는 올리지 않음)
    유도연_관망모델링_발표자료_261222.pptx
references/                         # 참고 문헌 PDF (git 에는 올리지 않음)
.gitignore
README.md
requirements.txt                    # 필요한 파이썬 패키지
```

## 코드 구성 (code/)

- **run/**

| 파일 | 역할 |
| --- | --- |
| `run/single_pipe.py` | 통일안 단일관 (J1 - C1 - J2 - C2 - O1) 을 SWMM 방식 후방 Euler FDM 으로 계산하는 실행 파일, 단면 2 개 (BOX, CIRCULAR) x 모델 3 개 (KINEMATIC, DIFFUSIVE, DYNAMIC) = 6 경우 |
| `run/pipe_network.py` | 1D Saint-Venant 방정식으로 합류가 있는 하수 관망의 수위 · 유량 변화를 푸는 실행 파일, 식 · 풀이는 single/ 을 그대로 쓰고 관망에서 더하는 것만 network/ 에서 불러 씀 |

- **single/**

| 파일 | 역할 |
| --- | --- |
| `single/boundary.py` | 경계 조건과 초기 조건 설정: 상류 유입 수문곡선, 방류구 수심, 기저유량 등류 초기 상태 |
| `single/config.py` | 공통 상수와 저장 경로 정의 |
| `single/fdm.py` | SWMM 방식 차분식 정의, 후방 Euler θ = 1: 질량 보존 (노드 식), Diffusive · Dynamic (링크 식), Kinematic (식 4-8) |
| `single/network.py` | 노드 표 · 링크 표 -> 계산 격자 (구간 링크, 통과노드, 결합 행렬 C), 격자 전체의 잔차 F(U) = [노드 식, 방류구 식, 링크 식] |
| `single/section.py` | 단면 (원형관, Box관) 의 기하 함수: 수심 Y -> A, P, W, R, 단면적 -> 수심, 단면계수 Ψ, 등류수심, 한계수심 |
| `single/simulate.py` | 시간 반복 (t = 0 -> T, Δt 씩) 과 연속오차 |
| `single/solver.py` | 비선형 연립방정식 F(U) = 0 을 Newton-Raphson 으로 풂 (차분 자코비안, 열 묶음) |

- **network/**
    - 단일관 모듈에서 바꾸거나 더하는 함수만 둠 (나머지 식 · 풀이 · 단면은 single/ 을 그대로 불러 씀)

| 파일 | 역할 |
| --- | --- |
| `network/boundary.py` | 관망 유입: 노드마다 다른 유입 수문곡선 |
| `network/config.py` | 관망에서만 쓰는 상수 |
| `network/fdm.py` | 관망 단면 값: 단일관 단면 값에 과부하 SLOT 을 이어 붙임 |
| `network/network.py` | 관망 격자 (링크별 구간 수, 맨홀 지표), 범람 노드 식을 더한 잔차, 링크별 Courant 수 |
| `network/runoff.py` | 강우 -> 소유역 유출: SWMM 5.2 지표 유출 (비선형 저류지) + Modified Green-Ampt 침투 |
| `network/simulate.py` | 관망 시간 반복: 단일관 시간 반복에 범람 (지표를 넘으면 다시 풂) 과 Armijo 감쇠 Newton 을 더함, 연속오차에 범람량을 넣음 |
| `network/solver.py` | 관망 Newton: 단일관 Newton 에 Armijo 감쇠를 더함 (과부하 수렴용) |

- **visualization/**

| 파일 | 역할 |
| --- | --- |
| `visualization/animation.py` | 계산 결과를 시간 슬라이더로 보는 HTML (plotly.js, 인터넷 없어도 됨), 조건을 메뉴로 고르고 슬라이더 · 재생으로 시각을 바꿈 |
| `visualization/inflow.py` | 계산에 넣는 유입 조건 그림: 단일관 · 관망 사인 유입, 관망 강우 · 소유역 유출 |

## 기본 구성

> 식 번호는 SWMM Reference Manual Vol. II (Rossman, 2017).

### 1. 노드 - 링크 구성

- 관망을 **노드** (맨홀, 합류점, 방류구) 와 **링크** (관) 로 나타낸다.
- **엇갈림 배치**: 수두 H 는 노드에서, 유량 Q 는 링크에서 계산한다.
- 관 하나를 N 구간으로 나누고, 그 사이 격자점은 **통과노드** (자체 수면적 없음, 외부 유입 없음) 로 둔다.
- 노드와 링크의 연결은 **결합 행렬 C** (링크가 노드에서 나가면 −1, 들어오면 +1) 로 나타낸다. 노드 순유입 ΣQ = C·Q + Q_ext

### 2. 변수 구성

- **미지수**: U = [모든 노드의 H, 모든 링크의 Q], 매 시간 단계마다 한꺼번에 푼다.
- **미지수에서 계산하는 값**: 수심 Y = H − Z, 단면적 A, 경심 R, 수면 폭 W (`single/section.py`)

| 입력 | 단일관 (통일안) | 관망 (SWMM Fig 2-1) |
| --- | --- | --- |
| 구성 | J1 – C1 – J2 – C2 – O1 (300 m x 2) | 노드 5 (J1~J4, Out1), 관 4 (C1~C4), J4 합류 |
| 단면 | 원형 D 1.0 m, Box 1.0 x 1.0 m | 원형 D 0.30 m (C4 0.45 m) |
| 경사, n | 0.05 %, 0.013 | 1.5 / 0.5 / 1.25 / 0.75 %, 0.01 |
| Δx, Δt | 60 m, 10 s | Courant 수 ≈ 1 이 되도록 나눔, 10 s |
| 유입 | J1 에 0.01 + 0.2·sin(πt/3600) | 노드 사인 (SIN) 또는 강우 -> 소유역 S1~S3 유출 (RAINFALL) |
| 하류 | FREE: min(Yc, YN) | FREE: min(Yc, YN) |

### 3. 초기 · 경계 조건

- **초기 조건**: 기저유량 Q₀ = 0.01 m³/s 가 흐르는 Manning 등류 상태. 모든 링크 Q = Q₀, 모든 노드 H = Z + Y_N(Q₀)
- **상류**: 유입 노드에 유입 수문곡선 Q_ext(t)
- **하류 (방류구, 식 3-15b)**: H = Z + min(Y_c, Y_N)

### 4. 이산화 식 (후방 Euler, θ = 1)

**노드 식 (식 3-15a)**: 모든 노드의 질량 보존

$$
A_S\left(H^{t+\Delta t}-H^{t}\right)-\Delta t\,\Sigma Q^{t+\Delta t}=0
$$

링크 식: 항을 하나씩 더해 가는 구조로 설계: **Kinematic** (중력 = 마찰) -> + 수면경사 = **Diffusive** -> + 관성 = **Dynamic**

**Kinematic (식 4-8)**: 구간 하류단 단면적 A₂ 하나가 미지수

$$
\beta\,\Psi\!\left(A_2^{t+\Delta t}\right)+\frac{\Delta x}{\Delta t}A_2^{t+\Delta t}-\frac{\Delta x}{\Delta t}A_2^{t}-Q_1^{t+\Delta t}=0
$$

**Diffusive**: 마찰과 수면경사가 맞섬

$$
Q^{t+\Delta t}\,\Delta Q_{friction}-\Delta Q_{pressure}=0
$$

**Dynamic (식 3-14)**: Diffusive 에 관성 (국소 + 대류) 을 더함. 관성 항 ΔQ_inertia 에 σ 를 곱함 (SWMM 기본 PARTIAL, §3.3.2: Fr ≤ 0.5 이면 1, 0.5 < Fr < 1 이면 2(1 − Fr), Fr ≥ 1 이면 0)

$$
Q^{t+\Delta t}-Q^{t}+Q^{t+\Delta t}\,\Delta Q_{friction}-\Delta Q_{inertia}-\Delta Q_{pressure}=0
$$

### 5. 풀이 알고리즘

한 시간 단계 (t -> t + Δt) 에서 하는 일:

- **Kinematic**: 상류 구간부터 차례로 A₂ 를 Newton + 이분법 (SWMM 부록 A) 으로 구한다. 하류 영향이 없어 연립하지 않는다.
- **Diffusive · Dynamic**: 노드 식 · 링크 식 전체 F(U) = 0 을 **Newton-Raphson** 으로 한꺼번에 푼다.

$$
J\,\delta=-F,\qquad U\leftarrow U+\delta,\qquad
J_{:,c}\approx\frac{F(U+h\,e_c)-F(U)}{h}
$$

- **자코비안**: 열마다 미지수를 조금 바꿔 F 의 변화로 구하는 차분 자코비안. 같은 식에 함께 들어가지 않는 미지수끼리 묶어 한 번에 바꾼다 (**열 묶음**, 단일관 21 열 -> 5 번 계산).
- **수렴**: max|δH| ≤ 0.001524 m (0.005 ft), 최대 8 회 (SWMM 과 같음)
- **연속오차**: 100·[(V_in + V₀) − (V_out + V_end)] / (V_in + V₀) [%]

### 6. 관망 확장

노드 식 · 링크 식, 단면 계산, Newton-Raphson 은 단일관 모듈 (`single/`) 을 그대로 쓰고, 아래 항목만 관망에서 바꾸거나 더한다 (`network/`).

| 항목 | 단일관 (`single/`) | 관망 (`network/`) | 파일 | 근거 |
| --- | --- | --- | --- | --- |
| 유입 | J1 한 노드에 사인 유입 | 노드마다 다른 유입 (사인 또는 강우 -> 소유역 유출) | `boundary.py` | Rossman & Simon (2022), Fig 2-1 |
| 강우 -> 유출 | 없음 | 소유역마다 비선형 저류지 + Modified Green-Ampt 침투, 미리 계산해 노드 유입으로 넣음 (저류 수심 적분은 SWMM odesolve) | `runoff.py` | Rossman (2016); Mein & Larson (1973); Kale & Sahoo (2011); Cash & Karp (1990) |
| 구간 나누기 | 관마다 5 구간 고정 (Δx 60 m) | 링크마다 Courant 수 ≈ 1 이 되도록 구간 수 N 을 정함 | `network.py` | Pachaly et al. (2022) |
| 과부하 | 없음 (관이 가득 차지 않는 조건) | 관이 거의 차면 (y/y_full ≥ 0.985) 관정 위에 좁은 가상 슬롯을 두어 수면 폭을 이어 줌 (SWMM 5.2 Sjöberg 슬롯) | `fdm.py` | Rossman & Simon (2022), 부록 식 2 |
| 범람 | 없음 (맨홀 깊이 없음) | 맨홀 지표 (관저 + 1.2 m) 를 넘는 물은 범람량으로 빠짐, 범람 노드는 노드 식 대신 H = 지표 | `network.py` | Rossman (2017), §3.3.6 · §4.3.6 |
| 시간 반복 | 단계마다 Newton 풀이 한 번 (최대 8 회 반복) | 범람 노드를 고정해 풀고, 지표를 새로 넘은 노드가 생기면 범람으로 바꿔 한 번 더 풂 | `simulate.py` | Rossman et al. (2020), Status Checks |
| Newton | 감쇠 없음 | Armijo 감쇠: 잔차가 줄어들 때까지 보정량 δ 를 줄임 (과부하 수렴용) | `solver.py` | Armijo (1966); Pawlowski et al. (2006) |
| 연속오차 | 유입 · 유출 · 저류 | 범람량을 더함: 100·[(V_in + V₀) − (V_out + V_flood + V_end)] / (V_in + V₀) | `simulate.py` | Rossman (2017), 식 3-29 |
| Courant 수 | 확인만 (최대 0.53, Box) | 계산 결과의 링크별 Courant 수 출력 (CFL 분석) | `network.py` | Pachaly et al. (2022) |

Courant 수 (후방 Euler 는 C_r > 1 이어도 발산하지 않지만 정확도가 떨어진다):

$$
C_r=\frac{\left(|\bar U|+\sqrt{g\bar A/\bar W}\right)\Delta t}{\Delta x}
$$

**확장하면서 겪은 시행착오**

1. **만관 -> 과부하 슬롯**: 관망에 실측 강우를 넣자 통일안 관경 (D 0.30 m, C4 0.45 m) 이 첨두 유량을 감당하지 못해 관이 가득 참. 가득 찬 관은 수면 폭이 0 에 가까워 노드 식이 끊기므로 SWMM 의 SLOT 을 더함.
2. **맨홀 지표 초과 -> 범람**: 맨홀 지표를 넘는 물이 생겨, 넘는 물은 범람량으로 빼고 연속오차에 넣음.
3. **Newton 발산 -> Armijo 감쇠**: 과부하 상태에서 Newton 보정량이 크게 튀어 수렴하지 않는 단계가 생겨, 잔차가 줄어들 때까지 보정량을 줄이는 Armijo 감쇠를 더함.
4. **범람으로 비교 불가 -> 관경 확대**: 통일안 관경에서는 범람량이 약 5,800 ~ 7,100 m³ 로 커서 Out1 유출이 관 용량에서 평평해지고 지연 · 첨두 감쇠를 비교할 수 없음. 그래서 관경을 키운 경우 (C1 · C3 0.5 m, C2 · C4 0.8 m) 를 따로 두어 범람 없이 모델을 비교함.
5. **차이가 작음 -> 관 길이 · 경사 민감도**: 관이 짧고 (120 m) 경사가 급해 지연 · 첨두 감쇠가 몇 분 수준으로 거의 보이지 않음. 그래서 J1 에만 20 분 사인 파를 넣고 관 길이 · 경사를 바꾼 경우를 더해 지연과 첨두 감쇠가 커지는 것을 확인함.
6. **Box 단면 수렴 -> 한계로 남김**: Box 단면은 SWMM 처럼 가득 찰 때까지 수면 폭이 B 로 유지되다 슬롯 폭으로 갑자기 줄어 Newton 이 잘 수렴하지 않음. 폭을 서서히 줄이는 방법도 시도했지만 결과가 더 나빠져 되돌렸고, Box 단면의 과부하 결과는 한계로 남김.

## 참고 문헌


- Armijo, L. (1966). Minimization of functions having Lipschitz continuous first partial derivatives. *Pacific Journal of Mathematics*, 16(1), 1–3. https://doi.org/10.2140/pjm.1966.16.1
- Cash, J. R., & Karp, A. H. (1990). A variable order Runge-Kutta method for initial value problems with rapidly varying right-hand sides. *ACM Transactions on Mathematical Software*, 16(3), 201–222. https://doi.org/10.1145/79505.79507
- Kale, R. V., & Sahoo, B. (2011). Green-Ampt infiltration models for varied field conditions: A revisit. *Water Resources Management*, 25(14), 3505–3536. https://doi.org/10.1007/s11269-011-9868-0
- Mein, R. G., & Larson, C. L. (1973). Modeling infiltration during a steady rain. *Water Resources Research*, 9(2), 384–394. https://doi.org/10.1029/WR009i002p00384
- Pachaly, R. L., Vasconcelos, J. G., Allasia, D. G., & Bocchi, J. P. P. (2022). Evaluating SWMM capabilities to simulate closed pipe transients. *Journal of Hydraulic Research*, 60(1), 74–81. https://doi.org/10.1080/00221686.2020.1866695
- Pawlowski, R. P., Shadid, J. N., Simonis, J. P., & Walker, H. F. (2006). Globalization techniques for Newton–Krylov methods and applications to the fully coupled solution of the Navier–Stokes equations. *SIAM Review*, 48(4), 700–721. https://doi.org/10.1137/S0036144504443511
- Rossman, L. A. (2016). *Storm Water Management Model reference manual volume I – Hydrology (revised)* (EPA/600/R-15/162A). U.S. Environmental Protection Agency.
- Rossman, L. A. (2017). *Storm Water Management Model reference manual volume II – Hydraulics* (EPA/600/R-17/111). U.S. Environmental Protection Agency.
- Rossman, L. A., & Simon, M. A. (2022). *Storm Water Management Model user's manual version 5.2* (EPA/600/R-22/030). U.S. Environmental Protection Agency.
- Rossman, L. A., & Simon, M. A. (2022). *Addendum to the Storm Water Management Model reference manual volume II – Hydraulics* (EPA/600/C-22/016). U.S. Environmental Protection Agency.
- Rossman, L. A., Woo, H., Tryby, M., Shang, F., Janke, R., & Haxton, T. (2020). *EPANET 2.2 user manual* (EPA/600/R-20/133). U.S. Environmental Protection Agency.
