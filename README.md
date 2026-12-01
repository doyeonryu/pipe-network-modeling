# 관망 모델링 (Pipe Network Modeling)

1차원 Saint-Venant 방정식을 SWMM(Rossman, 2017) 방식의 유한차분법으로 이산화하고, 매 시간 단계의 비선형 연립방정식을 차분 자코비안 Newton-Raphson으로 푸는 Python 코드이다. 원형관·Box관 단면과 Kinematic · Diffusive · Dynamic 세 모델을 같은 코드 구조로 계산한다.

공통 모듈(`code/` 의 `single_pipe.py` 외 파일)은 노드 · 링크 표를 받아 임의의 관망을 조립하도록 작성되어 있고, 경우마다 실행 파일과 결과 폴더를 하나씩 둔다.

| 경우 | 실행 파일 | 결과 |
| --- | --- | --- |
| 단일관 (J1 – C1 – J2 – C2 – O1) | `code/single_pipe.py` | `result/single_pipe/` |

## 실행

```bash
pip install numpy matplotlib
cd code
python single_pipe.py # BOX / DYNAMIC
python single_pipe.py --section CIRCULAR --model KINEMATIC
python single_pipe.py --all # 단면 2 × 모델 3 = 6 경우
python single_pipe.py --steady --model DYNAMIC # 정상류 검증
```

결과 그림은 `result/` 에 저장된다.

## 코드 구성

| 파일 | 역할 |
| --- | --- |
| `code/single_pipe.py` | 실행 파일: 노드 · 링크 표, 변수 설정, 유입, 결과 출력 · 그림 |
| `code/fdm.py` | 차분식: 링크식 (3-14), 노드식 (3-15a), 운동파 (4-8), 단면값 |
| `code/network.py` | 노드 · 링크 표 → 계산 격자, 위상정렬, 결합 행렬, 잔차 F(U) |
| `code/solver.py` | 차분 자코비안, Newton-Raphson |
| `code/run.py` | 시간 반복, 연속오차 |
| `code/boundary.py` | 초기조건 (기저유량 등류), 하류 자유유출 수심 |
| `code/section.py` | 원형관 · Box관 단면, 등류수심, 한계수심, 정상 수면곡선 |
| `code/common.py` | 상수 (g), 결과 저장 경로 |

실행 파일은 입력과 출력만 갖고, 식 · 격자 · 풀이 · 시간 반복은 모듈로 나눴다. 노드 · 링크 표만 바꾸면 같은 모듈로 관망(합류, 관마다 다른 단면)도 계산할 수 있다.

## 1. 구성: 노드 – 링크 – 노드

```
 Q_in(t)
   ↓
  J1 ───── C1 (300 m) ───── J2 ───── C2 (300 m) ───── O1 → 자유유출
 z=0.30                    z=0.15                    z=0.00
```

- **노드**: J1 (유입 노드), J2 (통과 노드), O1 (방류구)
- **링크**: C1, C2 (각 300 m, 경사 0.0005)
- **계산 격자**: 링크마다 5구간 (Δx = 60 m). 내부 격자점은 통과 노드(맨홀 면적 A_SN = 0)이고 관저고는 선형 보간
- **엇갈림 배치**: 수두 H 는 노드, 유량 Q 는 링크(구간)에서 계산
- **번호**: 위상정렬로 상류부터 (J1, C1_n01 … C1_n04, J2, C2_n01 … C2_n04, O1 / C1_s01 … C2_s05)
- **결합 행렬 C** (노드 × 링크): 링크가 노드에서 나가면 -1, 들어오면 +1. 노드 유량 수지 ΣQ = C·Q + Q_ext
- **미지수**: U = [H 11개, Q 10개] = 21개

## 2. 변수 설정

| 변수 | 값 | 코드 |
| --- | --- | --- |
| 전체 길이, 경사 | 600 m, 0.0005 | `L_TOTAL`, `S0` |
| 관저고 J1 / J2 / O1 | 0.30 / 0.15 / 0.00 m | `Z_IN`, `Z_J2`, `Z_OUT` |
| 단면 | Box 1.0 × 1.0 m, 원형 D = 1.0 m | `B`, `Y_BOX`, `D` |
| Manning n | 0.013 | `N_MAN` |
| 구간 수, Δx | 링크마다 5, 60 m | `N_SEG` |
| Δt, 계산 시간 | 10 s, 2 시간 | `DT`, `T_END` |
| 상류 유입 | Q_in = 0.01 + 0.2·sin(πt/3600) (0 ≤ t ≤ 3600 s), 이후 0.01 m³/s, 첨두 0.21 m³/s | `Q0`, `QP`, `T_IN` |
| 하류 경계 | 자유유출 Y* = min(Yc, YN) | `outfall_head()` |
| 수렴 판정 | max\|δH\| ≤ 0.001524 m (0.005 ft), 최대 8회 | `HEAD_TOL`, `MAX_TRIALS` |
| 차분 섭동 | h = 10⁻⁷·max(1, \|x\|) | `FD_EPS` |

## 3. 초기조건

기저유량 Q₀ = 0.01 m³/s 가 흐르는 Manning 등류 상태에서 시작한다.

- 모든 링크 Q = Q₀
- 모든 노드 H = Z + Y_N(Q₀): Box 0.0472 m, 원형 0.0948 m (반올림하지 않음)

## 4. FDM 식 (후방 오일러 θ = 1, 모든 값은 t+Δt)

기호는 SWMM Reference Manual Vol. II (Rossman, 2017) 와 같다. H 수두, Y = H - Z 수심, A 단면적, W 수면폭, R 동수반경, 링크 양 끝 1 (상류) · 2 (하류), L = Δx.

### 4.1 노드 연속식 (식 3-15a)

$$
F_{H,i}=A_{S,i}\left(H_i^{t+\Delta t}-H_i^{t}\right)-\Delta t\sum Q_i^{t+\Delta t}=0
$$

$$
\sum Q_i=\sum_j C_{ij}Q_j+Q_{ext,i},\qquad
A_{S,i}=\max\left(A_{S,min},\;A_{SN}+\sum A_{SL}\right),\qquad
A_{SL}=\frac{W_1+\bar W}{2}\cdot\frac{L}{2}\ \text{(식 3-21)}
$$

A_S,min = 1.167 m² (식 3-22), 통과 노드 A_SN = 0.

### 4.2 방류구 (식 3-15b, 자유유출)

$$
F_{H,O1}=H_{O1}-\left(Z_{O1}+\min(Y_c,\;Y_N)\right)=0
$$

### 4.3 링크 운동량식 (식 3-14, Diffusive · Dynamic)

$$
F_{Q,j}=c_1\left(Q^{t+\Delta t}-Q^{t}\right)+Q^{t+\Delta t}\,\Delta Q_{friction}-c_2\,\Delta Q_{inertia}-\Delta Q_{pressure}=0
$$

$$
\Delta Q_{inertia}=\sigma\left[2\bar U\left(\bar A-\bar A^{t}\right)+\bar U^{2}\frac{A_2-A_1}{L}\Delta t\right],\qquad
\Delta Q_{pressure}=-g\bar A'\frac{H_2-H_1}{L}\Delta t,\qquad
\Delta Q_{friction}=\frac{g\,n^2\,|\bar U|\,\Delta t}{\bar R'^{4/3}}
$$

| 모델 | c₁ | c₂ |
| --- | --- | --- |
| DYNAMIC | 1 | 1 |
| DIFFUSIVE | 0 | 0 |

링크 평균값과 상류 가중 (식 3-16 ~ 3-20):

$$
\bar Y=\frac{Y_1+Y_2}{2},\quad \bar A=A(\bar Y),\quad \bar R=R(\bar Y),\quad \bar U=\frac{Q}{\bar A},\quad
Fr=\frac{|\bar U|}{\sqrt{g\bar A/\bar W}}
$$

$$
\sigma=\begin{cases}1 & Fr\le 0.5\\ 2(1-Fr) & 0.5<Fr<1\\ 0 & Fr\ge 1\end{cases},\qquad
\bar A'=A_1+\sigma(\bar A-A_1),\qquad \bar R'=R_1+\sigma(\bar R-R_1)
$$

### 4.4 운동파 (식 4-8, Kinematic)

구간마다 상류부터, 미지수는 하류단 단면적 A₂ 하나:

$$
\beta\,\Psi\left(A_2^{t+\Delta t}\right)+C_1A_2^{t+\Delta t}+C_2=0,\qquad
C_1=\frac{L}{\Delta t},\quad C_2=-\frac{L}{\Delta t}A_2^{t}-Q_1^{t+\Delta t},\quad
\beta=\frac{\sqrt{S_0}}{n},\quad \Psi=AR^{2/3}
$$

Q₁ 은 바로 윗 구간의 Q₂ (첫 구간은 Q_in), 근은 Newton + 이분법 (|ΔA| < 0.001 A_full).

### 4.5 단면

- 원형관: θ = 2·arccos(1 - 2Y/D), A = D²/8·(θ - sin θ), P = Dθ/2, W = D·sin(θ/2)
- Box관: A = bY, W = b, P = b + 2Y (수심 97 % 초과 시 P 에 상판 폭을 더함, 식 5-9)
- 관정 초과 시 과부하 노드는 ΣQ = 0 (식 3-26)

### 4.6 풀이

매 Δt 마다 F(U) = [F_H (11개), F_Q (10개)] = 0 을 Newton-Raphson 으로 푼다.

$$
J_{:,c}\approx\frac{F(U+h\,e_c)-F(U)}{h},\quad h=10^{-7}\max(1,|U_c|),\qquad
J\,\delta=-F,\qquad U\leftarrow U+\delta
$$

### 4.7 연속오차

$$
\text{연속오차}\,[\%]=100\times\frac{(V_{in}+V_0)-(V_{out}+V_{flood}+V_{end})}{V_{in}+V_0}
$$

저류 V = Σ 링크 Ā·L (운동파는 Σ L·A₂).

## 5. 결과

### 5.1 방류구 유출 첨두 (첨두 시각)

| 단면 | Kinematic | Diffusive | Dynamic |
| --- | --- | --- | --- |
| Box 1.0 × 1.0 m | 0.2054 m³/s (42.2 min) | 0.2002 (39.2 min) | 0.1991 (39.5 min) |
| 원형 D = 1.0 m | 0.2058 (41.7 min) | 0.2006 (39.0 min) | 0.1994 (39.3 min) |

| 단면 | 모델 | 최대 수심 [m] | 연속오차 [%] | Newton 평균 / 최대 | 미수렴 |
| --- | --- | --- | --- | --- | --- |
| Box | Kinematic | 0.350 | -0.001 | – | 0 |
| Box | Diffusive | 0.336 | 0.136 | 1.32 / 3 | 0 |
| Box | Dynamic | 0.337 | 0.136 | 1.33 / 2 | 0 |
| 원형 | Kinematic | 0.435 | -0.003 | – | 0 |
| 원형 | Diffusive | 0.422 | 0.174 | 1.34 / 3 | 0 |
| 원형 | Dynamic | 0.422 | 0.176 | 1.35 / 2 | 0 |

Diffusive · Dynamic 의 연속오차 약 0.14 % 는 t = 0 의 방류구 수심(등류수심)이 첫 단계에 자유유출 수심으로 떨어지면서 마지막 링크 절반의 저류가 줄어드는 양이다.

### 5.2 유입 · 유출 수문곡선 (6 경우)

![6 경우 유출 수문곡선](result/single_pipe/hydrograph_all.png)

### 5.3 Box관 Dynamic: 수문곡선과 시각별 수심

![Box Dynamic](result/single_pipe/box_dynamic.png)

### 5.4 원형관 Dynamic: 수문곡선과 시각별 수심

![원형 Dynamic](result/single_pipe/circular_dynamic.png)

### 5.5 정상류 검증 (Box, 유입 0.21 m³/s 일정)

| 모델 | 기준 해 | 최대 차이 |
| --- | --- | --- |
| Kinematic | Manning 등류수심 0.3501 m | 0.00 % |
| Diffusive | 정상 점변류 수면곡선 (관성 없음) | 1.91 % |
| Dynamic | 정상 점변류 수면곡선 | 3.30 % |

최대 차이는 방류구 바로 앞 격자점에서 나타난다.

![정상류 Box Dynamic](result/single_pipe/steady_box_dynamic.png)

### 5.6 자코비안 구조 (21 × 21, Box Dynamic)

![자코비안](result/single_pipe/jacobian_box_dynamic.png)

## 참고문헌

- Rossman, L. A. (2017). *Storm Water Management Model Reference Manual, Volume II – Hydraulics*. EPA/600/R-17/111, U.S. EPA.
