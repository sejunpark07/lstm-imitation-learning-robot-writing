<div align="center">

# Direct Demonstration-Based Imitation Learning<br>for Contact-Rich Robot Writing

**LSTM-based position/force imitation + hybrid impedance control on a 7-DOF Franka Emika Panda**

[![ICCE 2023](https://img.shields.io/badge/IEEE%20ICCE-2023%20(Oral)-1f6feb)](https://doi.org/10.1109/ICCE56470.2023.10043386)
[![JICROS](https://img.shields.io/badge/J.%20ICROS-vol.29%20no.2%20(2023)-0d9488)](#citation)
![Robot](https://img.shields.io/badge/robot-Franka%20Panda%207--DOF-6b7280)
![Stack](https://img.shields.io/badge/PyTorch%20%7C%20MATLAB-informational)

<img src="assets/writing_experiment.gif" width="70%" alt="Direct demonstration and autonomous writing on a whiteboard">

<sub><b>First (직접교시):</b> kinesthetic (direct) demonstration of the word “ETRI”. <b>Then (임피던스 제어기):</b> the robot writes it alone, tracking the learned position <i>and</i> force profile with the impedance controller.</sub>

</div>

---

## TL;DR

Most robot-writing work imitates **only the pen trajectory**. Writing on a board is a *contact-rich* task: the robot must also press with the right force, and the board pushes back. This project learns **both** the position and the contact-force profile from a few human demonstrations and tracks them with a **position/force impedance controller**, so the robot writes as the demonstrator intended even when the start pose or the surface stiffness changes.

| | Summary |
|---|---|
| **Demonstrations** | 5 direct (kinesthetic) demonstrations of “ETRI” on a whiteboard |
| **Data** | 22,923 raw samples → 2,049 informative samples after preprocessing (threshold 0.05) |
| **Learner** | 5-layer LSTM (hidden 256), autoregressive 8-D state: position (3) + quaternion (4) + contact force (1) |
| **Controller** | Hybrid position/force impedance controller with dynamics compensation (Franka FCI, 1 kHz) |
| **Result** | LSTM reference reduces RSSE vs. a GAN-based generator by **24–66 % on every axis**; the real robot writes “ETRI” with the demonstrated force |

---

## Pipeline

```mermaid
flowchart TB
    subgraph Demo["① Direct demonstration"]
        direction LR
        H([Human guides the arm]) --> FT[Robotiq F/T sensor<br/>100 Hz]
        H --> FK[Franka state<br/>pose + quaternion]
    end
    subgraph Learn["② Imitation learning"]
        direction LR
        P[Pre-processing<br/>normalize · quantize · resample] --> L[LSTM ×5 layers<br/>autoregressive rollout]
    end
    subgraph Ctrl["③ Execution"]
        direction LR
        I[Linear interpolation<br/>to 1 kHz reference] --> Z[Hybrid position/force<br/>impedance controller] --> R([Franka Panda<br/>writes on board])
    end
    FT --> P
    FK --> P
    L -- "x_d(t), f_d(t)" --> I
```

<p align="center"><img src="assets/system_architecture.png" width="78%" alt="Hardware / software architecture"></p>

---

## Method

### 1. Robot model and task-space kinematics

```math
M(q)\ddot q + C(q,\dot q)\dot q + G(q) = \tau ,\qquad
\dot x = J(q)\dot q ,\qquad
\ddot q = J^{-1}(q)\big(\ddot x - \dot J(q,\dot q)\,\dot q\big)
```

### 2. Position/force impedance controller

A conventional impedance controller is either *position-based* ($M_d\ddot{\tilde x}+B_d\dot{\tilde x}+K_d\tilde x=-f_e$) or *force-based*. We combine both so the robot follows the learned trajectory **and** the learned contact force:

```math
M_d\,\ddot{\tilde x} + B_d\,\dot{\tilde x} + K_d\,\tilde x - f_d = -f_e,\qquad \tilde x := x_d - x
```

Solving for the commanded acceleration and mapping it through the dynamics gives the control torque

```math
\begin{aligned}
\tau = {} & M(q)J^{-1}(q)\Big\{\ddot x_d + M_d^{-1}B_d\dot{\tilde x} + M_d^{-1}K_d\tilde x \\
& \qquad - M_d^{-1}f_d + M_d^{-1}f_e - \dot J(q,\dot q)\dot q\Big\} + \mathcal N(q,\dot q) - J^\top(q) f_e
\end{aligned}
```

with $\mathcal N(q,\dot q)=C(q,\dot q)\dot q+G(q)$ for feedback linearization.

<p align="center"><img src="assets/impedance_controller_block.png" width="78%" alt="Impedance controller block diagram"></p>

### 3. LSTM imitation of position **and** force

Each sample is an 8-D state $s_i=[p_x,p_y,p_z,\,r_x,r_y,r_z,r_w,\,f]$. The LSTM is trained as a one-step predictor and then rolled out autoregressively to generate the full reference:

```math
\hat s_{i+1} = \mathrm{LSTM}_\theta(s_{i-k+1},\dots,s_i),\qquad
\mathcal L(\theta)=\frac{1}{l}\sum_{i=1}^{l}\big\lVert s_{i+1}-\hat s_{i+1}\big\rVert
```

---

## Results

### Demonstrations

<p align="center"><img src="assets/demonstrations.png" width="95%" alt="Five demonstrations and measured contact force"></p>

### Generated reference (simulation)

The learned reference recovers the stroke structure of all four letters, and its color encodes the **contact force** the impedance controller is asked to apply.

<p align="center"><img src="assets/lstm_writing_sim.gif" width="80%" alt="Animated LSTM-generated writing reference with force profile"></p>

<p align="center"><img src="assets/lstm_reference.png" width="88%" alt="LSTM reference over demonstrations"></p>

### LSTM vs. GAN-based trajectory generator

Root-sum-square error to the demonstration (from the ICCE 2023 paper):

<p align="center"><img src="assets/rsse_gan_vs_lstm.png" width="70%" alt="RSSE GAN vs LSTM"></p>

| RSSE | $p_x$ | $p_y$ | $p_z$ | $r_x$ | $r_y$ | $r_z$ |
|---|---|---|---|---|---|---|
| GAN | 0.3058 | 1.4653 | 1.3160 | 0.2345 | 0.4583 | 0.5517 |
| **LSTM** | **0.1055** | **0.6841** | **0.6026** | **0.1784** | **0.1862** | **0.2173** |

### Real-robot writing

The robot wrote “ETRI” on a soft whiteboard with the learned force profile. Because the board is compliant, strokes drift slightly in the pressing direction, which the impedance controller absorbs instead of fighting. A full-resolution video is in [`video/writing_task_experiment.mp4`](video/writing_task_experiment.mp4).

---

## Repository structure

```
├── learning/
│   ├── preprocessing_data.m        # normalize / quantize demonstrations → training set
│   └── learning_lstm.py            # 5-layer LSTM, autoregressive rollout (PyTorch)
├── control/
│   ├── trajectory_interpolation.m  # LSTM output → 1 kHz position/force reference
│   ├── simulation.m                # hybrid impedance controller (Franka model)
│   ├── raw_data_plotting.m         # 3-D plot of the 5 demonstrations
│   └── experiment_plot.m           # reference vs. measured trajectories
├── data/
│   ├── raw_data/task2/             # 5 “ETRI” demonstrations (pose + F/T)
│   ├── preprocessing_data/task2/   # 2,049-sample training set
│   ├── learning_data/task2/        # LSTM output (normalized)
│   └── trajectory_data/task2/      # 1 kHz reference fed to the controller
├── video/writing_task_experiment.mp4
└── assets/                         # figures and GIFs used in this README
```

**Run**

```bash
cd learning && python learning_lstm.py          # train + generate reference
# MATLAB (R2021a+), from control/:
#   trajectory_interpolation   -> data/trajectory_data/task2/*.csv
#   raw_data_plotting          -> 3-D plot of the demonstrations
```

> `control/simulation.m` calls the Franka Panda model functions (`get_MassMatrix`, `get_JacobianZ2YZ1`, …) from the lab’s internal toolbox, which is not redistributed here.

---

## Citation

```bibtex
@inproceedings{park2023direct,
  title     = {Direct Demonstration-Based Imitation Learning and Control for Writing Task of Robot Manipulator},
  author    = {Park, Sejun and Park, Ju Hyun and Lee, Sangmoon},
  booktitle = {2023 IEEE International Conference on Consumer Electronics (ICCE)},
  pages     = {1--3},
  year      = {2023},
  doi       = {10.1109/ICCE56470.2023.10043386}
}

@article{park2023lstm,
  title   = {LSTM-Based Imitation Learning of Robot Manipulator Using Impedance Control},
  author  = {Park, Sejun and Jo, Seonghyeon and Lee, Sangmoon},
  journal = {Journal of Institute of Control, Robotics and Systems},
  volume  = {29}, number = {2}, pages = {107--112}, year = {2023}
}
```

## Acknowledgements

Physical Intelligence Laboratory, Kyungpook National University (advisor: Prof. Sangmoon Lee). Supported by the National Research Foundation of Korea (NRF-2022R1A4A1023248). The MATLAB data-processing and controller scripts build on code by Seonghyeon Jo (ETRI).
