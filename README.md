# Principles of Robot Autonomy II (CS237B)

Homework solutions from **Stanford CS237B: Principles of Robot Autonomy II**, the sequel to AA274A, focused on decision-making under uncertainty: sequential decision problems, imitation learning, and shared autonomy / intent inference.

Part of my Stanford Graduate Certificate in Robotics and Autonomous Systems (in progress, expected June 2027), collected with AA203 and AA274A in the [Robotics and Autonomous Systems Graduate Certificate](https://github.com/ricardpaschoeto/Robotics-and-Autonomous-Systems-Graduate-Certificate) repository.

## What is inside

### HW01 — Sequential decision-making foundations (`HW01`)
- Written solution and code for the first assignment (MDP-style formulation and solution methods), with assignment statement and write-up (PDF/DOCX).

### HW02 — Planning under uncertainty (`HW02`)
- Three problem folders with implementations, requirements, and written solution, building on probabilistic planning and policy computation.

### HW03 — Imitation learning and shared autonomy (`HW03`)
- **Imitation learning** training pipelines: behavioral cloning-style training (`train_il.py`), distributional variant (`train_ildist.py`), and conditional imitation learning (`train_coil.py`), with corresponding test scripts.
- **Intent inference and shared autonomy** (`intent_inference.py`, `shared_autonomy.py`): inferring the human's goal from inputs and blending human commands with autonomous assistance, evaluated in the `gym_carlo` driving environment.
- Policies, data, and results included.

Each homework folder contains the assignment statement, my written solution, and code.

## Methods and tools

- **Decision-making:** MDPs, planning under uncertainty, policy computation
- **Learning:** imitation learning (including conditional and distributional variants), intent inference, shared autonomy
- **Stack:** Python (NumPy, PyTorch-style training scripts), Gym-style environments

## How to run

```bash
cd HW03
pip install -r requirements.txt
python train_il.py        # train an imitation-learning policy
python play.py            # evaluate / visualize behavior
```

This is coursework: some folders include starter code provided by the course staff, completed as part of the assignments.

## Author

**Ricardo Paschoeto** — Electronic & Computer Engineer; machine learning and instrumentation & control for safety-critical industrial systems.
[LinkedIn](https://www.linkedin.com/in/ricardo-paschoeto-719a9824/) · [GitHub](https://github.com/ricardpaschoeto)
