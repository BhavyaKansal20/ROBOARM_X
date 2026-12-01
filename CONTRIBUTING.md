# 🤝 Contributing Guidelines

Thank you for your interest in contributing 🚀
This project is maintained by **Bhavya Kansal** and focuses on real-time 3D robotics simulation, kinematics, planning, and control.

---

## 🧠 Contribution Scope

You can contribute by:

* Improving kinematics, dynamics, or motion-planning algorithms
* Enhancing 3D CAD rendering performance or PySide6 studio UX
* Fixing bugs or edge cases in simulation backends
* Expanding automated `pytest` coverage and documentation
* Adding verified hardware or ROS 2 adapters following `RobotBackend` contracts

---

## 🛠 How to Contribute

1. Fork the repository
2. Create a new branch:

```bash
git checkout -b feature/your-feature-name
```

3. Make your changes and run verification:

```bash
python scripts/diagnose.py
pytest -q
```

4. Commit your changes:

```bash
git commit -m "feat: improve controller tracking accuracy"
```

5. Push to the branch:

```bash
git push origin feature/your-feature-name
```

6. Open a **Pull Request** and describe the changes and test results.

---

## 🛑 Code Standards

* Ensure your code is clean, typed, and preserves all `RobotModel` limit checks.
* Do not expose any API keys or secrets in your commits.
* Make sure your PR passes `pytest -q` and resolves a clear issue or adds a well-scoped feature.

---

Thank you for helping to improve **ROBOARM X**! 🤖
