# 🔐 Security Policy

## 📌 Overview

**ROBOARM X** is a 3D robotic-arm simulation, control, and local AI copilot platform provided for academic, research, and engineering demonstration purposes.

---

## 🚨 Reporting Security & Safety Issues

If you discover:

* Bypass of `CommandValidator` or `RobotModel` joint-limit enforcement
* Local AI prompt-injection or schema validation flaws
* Unsafe physics/control behavior or dependency vulnerabilities
* Security flaws in serialization (`RobotSpecStore` / sequence JSON)

Please report responsibly to the maintainer.

---

## 📧 Contact

Maintainer: **Bhavya Kansal**
🌐 https://bhavyakansal.dev

---

## ⚠️ Hardware Safety Notice

* **E-STOP** in this software is a **simulator software hold**, not a certified industrial safety relay.
* Do not connect physical motors or actuators without hardware limit switches, certified emergency-stop circuits, and qualified supervision.
* Keep Ollama bound strictly to local loopback (`127.0.0.1`) unless explicitly secured.
