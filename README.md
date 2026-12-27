# IMORP-NSGA2-DC
**Interactive Multi-Objective Requirements Prioritization Framework Using NSGA-II and Deep Crossover**

چارچوب نرم‌افزاری و پژوهشی اولویت‌بندی تعاملی و چندهدفه نیازمندی‌های نرم‌افزار مبتنی بر مدل **Tonella (2013)**، الگوریتم مستقل **NSGA-II (Deb et al., 2002)** و طرح‌های چندمرحله‌ای **Deep Crossover (Derouiche et al., 2025)**.

## ساختار پروژه
```
imorp_framework/
├── backend/
│   ├── core/                 # هر ۱۴ ماژول هسته الگوریتمی و آماری (مستقل از UI)
│   ├── db/                   # SQLAlchemy + SQLite ORM
│   └── api/                  # FastAPI REST API + Export (CSV, XLSX, PDF)
├── frontend/                 # رابط کاربری فارسی و RTL (React + TypeScript + Vite + Tailwind)
├── datasets/synthetic/       # ۵ مجموعه داده مصنوعی (N=10, 20, 50, 100, 200)
├── experiments/
│   ├── run_exp1a_evals.py    # آزمایش ۱A (بودجه ارزیابی یکسان، ۳۰ تکرار)
│   ├── run_exp1b_gens.py     # آزمایش ۱B (تعداد نسل یکسان، ۳۰ تکرار)
│   ├── run_exp2_nl.py        # آزمایش ۲ (تحلیل حساسیت عمق NL)
│   ├── run_exp3_interactive.py # آزمایش ۳ (کارایی تعامل هوشمند انسانی)
│   ├── run_exp4_scalability.py # آزمایش ۴ (مقیاس‌پذیری تا N=200)
│   ├── results/              # فایل‌های JSON نتایج واقعی و آمارها
│   └── figures/              # ۶ نمودار تحلیلی واقعی (PNG)
├── tests/                    # آزمون‌های واحد، الگوریتمی و یکپارچگی
├── docs/
│   └── RESEARCH_REPORT_FA.md # گزارش نهایی پژوهش (مدل ریاضی، نتایج و تحلیل ۶ فرضیه)
└── requirements.txt
```

## راهنمای اجرا روی سیستم شخصی (Windows PowerShell / Linux / macOS)

### ۱. راه‌اندازی Backend (Python 3.12+)
```powershell
cd imorp_framework
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.api.main:app --reload --port 8000
```

### ۲. راه‌اندازی Frontend (React + Vite + Tailwind RTL)
```powershell
cd imorp_framework/frontend
npm install
npm run dev
```
سپس مرورگر را در آدرس `http://localhost:5173` باز کنید.

### ۳. اجرای تست‌های خودکار
```powershell
cd imorp_framework
pytest -v
# یا بدون نیاز به pytest:
python -m unittest discover -s tests -v
```

### ۴. بازتولید آزمایش‌های پژوهشی
```powershell
python experiments/run_exp1a_evals.py
python experiments/run_exp1b_gens.py
python experiments/run_exp2_nl.py
python experiments/run_exp3_interactive.py
python experiments/run_exp4_scalability.py
```
