# AMD AI GPU + EPYC Buy System

這是 AMD 專用 Streamlit App，不是單純換 ticker。

核心邏輯：

- MI-series AI GPU adoption / revenue
- ROCm vs CUDA gap
- EPYC server CPU share / data center base
- Hyperscaler customer breadth
- Gross margin / FCF
- Client / gaming / semi-custom drag
- Supply chain / execution / competition pressure
- PE / AI-GPU-adoption-adjusted PEG
- yfinance macro proxy，沒有 pandas_datareader / FRED dependency

## 本機執行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Streamlit Cloud

Main file path:

```text
streamlit_app.py
```

建議 Python 3.11 或 3.12。
