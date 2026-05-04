# 📊 Portfolio Risk Dashboard

Dashboard interactivo de análisis de riesgo de portafolios con Bootstrap VaR, Monte Carlo y Backtesting. Datos reales de **Yahoo Finance** via `yfinance`.

## 🖥️ Correr localmente

### 1. Clonar / descargar el proyecto
```bash
# Si usas git:
git clone https://github.com/TU_USUARIO/portfolio-dashboard.git
cd portfolio-dashboard

# O simplemente copia los archivos en una carpeta
```

### 2. Crear entorno conda (recomendado — ya tienes Anaconda)
```bash
conda create -n portfolio_dashboard python=3.11 -y
conda activate portfolio_dashboard
pip install -r requirements.txt
```

### 3. Ejecutar
```bash
streamlit run app.py
```
Se abrirá automáticamente en `http://localhost:8501`

---

## 🌐 Deploy en Streamlit Cloud (GRATIS)

### Paso 1 — Subir a GitHub
1. Crea un repositorio nuevo en [github.com](https://github.com)
2. Sube los archivos:
   ```
   portfolio-dashboard/
   ├── app.py
   ├── requirements.txt
   └── .streamlit/
       └── config.toml
   ```
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
   git push -u origin main
   ```

### Paso 2 — Deploy en Streamlit Cloud
1. Ve a [share.streamlit.io](https://share.streamlit.io)
2. Inicia sesión con tu cuenta de GitHub
3. Clic en **"New app"**
4. Selecciona tu repositorio y el archivo `app.py`
5. Clic en **"Deploy"** → en ~2 minutos tienes tu URL pública

**URL resultante:** `https://TU_USUARIO-portfolio-dashboard-app-XXXXX.streamlit.app`

---

## 🔧 Alternativa: Render.com (también gratis)

1. Ve a [render.com](https://render.com) → New → Web Service
2. Conecta tu repositorio de GitHub
3. Configura:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.headless true`
4. Deploy → URL pública lista

---

## 📊 Funcionalidades

| Pestaña | Contenido |
|---------|-----------|
| 📈 Precios & Retornos | Precios normalizados, retornos por activo, retornos diarios, volatilidad rolling 30d/90d |
| 🎯 Riesgo VaR | Distribución empírica vs Normal, Bootstrap VaR (200 muestras), tabla comparativa |
| 🚀 Simulación Bootstrap | Fan Chart P5/P25/P50/P75/P95, distribución valor final, métricas probabilísticas |
| 🔗 Portafolio & Correlación | Heatmap correlaciones, contribución al riesgo (pie), Max Drawdown, frontera riesgo-retorno |
| 🔍 Backtesting | Retornos vs umbral VaR, violaciones marcadas, interpretación automática |
| 📋 Estadísticas | Tabla completa por activo (Sharpe, VaR, skewness, kurtosis) + resumen portafolio |

## ⚙️ Parámetros configurables (sidebar)

- **Tickers:** hasta 10 activos de Yahoo Finance
- **Período:** 2y, 3y, 5y, 7y, 10y
- **Capital inicial:** cualquier monto en USD
- **Nivel de confianza VaR:** 90%, 95%, 99%
- **Horizonte de simulación:** 5–90 días
- **Escenarios bootstrap:** 500–10,000
- **Pesos:** igual peso (1/N) o personalizados por slider

## 📦 Stack tecnológico

- **`streamlit`** — Framework UI web
- **`yfinance`** — Datos reales de Yahoo Finance (gratis, sin API key)
- **`plotly`** — Gráficas interactivas
- **`numpy` / `pandas`** — Cálculos numéricos
- **`scipy`** — Estadísticas (norm, skewness, kurtosis)
