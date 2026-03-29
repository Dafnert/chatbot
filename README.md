# RAG Question Answering System
 
## 📋 Descripción del proyecto
 
Este proyecto implementa un sistema de **Retrieval-Augmented Generation (RAG)** que responde preguntas en inglés basándose exclusivamente en una base de conocimiento local.
 
El sistema combina:
- Un modelo de **embeddings** (`MongoDB/mdbr-leaf-ir`) para recuperar los documentos más relevantes mediante similitud coseno.
- Un modelo de **lenguaje** (`PleIAs/Pleias-RAG-350M`) que genera respuestas a partir del contexto recuperado.
- Una interfaz web construida con **Gradio**.
 
### Flujo del sistema
 
```
Pregunta del usuario
        │
        ▼
Embedding de la consulta
        │
        ▼
Búsqueda por similitud coseno sobre los documentos
        │
        ▼
Recuperación de los Top-K documentos más relevantes
        │
        ▼
Construcción del prompt (contexto + pregunta)
        │
        ▼
Generación de respuesta con el LLM
        │
        ▼
Respuesta mostrada al usuario
```
 
---
 
## ⚙️ Instalación
 
### 1. Clonar el repositorio
 
```bash
git clone <repo-url>
cd <repo-name>
```
 
### 2. Crear y activar un entorno virtual (recomendado)
 
```bash
python -m venv venv
 
# Linux / macOS
source venv/bin/activate
 
# Windows
venv\Scripts\activate
```
 
### 3. Instalar dependencias
 
```bash
pip install -r requirements.txt
```
 
---
 
## 🚀 Ejecución local
 
```bash
python app.py
```
 
La interfaz estará disponible en `http://localhost:7860`.
 
---
 
## 🌐 Despliegue en Hugging Face Spaces
 
1. Crea un nuevo Space en [huggingface.co/spaces](https://huggingface.co/spaces) con SDK **Gradio**.
2. Sube los archivos `app.py`, `rag_engine.py`, `documents.json` y `requirements.txt`.
3. El Space arrancará automáticamente y expondrá la API REST de Gradio.
 
---
 
## 🔌 Ejemplo de uso de la API (cliente Gradio)
 
Una vez desplegada la aplicación (local o en Hugging Face Spaces), puedes consultarla programáticamente usando [`gradio_client`](https://github.com/gradio-app/gradio-client).
 
### Instalación del cliente
 
```bash
pip install gradio_client
```
 
### Ejemplo de llamada
 
```python
from gradio_client import Client
 
# Apunta a tu Space de Hugging Face o a localhost:7860 si es local
client = Client("Dafne00/chatbot")
 
result = client.predict(
    query="Where is the hospital located?",  # Pregunta
    top_k=5,                                 # Número máximo de documentos a recuperar
    umbral=0.55,                             # Umbral mínimo de similitud (0.0 – 1.0)
    api_name="/ask"
)
 
print(result[0])  # Respuesta generada por el LLM
print(result[1])  # Documentos recuperados usados como contexto
```
 
### Salida esperada
 
```
The hospital is located at xyz, abc, 1234, Nepal.
---
Hospital location: The hospital is located at xyz, abc, 1234, Nepal.
---
Hospital contact details: You can contact the hospital at email testing@gmail.com, ...
```
 
### Parámetros de la API
 
| Parámetro | Tipo | Rango | Descripción |
|-----------|------|-------|-------------|
| `query` | `str` | — | Pregunta en lenguaje natural |
| `top_k` | `int` | 1 – 5 | Número de documentos a recuperar |
| `umbral` | `float` | 0.0 – 1.0 | Umbral mínimo de similitud coseno |
 
### Valores de retorno
 
| Índice | Contenido |
|--------|-----------|
| `result[0]` | Respuesta generada por el modelo |
| `result[1]` | Documentos recuperados, separados por `---` |
 
---
 
## 📁 Estructura del proyecto
 
```
├── app.py              # Interfaz Gradio
├── rag_engine.py       # Lógica RAG: embeddings, recuperación y generación
├── documents.json      # Base de conocimiento local
├── requirements.txt    # Dependencias Python
└── test
  └── test-api-space.py   # Script de prueba de la API desplegada
```
 
---
 
## 🧩 Dependencias principales
 
| Paquete | Uso |
|---------|-----|
| `torch` | Operaciones tensoriales y similitud coseno |
| `transformers` | Tokenizador e inferencia del LLM |
| `sentence-transformers` | Pipeline del modelo de embeddings |
| `gradio` | Interfaz web y servidor de API |
| `fastapi` / `uvicorn` | Backend REST opcional |
 
