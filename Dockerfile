FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
EXPOSE 10000

CMD ["bash", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port 8000 & BACKEND_PID=$!; streamlit run frontend/app.py --server.address 0.0.0.0 --server.port ${PORT:-10000} & FRONTEND_PID=$!; wait -n $BACKEND_PID $FRONTEND_PID; STATUS=$?; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit $STATUS"]