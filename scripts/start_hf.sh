#!/bin/bash
set -e

# Lance l'API en arrière-plan
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Attend que l'API soit prête (max 30s)
for i in {1..30}; do
  if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
    echo "API prête après ${i}s"
    break
  fi
  sleep 1
done

# Lance Streamlit au premier plan
# Streamlit appelle l'API sur 127.0.0.1 (pas api:8000)
export API_URL=http://127.0.0.1:8000
streamlit run app/streamlit_app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false

# Cleanup si Streamlit s'arrête
kill $API_PID 2>/dev/null || true