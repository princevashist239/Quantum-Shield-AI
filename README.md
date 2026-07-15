To run Frontend
cd frontend
python -m http.server 5500
http://localhost:5500/
To run Backend
python -m uvicorn backend.main:app --reload --reload-dir backend
