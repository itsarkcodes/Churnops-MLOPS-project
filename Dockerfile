FROM python:3.14-slim

WORKDIR /app

#installing the python dependencies
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

#coping application and model 
COPY api/ ./api/
COPY models/best_model.joblib ./models/best_model.joblib

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]