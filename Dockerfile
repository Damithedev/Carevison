FROM python:3.12-slim

WORKDIR /vision-worker

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY vision-worker/ .

CMD ["python", "main.py"]