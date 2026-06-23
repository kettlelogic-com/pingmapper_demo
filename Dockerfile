FROM python:3.12-slim
WORKDIR /app
COPY server/requirements.txt server/requirements.txt
RUN pip install --no-cache-dir -r server/requirements.txt
COPY pingmapper_confidence/ pingmapper_confidence/
COPY server/ server/
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz').status==200 else 1)"
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8080"]
