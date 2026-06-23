"""FastAPI wrapper for the PINGMapper confidence demo (thin; logic lives in engine.py)."""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse, JSONResponse

from .engine import template_csv, analyze_csv, MAX_BYTES

app = FastAPI(title="PINGMapper Confidence Demo API", docs_url="/docs")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/template.csv")
def template():
    return PlainTextResponse(
        template_csv(), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pingmapper_template.csv"},
    )


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"file too large (> {MAX_BYTES // 1_000_000} MB)")
    try:
        return JSONResponse(analyze_csv(raw.decode("utf-8", errors="replace")))
    except ValueError as e:
        raise HTTPException(400, str(e))
