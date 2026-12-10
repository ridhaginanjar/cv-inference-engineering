from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from src import predict_in_tfl, load_model, TFLITE_PATH, IMAGENET_CLASS_PATH, connecting_to_client, get_blob

import io

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        if not (
            TFLITE_PATH.is_file()
            and IMAGENET_CLASS_PATH.is_file()
        ):
            r2 = connecting_to_client()
            get_blob(r2)

        model = load_model(TFLITE_PATH)
        app.state.model = model
        app.state.model_status = "Ready"

        yield
    finally:
        app.state.model = None
        app.state.model_status = "Stopped"

app = FastAPI(lifespan=lifespan)
origins = [
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "https://rginanjar.dev"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health/ready")
async def readiness():
    if app.state.model_status != "Ready" or app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": app.state.model_status
            }
        )
    
    return {"status": "Ready"}

@app.get("/")
def root():
    return {"status":"Service is up!"}

@app.post("/api/predict")
async def upload_images(file: UploadFile = File(...)):
    file_bytes = await file.read()

    image = Image.open(io.BytesIO(file_bytes))

    model_interpreter = app.state.model
    response_in_json = predict_in_tfl(image, model_interpreter)

    return response_in_json