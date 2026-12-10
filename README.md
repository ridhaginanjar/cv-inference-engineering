# Computer Vision Inference Backend

This repository explores serving a pretrained computer vision model through a
FastAPI API, following an initial exploration in Google Colab. A frontend can
upload images and display the top 5 ImageNet predictions.

The serving application uses **LiteRT (`ai-edge-litert`)** for model execution
and **NumPy** for preprocessing, softmax, and top-5 selection. It does not require
the full TensorFlow package.

## Model and Runtime

- Model: MobileNetV4 convolution medium
- Format: TensorFlow Lite (`.tflite`), float32
- Task: ImageNet classification with 1,000 output classes
- Input: one RGB image, resized to `256 × 256`, represented as `float32`
- Runtime: LiteRT interpreter, initialized once per application worker
- Artifacts: downloaded from Cloudflare R2 and cached locally in `model/`

## Repository Structure

```text
.
├── app/
│   ├── main.py              # Routes, CORS, and application lifespan
│   └── src/
│       ├── __init__.py
│       ├── helper.py        # Interpreter setup, preprocessing, and prediction
│       └── load_model.py    # R2 client and artifact download
├── model/                  # Local runtime artifacts; excluded from Docker builds
│   ├── imagenet_classes.txt
│   └── mobilenetv4_conv_medium.e500_r256_in1k_float32.tflite
├── notebook/
│   └── CV_inference_lab_MobileNetV4.ipynb
├── .env.example
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.12 to match the Docker image. Run commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

If artifacts are not already cached locally, configure `.env`:

```dotenv
R2_ACCOUNT_ID=your-account-id
R2_ACCESS_KEY_ID=your-access-key-id
R2_SECRET_ACCESS_KEY=your-secret-access-key
```

The client uses the S3-compatible endpoint
`https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com`. Credentials need permission to
list the configured prefix and read its objects.

The bucket and object prefix are both **`mobile-net-v4`**, defined in
`app/src/load_model.py`. Although `.env.example` includes `R2_BUCKET_NAME`, the
current code does not read it. Changing that variable alone will not change the
bucket.

The prefix must contain the two artifact filenames shown above. Downloaded
objects are saved in `model/` using their filenames, without their R2 directory
prefixes. Alternatively, place both files directly in `model/` before startup;
the application will then skip R2 access.

## Running the API

Development, with automatic reload:

```bash
fastapi dev app/main.py
```

Production-style startup, matching the Docker command:

```bash
fastapi run app/main.py --host 0.0.0.0 --port 8000
```

- API: `http://127.0.0.1:8000`
- Interactive documentation: `http://127.0.0.1:8000/docs`

## Startup and Model Lifecycle

The FastAPI lifespan handler performs these steps before accepting requests:

1. Check whether both the model and label files exist in `model/`.
2. If either is missing, download the objects under the configured R2 prefix.
3. Create the LiteRT interpreter and allocate its tensors.
4. Store the interpreter in `app.state.model` and set
   `app.state.model_status` to `"Ready"`.
5. Complete startup and begin serving requests.

Requests reuse the interpreter. Shutdown clears the model reference in application
state and changes its status to `"Stopped"`.

The interpreter is created once **per worker process** and recreated on server
restart or development reload. Cached files can be reused while `model/` persists.
The cache checks file existence, without checking remote versions or checksums.
If either file is missing, the current downloader downloads every non-directory
object under the prefix, including files already cached.

If downloading or interpreter initialization fails, startup fails. Readiness
currently confirms interpreter creation and tensor allocation; it does not run a
warm-up prediction or validate label contents. Labels are read on each prediction.

## API Endpoints

### `GET /`

Returns a basic service response:

```json
{"status": "Service is up!"}
```

### `GET /health/ready`

Returns HTTP `200` when the stored status is `"Ready"` and the interpreter is not
`None`:

```json
{"status": "Ready"}
```

If the state check fails, the endpoint returns HTTP `503` with the current status
nested under `detail`. For example, for a `"Stopped"` state:

```json
{"detail": {"status": "Stopped"}}
```

This endpoint does not execute inference. There is currently no separate
`/health/live` endpoint.

### `POST /api/predict`

Upload an image using `multipart/form-data`, with the field name `file`.

Example response (actual predictions depend on the image):

```json
[
  "tabby:42.15",
  "tiger cat:21.80",
  "Egyptian cat:10.44",
  "lynx:4.27",
  "Siamese cat:3.91"
]
```

Each item is a string in the format `class_name:probability_percentage`, with two
digits after the decimal point.

```bash
curl --fail-with-body http://127.0.0.1:8000/health/ready

curl -X POST http://127.0.0.1:8000/api/predict -H "accept: application/json" -F "file=@/path/to/image.jpg"
```

## Frontend Readiness Polling

Show a loading screen until `/health/ready` returns HTTP `200` with
`{"status": "Ready"}`.

Initialization runs **before startup completes**. During download and model
loading, the API does not serve a JSON `"loading"` response. Polling can instead
encounter connection errors, timeouts, or upstream proxy errors.

The frontend should:

1. Keep the loading screen visible while readiness is unavailable or non-ready.
2. Retry with a delay and a timeout for each request.
3. Display the main page only after a successful readiness response.
4. Offer an error/retry state after a bounded waiting period, since startup failure
   can otherwise leave the loading screen visible indefinitely.

CORS currently permits:

- `http://localhost:5000`
- `http://127.0.0.1:5000`
- `https://rginanjar.dev`

Update `origins` in `app/main.py` if the frontend uses another origin.

## Inference Flow

The prediction pipeline in `app/src/helper.py`:

1. Convert the uploaded image to RGB.
2. Resize to `256 × 256` using bicubic interpolation.
3. Convert to a `float32` NumPy array and add a batch dimension.
4. Normalize with `(pixel / 255 - mean) / std`, using
   `mean = [0.485, 0.456, 0.406]` and `std = [0.229, 0.224, 0.225]`.
5. Set the input tensor and invoke the shared LiteRT interpreter.
6. Apply numerically stable softmax to output logits using NumPy.
7. Select the five highest probabilities and map their indices to ImageNet labels.
8. Format percentages to two decimal places.

Inference is synchronous inside an async endpoint, so it blocks the worker's
event loop and can delay health responses. If prediction is moved to a thread
pool, access to the shared interpreter needs synchronization or an interpreter
pool.

## Docker

The image uses `python:3.12-slim` and runs as the non-root user `appuser` (UID
`10001`). Requirements are installed before source code is copied so source-only
changes can reuse the dependency layer. Pip's download cache is not retained.

```bash
docker build -t cv-inference-backend .
docker volume create cv-inference-models
docker run --rm --name cv-inference-backend -p 8000:8000 --env-file .env -v cv-inference-models:/app/model cv-inference-backend
```

The named volume keeps downloaded artifacts across container replacement. Without
a persistent volume, restarting the same container retains files, but removing
and recreating it loses the cache. For a bind mount, ensure `/app/model` is writable
by UID `10001`.

The `.dockerignore` excludes `.venv`, `.env`, `model/`, and `notebook/`. Artifacts
are downloaded at startup or supplied through the mounted directory rather than
bundled into the image. R2 credentials are supplied at runtime.

The Dockerfile does not define a `HEALTHCHECK`. Configure a deployment probe
against `/health/ready` if needed, allowing time for initial download and model
initialization.
