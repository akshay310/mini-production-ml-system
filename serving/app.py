import logging
import time
import uuid

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from fastapi.responses import JSONResponse

from serving.schemas import (
    CustomerInput,
    PredictionResponse,
    HealthResponse
)

from serving.predictor import ChurnPredictor

from src.config import RESULTS_DIR


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("churn_api")

file_handler = logging.FileHandler(
    RESULTS_DIR / "api_execution.log",
    encoding="utf-8"
)

file_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )
)

logger.addHandler(file_handler)

predictor = ChurnPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Customer Churn API")

    try:

        predictor.load_model()

        logger.info("Production model ready")

    except Exception:

        logger.exception(
            "Failed to load production model"
        )

    yield

    logger.info("Customer Churn API stopped")


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production-style ML inference service "
        "for telecom customer churn prediction."
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def log_requests(
    request: Request,
    call_next
):

    request_id = str(uuid.uuid4())

    start = time.perf_counter()

    try:

        response = await call_next(request)

    except Exception:

        logger.exception(
            "Unhandled request failure | "
            "request_id=%s",
            request_id
        )

        response = JSONResponse(
            status_code=500,
            content={
                "detail": "Internal service error"
            }
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    response.headers["X-Request-ID"] = request_id

    response.headers["X-Process-Time-MS"] = (
        f"{latency_ms:.4f}"
    )

    logger.info(
        "request_id=%s | method=%s | path=%s | "
        "status=%s | latency_ms=%.4f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms
    )

    return response


@app.get("/")
def root():

    return {
        "service": "Customer Churn Prediction API",
        "version": "1.0.0",
        "documentation": "/docs",
        "health_endpoint": "/health",
        "prediction_endpoint": "/predict"
    }


@app.get(
    "/health",
    response_model=HealthResponse
)
def health():

    if not predictor.is_loaded:

        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "model_loaded": False,
                "model_name": None,
                "model_version": None
            }
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": predictor.model_name,
        "model_version": predictor.model_version
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(customer: CustomerInput):

    if not predictor.is_loaded:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable"
        )

    try:

        result = predictor.predict(
            customer.model_dump()
        )

        logger.info(
            "Prediction completed | "
            "model_version=%s | "
            "predicted_class=%s | "
            "missing_feature_count=%s | "
            "unknown_category_count=%s | "
            "inference_latency_ms=%.4f",
            result["model_version"],
            result["predicted_class"],
            len(result["missing_features"]),
            len(result["unknown_categories"]),
            result["inference_latency_ms"]
        )

        return result

    except ValueError as error:

        logger.warning(
            "Input processing rejected: %s",
            str(error)
        )

        raise HTTPException(
            status_code=422,
            detail="Invalid predictive features"
        ) from error

    except Exception as error:

        logger.exception("Model inference failed")

        raise HTTPException(
            status_code=503,
            detail=(
                "Prediction temporarily unavailable. "
                "Please retry later."
            )
        ) from error
