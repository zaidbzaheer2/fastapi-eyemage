from fastapi import FastAPI
from app.core.config import settings
from app.api.routes import api_router
from app.services.vlm_service import VLMService
from app.services.llm_service import LLMService
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    # vlm_service = VLMService()
    # app.state.vlm_service = vlm_service
    # app.state.llm_service = LLMService()
    yield


def create_application() -> FastAPI:
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=settings.DESCRIPTION,
        lifespan=lifespan,
    )

    application.include_router(api_router, prefix=settings.API_PREFIX)

    return application


app = create_application()

origins = [
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # list of allowed origins
    allow_credentials=True,  # allow cookies/auth headers
    allow_methods=["*"],  # allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # allow all headers
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to FastAPI App",
        "version": settings.VERSION,
        "docs": "/docs",
    }
