from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "EyeMage API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "API for EyeMage"
    API_PREFIX: str = "/api/v1"
    
    class Config:
        env_file = ".env"

settings = Settings()