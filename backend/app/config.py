from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DASHSCOPE_API_KEY: str
    ALIBABA_VISION_MODEL: str = "qwen-vl-max"
    ALIBABA_CHAT_MODEL: str = "qwen-plus"

    class Config:
        env_file = ".env"


settings = Settings()
