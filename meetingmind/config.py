import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIMENSION = 1024

@dataclass(frozen=True)
class Settings:
    database_url: str
    ollama_url: str
    chat_model: str
    embed_model: str
    top_k: int

    @classmethod
    def load(cls):
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env')
        return cls(
            os.getenv('DATABASE_URL', 'postgresql://meetingmind:meetingmind_local_dev@127.0.0.1:5438/meetingmind'),
            os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/'),
            os.getenv('CHAT_MODEL', 'qwen3:4b'),
            os.getenv('EMBED_MODEL', 'bge-m3'),
            max(1, min(12, int(os.getenv('TOP_K', '6')))),
        )
