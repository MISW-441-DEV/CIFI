import os
from dotenv import load_dotenv

# --- Carga de variables de entorno ---
try:
    dotenv_path = os.path.join(os.path.dirname(__file__), '..', '..', '.env')
    if os.path.exists(dotenv_path):
        load_dotenv(dotenv_path=dotenv_path)
    else:
        print("Warning: .env file not found at the expected location.")
except NameError:
    if os.path.exists(".env"):
        load_dotenv()

class Settings:
    """
    Configuración optimizada para el sistema RAG mejorado.
    """
    # --- Configuración del Modelo de Lenguaje ---
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    EMBEDDING_MODEL: str = "models/embedding-001"
    GENERATION_MODEL: str = "gemini-2.5-flash"
    
    # --- Configuración de la Base de Datos Vectorial ---
    CHROMA_PERSIST_DIR: str = "chroma_db_improved"  # Nuevo directorio para la versión mejorada
    CHROMA_COLLECTION_NAME: str = "cifi_documents_v2"
    
    # --- Configuración del Procesamiento de Documentos ---
    DATA_PATH: str = "data"
    
    # Parámetros optimizados para mejor retrieval
    CHUNK_SIZE: int = 1200  # Tamaño medio optimizado
    CHUNK_OVERLAP: int = 200  # Overlap moderado
    
    # Configuración de retrieval simplificado
    RETRIEVER_K: int = 6  # Número de chunks a recuperar
    
    # Separadores específicos para documentos contractuales
    CONTRACT_SEPARATORS: list = [
        "\nCLÁUSULA",
        "\nARTÍCULO", 
        "\nPARÁGRAFO",
        "\nVIGÉSIMA",
        "\nDÉCIMA",
        "\nPRIMERA",
        "\nSEGUNDA",
        "\nTERCERA",
        "\nCUARTA",
        "\nQUINTA",
        "\n\n",
        "\n",
        ".",
        " "
    ]

# --- Instancia Única ---
settings = Settings()

# --- Validación de la API Key ---
if not settings.GOOGLE_API_KEY:
    raise ValueError("La variable de entorno GOOGLE_API_KEY no está configurada o el archivo .env no se encontró.")