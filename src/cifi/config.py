import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

class Settings:
    """
    Configuración centralizada para el sistema RAG mejorado.
    
    Esta clase maneja todas las configuraciones necesarias para el sistema,
    incluyendo claves de API, rutas de archivos, y parámetros del modelo.
    """
    
    # === CONFIGURACIÓN DE API ===
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY no encontrada. "
            "Por favor crea un archivo .env con tu clave de API de Google."
        )
    
    # === MODELOS ===
    EMBEDDING_MODEL = "models/embedding-001"
    GENERATION_MODEL = "gemini-2.5-flash"
    
    # === RUTAS DE ARCHIVOS ===
    # Directorio base del proyecto
    BASE_DIR = Path(__file__).parent.parent.parent
    
    # Directorio donde están los documentos a procesar
    DATA_PATH = str(BASE_DIR / "data")
    
    # Directorio donde se almacenan las bases de datos vectoriales
    CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
    
    # === CONFIGURACIÓN DE CHROMADB ===
    CHROMA_COLLECTION_NAME = "rag_documents"
    
    # === PARÁMETROS DE CHUNKING ===
    # Tamaño de chunks pequeños (para información específica)
    SMALL_CHUNK_SIZE = 600
    SMALL_CHUNK_OVERLAP = 100
    
    # Tamaño de chunks medianos (para contexto general)
    MEDIUM_CHUNK_SIZE = 1200
    MEDIUM_CHUNK_OVERLAP = 200
    
    # === PARÁMETROS DE RETRIEVAL ===
    # Número de documentos a recuperar inicialmente
    INITIAL_RETRIEVAL_K = 10
    
    # Número de documentos después del reranking
    RERANKING_TOP_K = 8
    
    # === CONFIGURACIÓN DEL RERANKER ===
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # === PARÁMETROS DEL MODELO GENERATIVO ===
    GENERATION_TEMPERATURE = 0.1
    MAX_OUTPUT_TOKENS = 1024
    
    # === LOGGING ===
    LOG_LEVEL = "INFO"
    
    # === CONFIGURACIÓN DE PRUEBAS ===
    TEST_TIMEOUT = 30  # segundos
    MAX_RETRY_ATTEMPTS = 3
    
    @classmethod
    def validate_paths(cls):
        """
        Valida que las rutas necesarias existan o las crea.
        """
        # Crear directorio de datos si no existe
        data_path = Path(cls.DATA_PATH)
        if not data_path.exists():
            print(f"⚠️  Directorio de datos no encontrado: {cls.DATA_PATH}")
            print("   Creando directorio...")
            data_path.mkdir(parents=True, exist_ok=True)
            print(f"   📁 Directorio creado: {cls.DATA_PATH}")
            print("   📝 Por favor, coloca tus archivos PDF en este directorio")
        
        # Verificar archivos en el directorio de datos
        pdf_files = list(data_path.glob("*.pdf"))
        if not pdf_files:
            print(f"⚠️  No se encontraron archivos PDF en: {cls.DATA_PATH}")
            print("   📝 Asegúrate de colocar los siguientes archivos:")
            print("      • Contrato N° 12000216 firmadoBAC.pdf")
            print("      • Contrato Servicio Geológico Colombiano.pdf")
        else:
            print(f"✅ Encontrados {len(pdf_files)} archivos PDF:")
            for pdf_file in pdf_files:
                print(f"   • {pdf_file.name}")
        
        # Crear directorio de ChromaDB si no existe
        chroma_path = Path(cls.CHROMA_PERSIST_DIR)
        chroma_path.mkdir(parents=True, exist_ok=True)
        
        return len(pdf_files) > 0
    
    @classmethod
    def get_expected_files(cls):
        """
        Retorna la lista de archivos esperados para las pruebas.
        """
        return [
            "Contrato N° 12000216 firmadoBAC.pdf",
            "Contrato Servicio Geológico Colombiano.pdf"
        ]
    
    @classmethod
    def check_environment(cls):
        """
        Verifica que el entorno esté correctamente configurado.
        """
        issues = []
        
        # Verificar clave de API
        if not cls.GOOGLE_API_KEY:
            issues.append("❌ GOOGLE_API_KEY no configurada en archivo .env")
        else:
            print("✅ GOOGLE_API_KEY configurada correctamente")
        
        # Verificar rutas
        if not cls.validate_paths():
            issues.append("⚠️  No se encontraron archivos PDF en el directorio de datos")
        
        # Verificar dependencias (esto se puede expandir)
        try:
            import langchain_google_genai
            import langchain_chroma
            import sentence_transformers
            print("✅ Dependencias principales instaladas")
        except ImportError as e:
            issues.append(f"❌ Dependencia faltante: {e}")
        
        if issues:
            print("\n🔧 PROBLEMAS ENCONTRADOS:")
            for issue in issues:
                print(f"   {issue}")
            return False
        else:
            print("\n🎉 Entorno configurado correctamente")
            return True
    
    @classmethod
    def create_sample_env_file(cls):
        """
        Crea un archivo .env de ejemplo si no existe.
        """
        env_path = cls.BASE_DIR / ".env"
        
        if not env_path.exists():
            sample_content = """# Configuración para el sistema RAG mejorado
# Reemplaza 'tu_clave_aqui' con tu clave real de Google AI

GOOGLE_API_KEY=tu_clave_aqui

# Configuración opcional adicional
# LOG_LEVEL=INFO
# MAX_RETRIEVAL_DOCS=10
"""
            with open(env_path, 'w', encoding='utf-8') as f:
                f.write(sample_content)
            
            print(f"📝 Archivo .env de ejemplo creado en: {env_path}")
            print("   Por favor, edita este archivo con tu clave de API de Google")
            return False
        
        return True
    
    @classmethod
    def print_configuration(cls):
        """
        Imprime la configuración actual del sistema.
        """
        print("\n📋 CONFIGURACIÓN ACTUAL DEL SISTEMA:")
        print("="*50)
        
        # Información básica
        print(f"📁 Directorio base: {cls.BASE_DIR}")
        print(f"📄 Directorio de datos: {cls.DATA_PATH}")
        print(f"🗄️  Base de datos: {cls.CHROMA_PERSIST_DIR}")
        
        # Modelos
        print(f"\n🤖 MODELOS:")
        print(f"   • Embeddings: {cls.EMBEDDING_MODEL}")
        print(f"   • Generación: {cls.GENERATION_MODEL}")
        print(f"   • Reranker: {cls.RERANKER_MODEL}")
        
        # Parámetros de chunking
        print(f"\n✂️  CHUNKING:")
        print(f"   • Chunks pequeños: {cls.SMALL_CHUNK_SIZE} chars (overlap: {cls.SMALL_CHUNK_OVERLAP})")
        print(f"   • Chunks medianos: {cls.MEDIUM_CHUNK_SIZE} chars (overlap: {cls.MEDIUM_CHUNK_OVERLAP})")
        
        # Parámetros de retrieval
        print(f"\n🔍 RETRIEVAL:")
        print(f"   • Documentos iniciales: {cls.INITIAL_RETRIEVAL_K}")
        print(f"   • Después de reranking: {cls.RERANKING_TOP_K}")
        
        # Estado de la API
        api_status = "✅ Configurada" if cls.GOOGLE_API_KEY else "❌ No configurada"
        print(f"\n🔑 API de Google: {api_status}")
        
        print("="*50)

# Crear instancia global de configuración
settings = Settings()

# Función de utilidad para verificar configuración al importar
def verify_setup():
    """
    Verifica la configuración cuando se importa el módulo.
    """
    if not settings.GOOGLE_API_KEY:
        print("⚠️  ADVERTENCIA: GOOGLE_API_KEY no configurada")
        if not settings.create_sample_env_file():
            print("   📝 Se creó un archivo .env de ejemplo")
            print("   🔧 Por favor, configura tu clave de API y reinicia")
            return False
    
    return True

# Verificar configuración al importar (solo en desarrollo)
if __name__ == "__main__":
    # Si se ejecuta directamente, mostrar configuración completa
    print("🔧 VERIFICACIÓN DE CONFIGURACIÓN DEL SISTEMA RAG")
    print("="*60)
    
    settings.print_configuration()
    
    print(f"\n🧪 VERIFICANDO ENTORNO...")
    if settings.check_environment():
        print("\n🎉 ¡Sistema listo para usar!")
    else:
        print("\n🔧 Por favor, corrige los problemas antes de continuar")
        
else:
    # Verificación silenciosa al importar
    verify_setup()