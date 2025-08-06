import sys
import os
import shutil

# Añade el directorio 'src' al path de Python para poder importar 'cifi'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cifi.rag_pipeline import RAGPipeline
from src.cifi.config import settings

def main():
    """
    Script para generar archivos de análisis de chunks y documentos raw.
    """
    print("--- ANÁLISIS DE CHUNKS Y DOCUMENTOS RAW ---")
    
    # Limpiar archivos de análisis anteriores si existen
    analysis_files = [
        os.path.join("src", "cifi", "raw_documents_analysis.txt"),
        os.path.join("src", "cifi", "chunks_analysis.txt")
    ]
    
    for file_path in analysis_files:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"Archivo anterior eliminado: {file_path}")
    
    # Forzar recreación de la base de datos eliminando la carpeta existente
    if os.path.exists(settings.CHROMA_PERSIST_DIR):
        shutil.rmtree(settings.CHROMA_PERSIST_DIR)
        print(f"Base de datos anterior eliminada: {settings.CHROMA_PERSIST_DIR}")
    
    rag_system = RAGPipeline()
    
    print("\nCreando nueva base de datos vectorial con análisis de chunks...")
    rag_system.setup_vector_database()
    
    print("\nConfigurando cadena RAG...")
    rag_system.setup_rag_chain()
    
    # Probar una pregunta específica sobre el representante legal
    test_question = "¿Quién es el representante legal del banco?"
    print(f"\nProbando pregunta: {test_question}")
    
    result = rag_system.ask(test_question)
    answer = result["answer"]
    context_docs = result["context_docs"]
    
    print("\n" + "="*80)
    print("RESPUESTA GENERADA:")
    print(answer)
    print("-"*80)
    print(f"CONTEXTO RECUPERADO ({len(context_docs)} chunks):")
    for i, doc in enumerate(context_docs):
        source_file = os.path.basename(doc.metadata.get('source', 'N/A'))
        page_num = doc.metadata.get('page', 'N/A')
        print(f"\n--- Chunk {i+1} (Fuente: {source_file}, Página: {page_num}) ---")
        print(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
    
    print("\n" + "="*80)
    print("ARCHIVOS DE ANÁLISIS GENERADOS:")
    for file_path in analysis_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} (no encontrado)")
    
    print("\nRevisa los archivos de análisis para entender cómo se están procesando los documentos.")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
        print("Carpeta 'data' creada. Por favor, añade tus documentos de prueba allí.")
    main() 