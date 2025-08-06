import sys
import os
import textwrap
import shutil

# Añade el directorio 'src' al path de Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cifi.rag_pipeline import FinalRAGPipeline
from src.cifi.config import settings

def print_wrapped(text, width=100):
    """Función auxiliar para imprimir texto con saltos de línea."""
    print(textwrap.fill(text, width=width))

def test_final_solution():
    """
    Prueba la solución final con retrieval híbrido.
    """
    print("--- PRUEBA RAG SOLUCIÓN FINAL ---")
    
    rag_system = FinalRAGPipeline()
    
    # Gestión de la Base de Datos
    persist_dir = settings.CHROMA_PERSIST_DIR + "_final"
    rebuild_db = False
    
    if not os.path.exists(persist_dir):
        print("\nNo se encontró la base de datos final. Creándola...")
        rebuild_db = True
    else:
        response = input("\n¿Deseas reconstruir la base de datos final? (y/N): ").lower()
        if response == 'y':
            print("Eliminando base de datos anterior...")
            shutil.rmtree(persist_dir)
            rebuild_db = True
        else:
            print("Cargando base de datos existente...")
    
    if rebuild_db:
        rag_system.setup_vector_database()
    
    rag_system.setup_rag_chain()
    
    # Análisis de cobertura
    analysis = rag_system.analyze_document_coverage()
    print(f"\n📊 ANÁLISIS:")
    print(f"Total de chunks: {analysis['total_chunks']}")
    
    # Preguntas problemáticas específicas
    problematic_questions = [
        "¿Cuál es el objeto específico del contrato?",
        "¿Quién es el representante legal del BANCO?",
        "¿Cuál es el valor del contrato?",
        "¿Cuáles son las condiciones de pago?"
    ]
    
    print("\n" + "="*80)
    print("PROBANDO BÚSQUEDA DE TEXTO")
    print("="*80)
    
    # Primero, probamos la búsqueda de texto
    for question in problematic_questions:
        rag_system.test_text_search(question)
        print("-" * 60)
    
    print("\n" + "="*80)
    print("PROBANDO RESPUESTAS FINALES")
    print("="*80)
    
    # Luego, probamos las respuestas completas
    for i, question in enumerate(problematic_questions, 1):
        result = rag_system.ask(question)
        answer = result["answer"]
        context_docs = result["context_docs"]
        total_found = result["total_docs_found"]
        
        print(f"\n{'='*50} PRUEBA {i} {'='*50}")
        print(f"PREGUNTA: {question}")
        print("-" * 110)
        
        print("RESPUESTA GENERADA:")
        print_wrapped(answer)
        print("-" * 110)
        
        print(f"CONTEXTO RECUPERADO ({len(context_docs)} chunks mostrados de {total_found} encontrados):")
        for j, doc in enumerate(context_docs):
            source_file = doc.metadata.get('file_name', 'N/A')
            page_num = doc.metadata.get('page_number', 'N/A')
            print(f"--- Chunk {j+1}: {source_file} (Página {page_num}) ---")
        
        print("="*112)
        
        if i < len(problematic_questions):
            input("\nPresiona Enter para continuar...")

def quick_test_object():
    """
    Prueba rápida específica para el objeto del contrato.
    """
    print("--- PRUEBA RÁPIDA: OBJETO DEL CONTRATO ---")
    
    rag_system = FinalRAGPipeline()
    
    persist_dir = settings.CHROMA_PERSIST_DIR + "_final"
    if not os.path.exists(persist_dir):
        print("Base de datos no encontrada. Ejecuta test_final_solution() primero.")
        return
    
    rag_system.setup_rag_chain()
    
    # Buscar chunks que contengan "OBJETO"
    print("\n🔍 BUSCANDO CHUNKS CON 'OBJETO':")
    
    for i, chunk in enumerate(rag_system.all_chunks):
        if 'OBJETO' in chunk.page_content.upper():
            page = chunk.metadata.get('page_number', 'N/A')
            print(f"\n--- Chunk {i+1} (Página {page}) ---")
            print(chunk.page_content[:300] + "..." if len(chunk.page_content) > 300 else chunk.page_content)
            print("-" * 50)
    
    # Probar búsqueda de texto específica
    print("\n🔎 PRUEBA DE BÚSQUEDA DE TEXTO:")
    rag_system.test_text_search("¿Cuál es el objeto del contrato?")
    
    # Probar respuesta completa
    print("\n📝 RESPUESTA COMPLETA:")
    result = rag_system.ask("¿Cuál es el objeto específico del contrato?")
    print(f"Respuesta: {result['answer']}")

def debug_chunks():
    """
    Revisa todos los chunks para entender qué está pasando.
    """
    print("--- DEBUG: TODOS LOS CHUNKS ---")
    
    rag_system = FinalRAGPipeline()
    
    persist_dir = settings.CHROMA_PERSIST_DIR + "_final"
    if not os.path.exists(persist_dir):
        print("Base de datos no encontrada.")
        return
    
    rag_system.setup_rag_chain()
    
    print(f"\nTotal de chunks: {len(rag_system.all_chunks)}")
    
    # Mostrar primeros 10 chunks
    for i, chunk in enumerate(rag_system.all_chunks[:10]):
        page = chunk.metadata.get('page_number', 'N/A')
        content_preview = chunk.page_content[:150].replace('\n', ' ')
        
        print(f"\nChunk {i+1} (Página {page}):")
        print(f"Preview: {content_preview}...")
        
        # Marcar si contiene palabras clave
        keywords_found = []
        content_upper = chunk.page_content.upper()
        if 'OBJETO' in content_upper:
            keywords_found.append('OBJETO')
        if 'VALOR' in content_upper:
            keywords_found.append('VALOR')
        if 'REPRESENTANTE' in content_upper:
            keywords_found.append('REPRESENTANTE')
        
        if keywords_found:
            print(f"🔑 Keywords: {keywords_found}")
        
        print("-" * 60)

if __name__ == "__main__":
    print("\n🔧 OPCIONES DE PRUEBA RAG FINAL:")
    print("(1) Prueba completa de la solución final")
    print("(2) Prueba rápida del objeto del contrato")
    print("(3) Debug de todos los chunks")
    
    choice = input("\n¿Qué quieres probar? (1/2/3): ")
    
    if choice == '1':
        test_final_solution()
    elif choice == '2':
        quick_test_object()
    elif choice == '3':
        debug_chunks()
    else:
        test_final_solution()