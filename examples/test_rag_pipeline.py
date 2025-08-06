import sys
import os
import textwrap
import shutil

# Añade el directorio 'src' al path de Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cifi.rag_pipeline import ImprovedScalableRAG
from src.cifi.config import settings

def print_wrapped(text, width=100):
    """Función auxiliar para imprimir texto con saltos de línea."""
    print(textwrap.fill(text, width=width))

def setup_improved_system():
    """
    Configura el sistema RAG mejorado.
    """
    print("=== CONFIGURACIÓN DEL SISTEMA RAG MEJORADO ===")
    
    rag_system = ImprovedScalableRAG()
    
    persist_dir = settings.CHROMA_PERSIST_DIR + "_improved"
    rebuild_db = False
    
    if not os.path.exists(persist_dir):
        print("\nNo se encontró la base de datos mejorada. Creándola...")
        rebuild_db = True
    else:
        response = input("\n¿Deseas reconstruir la base de datos mejorada? (y/N): ").lower()
        if response == 'y':
            print("Eliminando base de datos anterior...")
            shutil.rmtree(persist_dir)
            rebuild_db = True
        else:
            print("Cargando base de datos existente...")
    
    if rebuild_db:
        rag_system.setup_vector_database()
    
    rag_system.setup_rag_chain()
    
    # Mostrar estadísticas
    stats = rag_system.get_document_stats()
    print(f"\n📊 ESTADÍSTICAS DEL SISTEMA MEJORADO:")
    print(f"Total de chunks: {stats.get('total_chunks', 'N/A')}")
    print(f"Total de archivos: {stats.get('total_files', 'N/A')}")
    print(f"Distribución de chunks: {stats.get('chunk_size_distribution', {})}")
    print(f"Reranker disponible: {'✅' if stats.get('reranker_available') else '❌'}")
    
    if 'files_processed' in stats:
        print(f"\nArchivos procesados:")
        for file_name, count in stats['files_processed'].items():
            print(f"  - {file_name}: {count} chunks")
    
    return rag_system

def test_critical_questions():
    """
    Prueba las preguntas que antes fallaban.
    """
    print("\n=== PRUEBA DE PREGUNTAS CRÍTICAS ===")
    
    rag_system = setup_improved_system()
    
    # Preguntas que antes tenían problemas
    critical_questions = [
        {
            "question": "¿Cuál es el valor del contrato con el Banco Agrario?",
            "expected": "140 millones de pesos",
            "category": "Valor Banco Agrario (PROBLEMÁTICA)"
        },
        {
            "question": "¿Cuál es el objeto específico del contrato del Banco Agrario?",
            "expected": "acompañamiento técnico",
            "category": "Objeto Banco Agrario (PROBLEMÁTICA)"
        },
        {
            "question": "¿Quién es el representante legal del Banco Agrario?",
            "expected": "LUIS IGNACIO SUÁREZ SANTAMARÍA",
            "category": "Representante Banco Agrario (FUNCIONABA)"
        },
        {
            "question": "¿Cuál es el valor del contrato con el Servicio Geológico?",
            "expected": "2.885.417.076",
            "category": "Valor Servicio Geológico (FUNCIONABA)"
        },
        {
            "question": "¿Quién es el representante legal del Servicio Geológico?",
            "expected": "OSCAR ELADIO PAREDES ZAPATA",
            "category": "Representante Servicio Geológico (FUNCIONABA)"
        }
    ]
    
    print(f"\n🧪 Ejecutando {len(critical_questions)} preguntas críticas...")
    
    results = []
    for i, test_case in enumerate(critical_questions, 1):
        question = test_case["question"]
        category = test_case["category"]
        expected = test_case["expected"]
        
        print(f"\n{'='*50} PRUEBA {i} - {category} {'='*50}")
        print(f"PREGUNTA: {question}")
        print(f"ESPERADO: {expected}")
        print("-" * 110)
        
        # Ejecutar consulta
        result = rag_system.ask(question)
        answer = result["answer"]
        context_docs = result["context_docs"]
        total_found = result["total_docs_found"]
        reranker_used = result["reranker_used"]
        
        print("RESPUESTA:")
        print_wrapped(answer)
        print("-" * 110)
        
        # Verificar si la respuesta contiene información esperada
        answer_lower = answer.lower()
        expected_lower = expected.lower()
        contains_expected = expected_lower in answer_lower
        
        print(f"✅ CONTIENE INFO ESPERADA: {'SÍ' if contains_expected else 'NO'}")
        
        # Mostrar fuentes
        print(f"FUENTES ({len(context_docs)} chunks de {total_found} encontrados):")
        files_used = set()
        for j, doc in enumerate(context_docs):
            file_name = doc.metadata.get('file_name', 'N/A')
            page_num = doc.metadata.get('page_number', 'N/A')
            chunk_size = doc.metadata.get('chunk_size', 'N/A')
            files_used.add(file_name)
            print(f"  {j+1}. {file_name} (p.{page_num}, {chunk_size})")
        
        print(f"Archivos utilizados: {', '.join(files_used)}")
        print(f"Reranker usado: {'✅' if reranker_used else '❌'}")
        
        #