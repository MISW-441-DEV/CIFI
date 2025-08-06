import sys
import os
import textwrap
import shutil
import time
from typing import List, Dict, Any

# Añade el directorio 'src' al path de Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cifi.rag_pipeline import ImprovedScalableRAG
from src.cifi.config import settings

def print_wrapped(text, width=100):
    """Función auxiliar para imprimir texto con saltos de línea."""
    print(textwrap.fill(text, width=width))

def print_section_header(title: str, char: str = "="):
    """Imprime un encabezado de sección formateado."""
    print(f"\n{char * 80}")
    print(f" {title.upper()} ")
    print(f"{char * 80}")

def setup_system(force_rebuild: bool = False):
    """
    Configura el sistema RAG mejorado.
    
    Args:
        force_rebuild: Si True, fuerza la reconstrucción de la base de datos
    
    Returns:
        ImprovedScalableRAG: Sistema RAG configurado
    """
    print_section_header("CONFIGURACIÓN DEL SISTEMA RAG MEJORADO")
    
    rag_system = ImprovedScalableRAG()
    
    persist_dir = settings.CHROMA_PERSIST_DIR + "_improved"
    rebuild_db = force_rebuild
    
    if not os.path.exists(persist_dir):
        print("\n📁 No se encontró la base de datos. Creándola...")
        rebuild_db = True
    elif not force_rebuild:
        response = input("\n🔄 ¿Deseas reconstruir la base de datos? (y/N): ").lower()
        if response in ['y', 'yes', 'sí', 's']:
            print("🗑️  Eliminando base de datos anterior...")
            shutil.rmtree(persist_dir)
            rebuild_db = True
        else:
            print("📂 Cargando base de datos existente...")
    
    if rebuild_db:
        print("🔨 Construyendo base de datos vectorial...")
        start_time = time.time()
        rag_system.setup_vector_database()
        build_time = time.time() - start_time
        print(f"✅ Base de datos creada en {build_time:.2f} segundos")
    
    print("⚙️  Configurando cadena RAG...")
    rag_system.setup_rag_chain()
    
    # Mostrar estadísticas detalladas
    stats = rag_system.get_document_stats()
    print_section_header("ESTADÍSTICAS DEL SISTEMA", "-")
    print(f"📊 Total de chunks: {stats.get('total_chunks', 'N/A')}")
    print(f"📁 Total de archivos: {stats.get('total_files', 'N/A')}")
    print(f"📄 Tipos de archivo: {stats.get('file_types', {})}")
    print(f"🔀 Reranker disponible: {'✅' if stats.get('reranker_available') else '❌'}")
    
    if 'files_processed' in stats:
        print(f"\n📋 Archivos procesados:")
        for file_name, count in stats['files_processed'].items():
            print(f"   • {file_name}: {count} chunks")
    
    # Verificar que tenemos los documentos esperados
    files_processed = stats.get('files_processed', {})
    expected_files = [
        'Contrato N° 12000216 firmadoBAC.pdf',
        'Contrato Servicio Geológico Colombiano.pdf'
    ]
    
    missing_files = []
    for expected_file in expected_files:
        if not any(expected_file in processed_file for processed_file in files_processed.keys()):
            missing_files.append(expected_file)
    
    if missing_files:
        print(f"\n⚠️  ADVERTENCIA: No se encontraron los siguientes archivos esperados:")
        for file in missing_files:
            print(f"   • {file}")
        print("   Verifica que estos archivos estén en la carpeta 'data'")
    else:
        print(f"\n✅ Todos los documentos esperados fueron procesados correctamente")
    
    return rag_system

def get_comprehensive_test_questions() -> List[Dict[str, Any]]:
    """
    Retorna una lista completa de preguntas de prueba organizadas por categoría.
    
    Returns:
        List[Dict]: Lista de diccionarios con preguntas y metadatos
    """
    return [
        # === BANCO AGRARIO ===
        {
            "question": "¿Cuál es el objeto específico del contrato del Banco Agrario?",
            "category": "Banco Agrario - Objeto",
            "expected_keywords": ["apoyo", "migración", "virtualización", "infraestructura"],
            "difficulty": "medium"
        },
        {
            "question": "¿Quién es el representante legal del Banco Agrario en este contrato?",
            "category": "Banco Agrario - Representante",
            "expected_keywords": ["Luis Ignacio", "Suárez", "representante legal"],
            "difficulty": "easy"
        },
        {
            "question": "¿Cuál es el valor total del contrato con el Banco Agrario?",
            "category": "Banco Agrario - Valor",
            "expected_keywords": ["140", "millones", "ciento cuarenta", "pesos"],
            "difficulty": "medium"
        },
        {
            "question": "¿Cuál es el plazo de ejecución del contrato del Banco Agrario?",
            "category": "Banco Agrario - Plazo",
            "expected_keywords": ["plazo", "meses", "ejecución", "duración"],
            "difficulty": "medium"
        },
        {
            "question": "¿Qué garantías debe presentar el contratista en el contrato del Banco Agrario?",
            "category": "Banco Agrario - Garantías",
            "expected_keywords": ["garantía", "cumplimiento", "calidad", "anticipo"],
            "difficulty": "hard"
        },
        
        # === SERVICIO GEOLÓGICO ===
        {
            "question": "¿Cuál es el objeto del contrato con el Servicio Geológico Colombiano?",
            "category": "Servicio Geológico - Objeto",
            "expected_keywords": ["consultoría", "migración", "infraestructura", "tecnología"],
            "difficulty": "medium"
        },
        {
            "question": "¿Quién es el representante legal del Servicio Geológico Colombiano?",
            "category": "Servicio Geológico - Representante",
            "expected_keywords": ["Oscar Eladio", "Paredes", "representante legal"],
            "difficulty": "easy"
        },
        {
            "question": "¿Cuál es el valor del contrato con el Servicio Geológico Colombiano?",
            "category": "Servicio Geológico - Valor",
            "expected_keywords": ["valor", "millones", "pesos", "monto"],
            "difficulty": "medium"
        },
        {
            "question": "¿Cuál es el plazo de ejecución del contrato con el Servicio Geológico?",
            "category": "Servicio Geológico - Plazo",
            "expected_keywords": ["plazo", "meses", "duración", "tiempo"],
            "difficulty": "medium"
        },
        {
            "question": "¿Qué actividades específicas debe realizar el contratista para el Servicio Geológico?",
            "category": "Servicio Geológico - Actividades",
            "expected_keywords": ["actividades", "servicios", "consultoría", "migración"],
            "difficulty": "hard"
        },
        
        # === PREGUNTAS COMPARATIVAS ===
        {
            "question": "¿Cuáles son los valores de ambos contratos y cuál es la diferencia entre ellos?",
            "category": "Comparativa - Valores",
            "expected_keywords": ["banco agrario", "servicio geológico", "millones", "diferencia"],
            "difficulty": "hard"
        },
        {
            "question": "¿Qué entidades contratantes aparecen en los documentos?",
            "category": "Comparativa - Entidades",
            "expected_keywords": ["banco agrario", "servicio geológico", "universidad de los andes"],
            "difficulty": "easy"
        },
        {
            "question": "¿Cuáles son las diferencias en los objetos contractuales de ambos contratos?",
            "category": "Comparativa - Objetos",
            "expected_keywords": ["migración", "infraestructura", "consultoría", "apoyo"],
            "difficulty": "hard"
        },
        {
            "question": "¿Los plazos de ejecución de ambos contratos son iguales o diferentes?",
            "category": "Comparativa - Plazos",
            "expected_keywords": ["plazo", "meses", "duración", "ambos contratos"],
            "difficulty": "medium"
        },
        
        # === PREGUNTAS DE DESAFÍO ===
        {
            "question": "¿Existen cláusulas de penalidades en alguno de los contratos?",
            "category": "Desafío - Penalidades",
            "expected_keywords": ["penalidades", "multas", "incumplimiento", "sanciones"],
            "difficulty": "very_hard"
        },
        {
            "question": "¿Qué documentos técnicos se deben entregar según los contratos?",
            "category": "Desafío - Entregables",
            "expected_keywords": ["entregables", "documentos", "técnicos", "informes"],
            "difficulty": "very_hard"
        }
    ]

def evaluate_answer_quality(answer: str, expected_keywords: List[str]) -> Dict[str, Any]:
    """
    Evalúa la calidad de una respuesta basada en palabras clave esperadas.
    
    Args:
        answer: Respuesta generada por el sistema
        expected_keywords: Lista de palabras clave esperadas
    
    Returns:
        Dict con métricas de evaluación
    """
    answer_lower = answer.lower()
    
    # Verificar presencia de palabras clave
    keywords_found = []
    for keyword in expected_keywords:
        if keyword.lower() in answer_lower:
            keywords_found.append(keyword)
    
    # Calcular métricas
    keyword_coverage = len(keywords_found) / len(expected_keywords) if expected_keywords else 0
    answer_length = len(answer.split())
    
    # Verificar si la respuesta parece completa
    has_specific_info = any(char.isdigit() for char in answer) or \
                       any(word in answer_lower for word in ['millones', 'pesos', 'meses', 'años'])
    
    # Detectar respuestas vagas
    vague_indicators = ['no se encontró', 'no está disponible', 'no se especifica', 
                       'información no está presente', 'no puedo encontrar']
    is_vague = any(indicator in answer_lower for indicator in vague_indicators)
    
    return {
        'keyword_coverage': keyword_coverage,
        'keywords_found': keywords_found,
        'keywords_missing': [kw for kw in expected_keywords if kw not in keywords_found],
        'answer_length': answer_length,
        'has_specific_info': has_specific_info,
        'is_vague': is_vague,
        'quality_score': keyword_coverage * 0.6 + (0.4 if has_specific_info and not is_vague else 0)
    }

def test_comprehensive_evaluation():
    """
    Ejecuta una evaluación completa del sistema RAG con métricas detalladas.
    """
    print_section_header("EVALUACIÓN COMPLETA DEL SISTEMA RAG")
    
    rag_system = setup_system()
    test_questions = get_comprehensive_test_questions()
    
    print(f"\n🧪 Ejecutando {len(test_questions)} preguntas de evaluación...")
    print("📋 Categorías de prueba:")
    categories = set(q['category'].split(' - ')[0] for q in test_questions)
    for category in sorted(categories):
        count = len([q for q in test_questions if q['category'].startswith(category)])
        print(f"   • {category}: {count} preguntas")
    
    results = []
    category_results = {}
    
    for i, test_case in enumerate(test_questions, 1):
        question = test_case["question"]
        category = test_case["category"]
        expected_keywords = test_case.get("expected_keywords", [])
        difficulty = test_case.get("difficulty", "medium")
        
        print(f"\n{'='*100}")
        print(f"🔍 PRUEBA {i}/{len(test_questions)} - {category}")
        print(f"Dificultad: {difficulty.upper()}")
        print(f"{'='*100}")
        print(f"❓ PREGUNTA: {question}")
        print("-" * 100)
        
        # Ejecutar consulta y medir tiempo
        start_time = time.time()
        try:
            result = rag_system.ask(question)
            response_time = time.time() - start_time
            
            answer = result["answer"]
            context_docs = result["context_docs"]
            total_found = result["total_docs_found"]
            reranker_used = result["reranker_used"]
            
            # Evaluar calidad de la respuesta
            quality_metrics = evaluate_answer_quality(answer, expected_keywords)
            
            print("💬 RESPUESTA:")
            print_wrapped(answer)
            print("-" * 100)
            
            # Analizar fuentes
            files_used = set()
            page_distribution = {}
            for doc in context_docs:
                file_name = doc.metadata.get('file_name', 'N/A')
                page_num = doc.metadata.get('page_number', 'N/A')
                files_used.add(file_name)
                if file_name not in page_distribution:
                    page_distribution[file_name] = []
                if page_num != 'N/A':
                    page_distribution[file_name].append(page_num)
            
            print(f"📚 FUENTES ({len(context_docs)} chunks de {total_found} encontrados):")
            for j, doc in enumerate(context_docs[:5], 1):  # Mostrar solo primeros 5
                file_name = doc.metadata.get('file_name', 'N/A')
                page_num = doc.metadata.get('page_number', 'N/A')
                chunk_size = doc.metadata.get('chunk_size', 'N/A')
                print(f"   {j}. {file_name} (p.{page_num}, {chunk_size})")
            
            if len(context_docs) > 5:
                print(f"   ... y {len(context_docs) - 5} chunks más")
            
            print(f"\n📊 MÉTRICAS:")
            print(f"   • Archivos utilizados: {len(files_used)}")
            print(f"   • Tiempo de respuesta: {response_time:.2f}s")
            print(f"   • Reranker usado: {'✅' if reranker_used else '❌'}")
            print(f"   • Cobertura de palabras clave: {quality_metrics['keyword_coverage']:.1%}")
            print(f"   • Puntuación de calidad: {quality_metrics['quality_score']:.2f}/1.0")
            
            if quality_metrics['keywords_found']:
                print(f"   • Palabras clave encontradas: {', '.join(quality_metrics['keywords_found'])}")
            if quality_metrics['keywords_missing']:
                print(f"   • Palabras clave faltantes: {', '.join(quality_metrics['keywords_missing'])}")
            
            # Determinar éxito de la prueba
            success = quality_metrics['quality_score'] >= 0.5 and not quality_metrics['is_vague']
            status = "✅ EXITOSO" if success else "❌ NECESITA MEJORA"
            print(f"\n🎯 RESULTADO: {status}")
            
            # Guardar resultado
            test_result = {
                "question": question,
                "category": category,
                "difficulty": difficulty,
                "answer": answer,
                "files_used": list(files_used),
                "total_docs": total_found,
                "response_time": response_time,
                "quality_metrics": quality_metrics,
                "success": success,
                "reranker_used": reranker_used
            }
            results.append(test_result)
            
            # Agrupar por categoría
            cat_base = category.split(' - ')[0]
            if cat_base not in category_results:
                category_results[cat_base] = []
            category_results[cat_base].append(test_result)
            
        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
            print(f"Tiempo transcurrido: {time.time() - start_time:.2f}s")
            results.append({
                "question": question,
                "category": category,
                "difficulty": difficulty,
                "error": str(e),
                "success": False
            })
        
        print("="*100)
        
        # Pausa opcional entre preguntas
        if i < len(test_questions):
            if input("\n⏳ Presiona Enter para continuar (o 'q' para salir): ").lower() == 'q':
                break
    
    # Generar reporte final
    generate_final_report(results, category_results)

def generate_final_report(results: List[Dict], category_results: Dict):
    """
    Genera un reporte final con estadísticas y recomendaciones.
    """
    print_section_header("REPORTE FINAL DE EVALUACIÓN")
    
    successful_tests = [r for r in results if r.get('success', False)]
    failed_tests = [r for r in results if not r.get('success', False)]
    
    print(f"📊 RESUMEN GENERAL:")
    print(f"   • Total de pruebas: {len(results)}")
    print(f"   • Exitosas: {len(successful_tests)} ({len(successful_tests)/len(results)*100:.1f}%)")
    print(f"   • Fallidas: {len(failed_tests)} ({len(failed_tests)/len(results)*100:.1f}%)")
    
    if results:
        avg_response_time = sum(r.get('response_time', 0) for r in results) / len(results)
        avg_quality_score = sum(r.get('quality_metrics', {}).get('quality_score', 0) for r in results if 'quality_metrics' in r) / len([r for r in results if 'quality_metrics' in r])
        print(f"   • Tiempo promedio de respuesta: {avg_response_time:.2f}s")
        print(f"   • Puntuación promedio de calidad: {avg_quality_score:.2f}/1.0")
    
    # Resultados por categoría
    print(f"\n📋 RESULTADOS POR CATEGORÍA:")
    for category, cat_results in category_results.items():
        successful_cat = [r for r in cat_results if r.get('success', False)]
        success_rate = len(successful_cat) / len(cat_results) * 100 if cat_results else 0
        avg_quality = sum(r.get('quality_metrics', {}).get('quality_score', 0) for r in cat_results if 'quality_metrics' in r) / len(cat_results) if cat_results else 0
        
        print(f"   • {category}:")
        print(f"     - Tasa de éxito: {success_rate:.1f}% ({len(successful_cat)}/{len(cat_results)})")
        print(f"     - Calidad promedio: {avg_quality:.2f}/1.0")
    
    # Análisis de archivos utilizados
    all_files_used = set()
    for result in results:
        if 'files_used' in result:
            all_files_used.update(result['files_used'])
    
    print(f"\n📁 ARCHIVOS UTILIZADOS EN LAS RESPUESTAS:")
    for file_name in sorted(all_files_used):
        usage_count = sum(1 for r in results if 'files_used' in r and file_name in r['files_used'])
        print(f"   • {file_name}: {usage_count} veces")
    
    # Recomendaciones
    print(f"\n💡 RECOMENDACIONES:")
    
    if len(failed_tests) > len(successful_tests):
        print("   🔧 El sistema necesita mejoras significativas:")
        print("      - Revisar estrategia de chunking")
        print("      - Ajustar parámetros de retrieval")
        print("      - Mejorar el prompt del sistema")
    
    low_quality_tests = [r for r in results if 'quality_metrics' in r and r['quality_metrics']['quality_score'] < 0.3]
    if low_quality_tests:
        print(f"   ⚠️  {len(low_quality_tests)} pruebas tuvieron calidad muy baja")
        print("      - Verificar que los documentos contienen la información esperada")
        print("      - Considerar re-procesar los documentos")
    
    vague_responses = [r for r in results if 'quality_metrics' in r and r['quality_metrics']['is_vague']]
    if vague_responses:
        print(f"   🤔 {len(vague_responses)} respuestas fueron vagas o incompletas")
        print("      - Mejorar el prompt para ser más específico")
        print("      - Aumentar el número de chunks recuperados")
    
    print(f"\n✅ EVALUACIÓN COMPLETADA")

def quick_interactive_search():
    """
    Modo de búsqueda interactiva rápida con análisis de respuestas.
    """
    print_section_header("BÚSQUEDA INTERACTIVA CON ANÁLISIS")
    
    rag_system = setup_system()
    
    print("\n💡 Consejos:")
    print("   • Haz preguntas específicas sobre los contratos")
    print("   • Prueba preguntas comparativas entre documentos")
    print("   • Usa 'debug [pregunta]' para análisis detallado")
    print("   • Escribe 'salir' para terminar")
    
    while True:
        query = input("\n🔍 Tu pregunta: ")
        
        if query.lower() in ['salir', 'exit', 'quit']:
            print("👋 ¡Hasta luego!")
            break
        
        if not query.strip():
            continue
        
        # Modo debug
        debug_mode = query.lower().startswith('debug ')
        if debug_mode:
            query = query[6:].strip()
            print(f"\n🔧 MODO DEBUG ACTIVADO para: '{query}'")
        
        try:
            start_time = time.time()
            result = rag_system.ask(query)
            response_time = time.time() - start_time
            
            print(f"\n💬 RESPUESTA:")
            print_wrapped(result["answer"])
            
            print(f"\n📊 MÉTRICAS:")
            print(f"   • Documentos encontrados: {result['total_docs_found']}")
            print(f"   • Chunks utilizados: {len(result['context_docs'])}")
            print(f"   • Tiempo de respuesta: {response_time:.2f}s")
            print(f"   • Reranker usado: {'✅' if result['reranker_used'] else '❌'}")
            
            # Análisis de fuentes
            files_used = set()
            for doc in result['context_docs']:
                files_used.add(doc.metadata.get('file_name', 'N/A'))
            print(f"   • Archivos consultados: {len(files_used)}")
            
            if debug_mode:
                print(f"\n🔍 ANÁLISIS DETALLADO:")
                print(f"📚 Fuentes detalladas:")
                for i, doc in enumerate(result['context_docs'], 1):
                    file_name = doc.metadata.get('file_name', 'N/A')
                    page_num = doc.metadata.get('page_number', 'N/A')
                    chunk_size = doc.metadata.get('chunk_size', 'N/A')
                    content_preview = doc.page_content[:100].replace('\n', ' ')
                    print(f"   {i}. {file_name} (p.{page_num}, {chunk_size})")
                    print(f"      Preview: {content_preview}...")
            
        except Exception as e:
            print(f"❌ Error: {e}")

def diagnostic_mode():
    """
    Modo diagnóstico completo del sistema.
    """
    print_section_header("MODO DIAGNÓSTICO AVANZADO")
    
    rag_system = setup_system()
    
    # 1. Verificar documentos indexados
    print("\n1️⃣  VERIFICANDO DOCUMENTOS INDEXADOS...")
    stats = rag_system.get_document_stats()
    files = stats.get('files_processed', {})
    
    print("📁 Archivos encontrados:")
    for file_name, count in files.items():
        print(f"   ✓ {file_name}: {count} chunks")
    
    # 2. Pruebas de búsqueda directa
    print("\n2️⃣  PROBANDO BÚSQUEDAS ESPECÍFICAS...")
    
    search_tests = [
        ("Banco Agrario", "Debería encontrar el contrato del banco"),
        ("Servicio Geológico", "Debería encontrar el contrato del servicio geológico"),
        ("Universidad de los Andes", "Debería encontrar información del contratista"),
        ("140 millones", "Debería encontrar el valor del contrato del banco"),
        ("representante legal", "Debería encontrar información de representantes"),
        ("objeto del contrato", "Debería encontrar objetivos contractuales")
    ]
    
    for search_term, description in search_tests:
        print(f"\n🔎 Buscando: '{search_term}' ({description})")
        try:
            docs = rag_system.search_documents(search_term, max_results=3)
            
            files_found = set()
            for doc in docs:
                files_found.add(doc.metadata.get('file_name', 'N/A'))
            
            if files_found:
                print(f"   ✅ Encontrado en: {', '.join(files_found)}")
                if docs:
                    preview = docs[0].page_content[:150].replace('\n', ' ')
                    print(f"   📄 Preview: {preview}...")
            else:
                print(f"   ❌ No se encontraron resultados")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    # 3. Pruebas de preguntas críticas
    print("\n3️⃣  PROBANDO PREGUNTAS CRÍTICAS...")
    critical_questions = [
        "¿Cuántos contratos hay en la base de datos?",
        "¿Cuáles son las entidades contratantes?",
        "¿Cuáles son los valores de los contratos?",
        "¿Qué tipo de servicios se contratan?"
    ]
    
    for question in critical_questions:
        print(f"\n❓ {question}")
        try:
            result = rag_system.ask(question)
            answer_preview = result['answer'][:200].replace('\n', ' ')
            files_used = set(doc.metadata.get('file_name', 'N/A') 
                           for doc in result['context_docs'])
            print(f"   💬 Respuesta: {answer_preview}...")
            print(f"   📁 Archivos: {', '.join(files_used)}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    # 4. Recomendaciones
    print("\n4️⃣  RECOMENDACIONES DEL SISTEMA:")
    
    total_files = len(files)
    if total_files < 2:
        print("   ⚠️  Se esperaban al menos 2 archivos PDF")
    else:
        print("   ✅ Número adecuado de documentos")
    
    total_chunks = stats.get('total_chunks', 0)
    if total_chunks < 50:
        print("   ⚠️  Pocos chunks generados, considera ajustar parámetros de chunking")
    else:
        print("   ✅ Cantidad adecuada de chunks")
    
    if stats.get('reranker_available'):
        print("   ✅ Reranker funcionando correctamente")
    else:
        print("   ⚠️  Reranker no disponible, las respuestas podrían ser menos precisas")

def main():
    """Función principal con menú de opciones."""
    print("\n" + "="*80)
    print("🔧 SISTEMA DE PRUEBAS RAG MEJORADO")
    print("   Universidad de los Andes - Proyecto CIFI")
    print("="*80)
    
    print("\n📋 OPCIONES DISPONIBLES:")
    print("(1) 🧪 Evaluación completa con métricas detalladas")
    print("(2) 🔍 Búsqueda interactiva con análisis")
    print("(3) 🔧 Modo diagnóstico del sistema")
    print("(4) ⚡ Configuración rápida del sistema")
    print("(5) 📊 Solo estadísticas del sistema")
    
    while True:
        try:
            choice = input("\n¿Qué opción deseas ejecutar? (1-5 o 'q' para salir): ").strip()
            
            if choice.lower() in ['q', 'quit', 'salir', 'exit']:
                print("\n👋 ¡Gracias por usar el sistema de pruebas RAG!")
                break
            
            elif choice == '1':
                test_comprehensive_evaluation()
                
            elif choice == '2':
                quick_interactive_search()
                
            elif choice == '3':
                diagnostic_mode()
                
            elif choice == '4':
                print_section_header("CONFIGURACIÓN RÁPIDA")
                rag_system = setup_system(force_rebuild=False)
                print("✅ Sistema configurado y listo para usar")
                
            elif choice == '5':
                print_section_header("ESTADÍSTICAS DEL SISTEMA")
                try:
                    rag_system = ImprovedScalableRAG()
                    persist_dir = settings.CHROMA_PERSIST_DIR + "_improved"
                    
                    if not os.path.exists(persist_dir):
                        print("❌ Base de datos no encontrada. Ejecuta la opción 4 primero.")
                    else:
                        rag_system.setup_rag_chain()
                        stats = rag_system.get_document_stats()
                        
                        print(f"📊 Total de chunks: {stats.get('total_chunks', 'N/A')}")
                        print(f"📁 Total de archivos: {stats.get('total_files', 'N/A')}")
                        print(f"📄 Tipos de archivo: {stats.get('file_types', {})}")
                        print(f"🔀 Reranker disponible: {'✅' if stats.get('reranker_available') else '❌'}")
                        
                        if 'files_processed' in stats:
                            print(f"\n📋 Archivos procesados:")
                            for file_name, count in stats['files_processed'].items():
                                print(f"   • {file_name}: {count} chunks")
                                
                except Exception as e:
                    print(f"❌ Error obteniendo estadísticas: {e}")
                
            else:
                print("❌ Opción no válida. Por favor elige un número del 1 al 5.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Saliendo del sistema...")
            break
        except Exception as e:
            print(f"\n❌ Error inesperado: {e}")
            print("Intenta de nuevo o contacta al desarrollador.")

def run_quick_test():
    """
    Función para ejecutar un test rápido de funcionalidad básica.
    Útil para verificación rápida durante desarrollo.
    """
    print_section_header("TEST RÁPIDO DE FUNCIONALIDAD")
    
    try:
        # Configurar sistema
        rag_system = setup_system(force_rebuild=False)
        
        # Preguntas básicas de verificación
        quick_questions = [
            "¿Cuáles son las entidades contratantes en los documentos?",
            "¿Cuál es el valor del contrato del Banco Agrario?",
            "¿Quién es el representante legal del Servicio Geológico?"
        ]
        
        print(f"\n🚀 Ejecutando {len(quick_questions)} preguntas de verificación...")
        
        all_passed = True
        for i, question in enumerate(quick_questions, 1):
            print(f"\n{i}. {question}")
            
            try:
                start_time = time.time()
                result = rag_system.ask(question)
                response_time = time.time() - start_time
                
                # Verificaciones básicas
                has_answer = len(result['answer']) > 50
                has_sources = len(result['context_docs']) > 0
                reasonable_time = response_time < 10.0
                
                if has_answer and has_sources and reasonable_time:
                    print(f"   ✅ PASÓ ({response_time:.2f}s)")
                else:
                    print(f"   ❌ FALLÓ - Respuesta: {has_answer}, Fuentes: {has_sources}, Tiempo: {reasonable_time}")
                    all_passed = False
                    
            except Exception as e:
                print(f"   ❌ ERROR: {e}")
                all_passed = False
        
        if all_passed:
            print(f"\n🎉 TODAS LAS PRUEBAS PASARON - El sistema funciona correctamente")
        else:
            print(f"\n⚠️  ALGUNAS PRUEBAS FALLARON - Revisa la configuración")
            
    except Exception as e:
        print(f"❌ Error en test rápido: {e}")

# Función utilitaria para desarrolladores
def debug_specific_document(file_pattern: str = None):
    """
    Debug específico para un documento particular.
    
    Args:
        file_pattern: Patrón para filtrar archivos (ej: "Banco", "Geológico")
    """
    print_section_header(f"DEBUG ESPECÍFICO - {file_pattern or 'TODOS LOS DOCUMENTOS'}")
    
    rag_system = setup_system(force_rebuild=False)
    
    # Obtener información de documentos
    stats = rag_system.get_document_stats()
    files = stats.get('files_processed', {})
    
    target_files = files
    if file_pattern:
        target_files = {f: count for f, count in files.items() 
                       if file_pattern.lower() in f.lower()}
    
    if not target_files:
        print(f"❌ No se encontraron archivos que coincidan con '{file_pattern}'")
        return
    
    print(f"🎯 Archivos objetivo:")
    for file_name, count in target_files.items():
        print(f"   • {file_name}: {count} chunks")
    
    # Hacer búsquedas específicas
    search_terms = ["valor", "objeto", "representante", "plazo"]
    
    for term in search_terms:
        print(f"\n🔍 Buscando '{term}':")
        docs = rag_system.search_documents(term, max_results=5)
        
        relevant_docs = []
        if file_pattern:
            relevant_docs = [doc for doc in docs 
                           if file_pattern.lower() in doc.metadata.get('file_name', '').lower()]
        else:
            relevant_docs = docs
        
        if relevant_docs:
            for i, doc in enumerate(relevant_docs[:3], 1):
                file_name = doc.metadata.get('file_name', 'N/A')
                page_num = doc.metadata.get('page_number', 'N/A')
                preview = doc.page_content[:100].replace('\n', ' ')
                print(f"   {i}. {file_name} (p.{page_num}): {preview}...")
        else:
            print(f"   ❌ No se encontraron resultados relevantes")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Sistema de Pruebas RAG Mejorado')
    parser.add_argument('--quick', action='store_true', 
                       help='Ejecutar test rápido de verificación')
    parser.add_argument('--debug', type=str, 
                       help='Debug específico para un documento (ej: --debug "Banco")')
    parser.add_argument('--eval', action='store_true',
                       help='Ejecutar evaluación completa directamente')
    parser.add_argument('--rebuild', action='store_true',
                       help='Forzar reconstrucción de la base de datos')
    
    args = parser.parse_args()
    
    try:
        if args.quick:
            run_quick_test()
        elif args.debug:
            debug_specific_document(args.debug)
        elif args.eval:
            if args.rebuild:
                print("🔄 Forzando reconstrucción de base de datos...")
            test_comprehensive_evaluation()
        else:
            main()
            
    except KeyboardInterrupt:
        print("\n\n👋 Saliendo del sistema...")
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        import traceback
        print("\n📋 Detalles técnicos:")
        traceback.print_exc()