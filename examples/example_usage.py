#!/usr/bin/env python3
"""
Ejemplos de uso del sistema RAG mejorado.

Este script demuestra diferentes formas de usar el sistema RAG
para consultar documentos contractuales.
"""

import sys
import os
from pathlib import Path

# Añadir el directorio src al path
sys.path.append(str(Path(__file__).parent / 'src'))

from cifi.rag_pipeline import ImprovedScalableRAG
from cifi.config import settings

def ejemplo_basico():
    """
    Ejemplo básico de uso del sistema RAG.
    """
    print("🚀 EJEMPLO BÁSICO DE USO")
    print("="*50)
    
    # 1. Crear instancia del sistema
    rag_system = ImprovedScalableRAG()
    
    # 2. Configurar la base de datos vectorial (solo la primera vez)
    print("📁 Configurando base de datos...")
    rag_system.setup_vector_database()
    
    # 3. Configurar la cadena RAG
    print("⚙️  Configurando sistema RAG...")
    rag_system.setup_rag_chain()
    
    # 4. Hacer una pregunta
    pregunta = "¿Cuál es el valor del contrato con el Banco Agrario?"
    print(f"\n❓ Pregunta: {pregunta}")
    
    resultado = rag_system.ask(pregunta)
    
    print(f"\n💬 Respuesta:")
    print(resultado['answer'])
    
    print(f"\n📚 Fuentes utilizadas:")
    for i, doc in enumerate(resultado['context_docs'], 1):
        file_name = doc.metadata.get('file_name', 'N/A')
        page_num = doc.metadata.get('page_number', 'N/A')
        print(f"   {i}. {file_name} (página {page_num})")

def ejemplo_multiple_preguntas():
    """
    Ejemplo con múltiples preguntas para demostrar versatilidad.
    """
    print("\n🔍 EJEMPLO CON MÚLTIPLES PREGUNTAS")
    print("="*50)
    
    # Configurar sistema (reutilizando base de datos existente)
    rag_system = ImprovedScalableRAG()
    rag_system.setup_rag_chain()
    
    preguntas = [
        "¿Quiénes son los representantes legales en ambos contratos?",
        "¿Cuáles son los objetos contractuales de cada contrato?",
        "¿Hay diferencias en los plazos de ejecución?",
        "¿Qué garantías debe presentar el contratista?"
    ]
    
    for i, pregunta in enumerate(preguntas, 1):
        print(f"\n{i}. ❓ {pregunta}")
        print("-" * 60)
        
        try:
            resultado = rag_system.ask(pregunta)
            print(f"💬 {resultado['answer']}")
            
            # Mostrar archivos consultados
            archivos = set()
            for doc in resultado['context_docs']:
                archivos.add(doc.metadata.get('file_name', 'N/A'))
            print(f"📁 Archivos consultados: {', '.join(archivos)}")
            
        except Exception as e:
            print(f"❌ Error: {e}")

def ejemplo_busqueda_especifica():
    """
    Ejemplo de búsqueda específica por términos.
    """
    print("\n🎯 EJEMPLO DE BÚSQUEDA ESPECÍFICA")
    print("="*50)
    
    rag_system = ImprovedScalableRAG()
    rag_system.setup_rag_chain()
    
    terminos_busqueda = [
        "valor contrato",
        "representante legal", 
        "plazo ejecución",
        "Universidad de los Andes"
    ]
    
    for termino in terminos_busqueda:
        print(f"\n🔍 Buscando: '{termino}'")
        print("-" * 40)
        
        # Búsqueda directa en documentos
        docs = rag_system.search_documents(termino, max_results=3)
        
        if docs:
            for i, doc in enumerate(docs, 1):
                file_name = doc.metadata.get('file_name', 'N/A')
                page_num = doc.metadata.get('page_number', 'N/A')
                preview = doc.page_content[:150].replace('\n', ' ')
                
                print(f"  {i}. {file_name} (p.{page_num})")
                print(f"     {preview}...")
        else:
            print("  ❌ No se encontraron resultados")

def ejemplo_analisis_comparativo():
    """
    Ejemplo de análisis comparativo entre documentos.
    """
    print("\n📊 EJEMPLO DE ANÁLISIS COMPARATIVO")
    print("="*50)
    
    rag_system = ImprovedScalableRAG()
    rag_system.setup_rag_chain()
    
    preguntas_comparativas = [
        {
            "pregunta": "Compara los valores de ambos contratos",
            "analisis": "Busca información financiera específica"
        },
        {
            "pregunta": "¿En qué se diferencian los objetos contractuales?",
            "analisis": "Compara propósitos y alcances"
        },
        {
            "pregunta": "¿Cuáles son las similitudes entre ambos contratos?",
            "analisis": "Identifica elementos comunes"
        }
    ]
    
    for item in preguntas_comparativas:
        pregunta = item['pregunta']
        analisis = item['analisis']
        
        print(f"\n❓ {pregunta}")
        print(f"🔍 Análisis: {analisis}")
        print("-" * 60)
        
        try:
            resultado = rag_system.ask(pregunta)
            print(f"💬 {resultado['answer']}")
            
            # Mostrar distribución de fuentes
            archivos_count = {}
            for doc in resultado['context_docs']:
                archivo = doc.metadata.get('file_name', 'N/A')
                archivos_count[archivo] = archivos_count.get(archivo, 0) + 1
            
            print(f"\n📊 Distribución de fuentes:")
            for archivo, count in archivos_count.items():
                print(f"   • {archivo}: {count} chunks")
                
        except Exception as e:
            print(f"❌ Error: {e}")

def ejemplo_debugging():
    """
    Ejemplo de cómo usar las funciones de debugging.
    """
    print("\n🔧 EJEMPLO DE DEBUGGING")
    print("="*50)
    
    rag_system = ImprovedScalableRAG()
    rag_system.setup_rag_chain()
    
    # 1. Estadísticas del sistema
    print("📊 Estadísticas del sistema:")
    stats = rag_system.get_document_stats()
    print(f"   • Total chunks: {stats.get('total_chunks', 'N/A')}")
    print(f"   • Archivos procesados: {stats.get('total_files', 'N/A')}")
    print(f"   • Reranker disponible: {stats.get('reranker_available', False)}")
    
    # 2. Test de retrieval
    print(f"\n🔍 Test de retrieval para: 'valor contrato'")
    docs = rag_system.test_retrieval("valor contrato", show_details=False)
    print(f"   • Documentos recuperados: {len(docs)}")
    
    # 3. Debug específico
    print(f"\n🐛 Debug específico para: 'Banco Agrario'")
    rag_system.debug_specific_query("Banco Agrario")

def ejemplo_configuracion_personalizada():
    """
    Ejemplo de cómo personalizar la configuración.
    """
    print("\n⚙️  EJEMPLO DE CONFIGURACIÓN PERSONALIZADA")
    print("="*50)
    
    # Mostrar configuración actual
    print("📋 Configuración actual:")
    settings.print_configuration()
    
    # Ejemplo de verificación de entorno
    print(f"\n🔍 Verificando entorno:")
    if settings.check_environment():
        print("✅ Todo configurado correctamente")
    else:
        print("❌ Hay problemas en la configuración")
    
    # Mostrar archivos esperados
    print(f"\n📁 Archivos esperados:")
    for archivo in settings.get_expected_files():
        ruta_completa = Path(settings.DATA_PATH) / archivo
        existe = "✅" if ruta_completa.exists() else "❌"
        print(f"   {existe} {archivo}")

def main():
    """
    Función principal que ejecuta todos los ejemplos.
    """
    print("🎓 EJEMPLOS DE USO DEL SISTEMA RAG MEJORADO")
    print("   Universidad de los Andes - Proyecto CIFI")
    print("="*60)
    
    ejemplos = [
        ("1", "Ejemplo básico", ejemplo_basico),
        ("2", "Múltiples preguntas", ejemplo_multiple_preguntas),
        ("3", "Búsqueda específica", ejemplo_busqueda_especifica),
        ("4", "Análisis comparativo", ejemplo_analisis_comparativo),
        ("5", "Debugging", ejemplo_debugging),
        ("6", "Configuración", ejemplo_configuracion_personalizada),
    ]
    
    print("\n📋 Ejemplos disponibles:")
    for num, titulo, _ in ejemplos:
        print(f"   {num}. {titulo}")
    
    print("\n   0. Ejecutar todos los ejemplos")
    
    while True:
        try:
            opcion = input("\n¿Qué ejemplo quieres ejecutar? (0-6 o 'q' para salir): ").strip()
            
            if opcion.lower() in ['q', 'quit', 'salir', 'exit']:
                print("\n👋 ¡Gracias por probar los ejemplos!")
                break
            
            elif opcion == '0':
                print("\n🚀 EJECUTANDO TODOS LOS EJEMPLOS...")
                for num, titulo, funcion in ejemplos:
                    print(f"\n{'='*60}")
                    print(f"Ejecutando ejemplo {num}: {titulo}")
                    print(f"{'='*60}")
                    try:
                        funcion()
                    except Exception as e:
                        print(f"❌ Error en ejemplo {num}: {e}")
                    
                    if num != ejemplos[-1][0]:  # No pausar en el último
                        input("\nPresiona Enter para continuar al siguiente ejemplo...")
                
                print(f"\n🎉 ¡Todos los ejemplos completados!")
                break
            
            elif opcion in [num for num, _, _ in ejemplos]:
                # Encontrar y ejecutar el ejemplo seleccionado
                for num, titulo, funcion in ejemplos:
                    if opcion == num:
                        print(f"\n{'='*60}")
                        print(f"Ejecutando: {titulo}")
                        print(f"{'='*60}")
                        try:
                            funcion()
                        except Exception as e:
                            print(f"❌ Error: {e}")
                        break
            
            else:
                print("❌ Opción no válida. Por favor elige un número del 0 al 6.")
        
        except KeyboardInterrupt:
            print("\n\n👋 Saliendo...")
            break
        except Exception as e:
            print(f"\n❌ Error inesperado: {e}")

if __name__ == "__main__":
    try:
        # Verificar que tenemos los archivos necesarios
        if not settings.check_environment():
            print("\n🔧 Por favor, configura el entorno antes de ejecutar los ejemplos")
            print("   1. Crea un archivo .env con tu GOOGLE_API_KEY")
            print("   2. Coloca los archivos PDF en la carpeta 'data'")
            exit(1)
        
        main()
        
    except KeyboardInterrupt:
        print("\n\n👋 Saliendo del sistema de ejemplos...")
    except Exception as e:
        print(f"\n❌ Error crítico: {e}")
        import traceback
        traceback.print_exc()