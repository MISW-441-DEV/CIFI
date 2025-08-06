#!/usr/bin/env python3
"""
Sistema RAG Interactivo Simple
Permite hacer preguntas directamente desde la terminal al sistema RAG.
Basado en rag_pipeline.py y test_general_rag.py
"""

import sys
import os
import time
from typing import Optional

# Añadir el directorio src al path de Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Verificar dependencias antes de importar
def check_dependencies():
    """Verifica que las dependencias necesarias estén instaladas"""
    missing_deps = []
    
    try:
        import langchain_community
    except ImportError:
        missing_deps.append('langchain-community')
    
    try:
        import langchain_google_genai
    except ImportError:
        missing_deps.append('langchain-google-genai')
    
    try:
        import langchain_chroma
    except ImportError:
        missing_deps.append('langchain-chroma')
    
    try:
        import sentence_transformers
    except ImportError:
        missing_deps.append('sentence-transformers')
    
    if missing_deps:
        print("❌ DEPENDENCIAS FALTANTES:")
        print("Las siguientes librerías no están instaladas:")
        for dep in missing_deps:
            print(f"   • {dep}")
        
        print(f"\n💡 SOLUCIÓN:")
        print("Ejecuta el siguiente comando para instalar las dependencias:")
        print(f"pip install {' '.join(missing_deps)}")
        print("\nO si tienes un archivo requirements.txt:")
        print("pip install -r requirements.txt")
        
        return False
    
    return True

# Verificar dependencias antes de continuar
if not check_dependencies():
    sys.exit(1)

try:
    from src.cifi.rag_pipeline import ImprovedScalableRAG
    from src.cifi.config import settings
except ImportError as e:
    print(f"❌ Error importando módulos del proyecto: {e}")
    print("\n💡 VERIFICACIONES:")
    print("1. Asegúrate de estar en el directorio raíz del proyecto")
    print("2. Verifica que existan los archivos:")
    print("   • src/cifi/rag_pipeline.py")
    print("   • src/cifi/config.py")
    print("3. Ejecuta desde el directorio correcto:")
    print("   python tests/chat_rag.py")
    sys.exit(1)


def setup_rag_system(force_rebuild: bool = False) -> ImprovedScalableRAG:
    """
    Configura el sistema RAG. Si la base vectorial no existe, la crea.
    
    Args:
        force_rebuild: Si True, fuerza la reconstrucción de la base de datos
    
    Returns:
        ImprovedScalableRAG: Sistema RAG configurado y listo para usar
    """
    print("🔧 Configurando sistema RAG...")
    
    rag_system = ImprovedScalableRAG()
    persist_dir = settings.CHROMA_PERSIST_DIR + "_improved"
    
    # Verificar si existe la base de datos
    if not os.path.exists(persist_dir) or force_rebuild:
        if force_rebuild:
            print("🔄 Reconstruyendo base de datos...")
        else:
            print("📁 Base de datos no encontrada. Creando nueva base...")
        
        # Crear base de datos vectorial
        print("📚 Procesando documentos...")
        rag_system.setup_vector_database()
        print("✅ Base de datos vectorial creada exitosamente")
    else:
        print("📁 Base de datos encontrada")
    
    # Configurar cadena RAG
    print("⚙️  Configurando cadena RAG...")
    rag_system.setup_rag_chain()
    print("✅ Sistema RAG configurado y listo")
    
    return rag_system


def print_welcome():
    """Imprime el mensaje de bienvenida"""
    print("\n" + "="*60)
    print("🤖 SISTEMA RAG INTERACTIVO")
    print("   Universidad de los Andes - Proyecto CIFI")
    print("="*60)
    print("\n💡 Puedes hacer preguntas sobre los documentos cargados")
    print("💡 Escribe 'salir', 'exit' o 'q' para terminar")
    print("💡 Escribe 'ayuda' para ver comandos disponibles")


def print_help():
    """Imprime los comandos disponibles"""
    print("\n📋 COMANDOS DISPONIBLES:")
    print("  • salir / exit / q     - Terminar el programa")
    print("  • ayuda / help        - Mostrar esta ayuda")  
    print("  • stats              - Ver estadísticas del sistema")
    print("  • clear              - Limpiar pantalla")
    print("  • rebuild            - Reconstruir base de datos")


def print_stats(rag_system: ImprovedScalableRAG):
    """Imprime estadísticas del sistema"""
    try:
        stats = rag_system.get_document_stats()
        print("\n📊 ESTADÍSTICAS DEL SISTEMA:")
        print(f"   📄 Total de chunks: {stats.get('total_chunks', 'N/A')}")
        print(f"   📁 Total de archivos: {stats.get('total_files', 'N/A')}")
        print(f"   🔀 Reranker disponible: {'✅' if stats.get('reranker_available') else '❌'}")
        
        if 'files_processed' in stats:
            print(f"\n📋 Archivos procesados:")
            for file_name, count in stats['files_processed'].items():
                # Truncar nombres largos para mejor visualización
                display_name = file_name[:50] + "..." if len(file_name) > 50 else file_name
                print(f"   • {display_name}: {count} chunks")
    except Exception as e:
        print(f"❌ Error obteniendo estadísticas: {e}")


def format_response(result: dict) -> str:
    """
    Formatea la respuesta del sistema RAG para mostrar en terminal
    
    Args:
        result: Resultado del sistema RAG
        
    Returns:
        str: Respuesta formateada
    """
    answer = result.get('answer', 'Sin respuesta')
    context_docs = result.get('context_docs', [])
    
    # Obtener archivos únicos usados como fuente
    files_used = set()
    for doc in context_docs:
        file_name = doc.metadata.get('file_name', 'N/A')
        if file_name != 'N/A':
            files_used.add(file_name)
    
    # Formatear respuesta
    formatted_response = f"\n💬 RESPUESTA:\n{answer}"
    
    if files_used:
        files_list = ", ".join([f[:30] + "..." if len(f) > 30 else f for f in files_used])
        formatted_response += f"\n\n📚 Fuentes consultadas: {files_list}"
        formatted_response += f"\n📄 Fragmentos utilizados: {len(context_docs)}"
    
    return formatted_response


def main():
    """Función principal del chat interactivo"""
    try:
        print_welcome()
        
        # Configurar sistema RAG
        rag_system = setup_rag_system()
        
        print("\n🟢 Sistema listo. ¡Puedes empezar a hacer preguntas!")
        print("-" * 60)
        
        while True:
            try:
                # Solicitar pregunta al usuario
                print("\n¿En qué te puedo ayudar hoy?")
                user_input = input("👤 Tu pregunta: ").strip()
                
                # Verificar comandos especiales
                if user_input.lower() in ['salir', 'exit', 'q', 'quit']:
                    print("\n👋 ¡Hasta luego! Gracias por usar el sistema RAG.")
                    break
                
                elif user_input.lower() in ['ayuda', 'help']:
                    print_help()
                    continue
                
                elif user_input.lower() == 'stats':
                    print_stats(rag_system)
                    continue
                
                elif user_input.lower() == 'clear':
                    os.system('cls' if os.name == 'nt' else 'clear')
                    print_welcome()
                    continue
                
                elif user_input.lower() == 'rebuild':
                    print("\n🔄 Reconstruyendo base de datos...")
                    rag_system = setup_rag_system(force_rebuild=True)
                    print("✅ Base de datos reconstruida")
                    continue
                
                elif not user_input:
                    print("⚠️  Por favor escribe una pregunta.")
                    continue
                
                # Procesar pregunta
                print(f"\n🔍 Procesando tu pregunta...")
                start_time = time.time()
                
                try:
                    result = rag_system.ask(user_input)
                    response_time = time.time() - start_time
                    
                    # Mostrar respuesta formateada
                    print(format_response(result))
                    print(f"\n⏱️  Tiempo de respuesta: {response_time:.2f} segundos")
                    
                except Exception as e:
                    print(f"\n❌ Error procesando la pregunta: {e}")
                    print("💡 Intenta reformular tu pregunta o verifica la configuración del sistema")
                
            except KeyboardInterrupt:
                print("\n\n👋 Saliendo del sistema...")
                break
            except EOFError:
                print("\n\n👋 Saliendo del sistema...")
                break
                
    except Exception as e:
        print(f"\n❌ Error crítico: {e}")
        print("💡 Verifica que:")
        print("   • Los documentos estén en la carpeta 'data'")
        print("   • El archivo .env tenga la GOOGLE_API_KEY")
        print("   • Las dependencias estén instaladas correctamente")


if __name__ == "__main__":
    main()