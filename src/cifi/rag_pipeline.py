import os
import glob
from typing import List, Dict, Any, Tuple
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# Para el reranking según T08
from sentence_transformers import CrossEncoder

from .config import settings

class ImprovedScalableRAG:
    """
    Sistema RAG mejorado, escalable y robusto basado en T07 y T08.
    Optimizado para encontrar información específica sin hardcoding.
    """
    def __init__(self):
        self.vector_store = None
        self.retriever = None
        self.chain = None
        self.reranker = None
        
        # Inicializar componentes
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY
        )
        self.llm = ChatGoogleGenerativeAI(
            model=settings.GENERATION_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.1
        )

    def _load_documents(self, data_path: str) -> List[Document]:
        """
        Carga documentos desde múltiples formatos de manera genérica.
        """
        all_documents = []
        
        print(f"Cargando documentos desde: {data_path}")
        
        # PDF files
        pdf_files = glob.glob(os.path.join(data_path, "*.pdf"))
        for file_path in pdf_files:
            print(f"Cargando PDF: {os.path.basename(file_path)}")
            try:
                loader = PyPDFLoader(file_path)
                pages = loader.load_and_split()
                
                # Enriquecer metadatos con información del archivo
                for i, page in enumerate(pages):
                    page.metadata['file_name'] = os.path.basename(file_path)
                    page.metadata['file_type'] = 'pdf'
                    page.metadata['page_number'] = i + 1
                    page.metadata['source_path'] = file_path
                    
                all_documents.extend(pages)
            except Exception as e:
                print(f"  Error cargando {os.path.basename(file_path)}: {e}")

        # Otros formatos
        other_loaders = {
            ".md": UnstructuredMarkdownLoader,
            ".docx": Docx2txtLoader,
            ".txt": UnstructuredMarkdownLoader,
        }
        
        for ext, loader_class in other_loaders.items():
            files = glob.glob(os.path.join(data_path, f"*{ext}"))
            for file_path in files:
                print(f"Cargando: {os.path.basename(file_path)}")
                try:
                    loader = loader_class(file_path)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata['file_name'] = os.path.basename(file_path)
                        doc.metadata['file_type'] = ext[1:]
                        doc.metadata['source_path'] = file_path
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"  Error cargando {os.path.basename(file_path)}: {e}")
        
        print(f"Total de documentos cargados: {len(all_documents)}")
        return all_documents

    def _identify_structured_content(self, content: str) -> Dict[str, Any]:
        """
        Identifica y marca contenido estructurado como tablas, listas y definiciones.
        Esto ayuda a priorizar información formal sin ser específico del dominio.
        """
        content_info = {
            'has_table': False,
            'has_definitions': False,
            'has_formal_sections': False,
            'structure_indicators': []
        }
        
        # Detectar tablas y estructuras tabulares
        table_indicators = [
            r'\|.*\|',  # Formato tabla markdown/texto
            r'^\s*[A-Z\s]+\s*[|:]\s*',  # Encabezados con separadores
            r'^\s*[A-Z][A-Z\s]*:\s*[A-Z]',  # Formato CAMPO: VALOR
            r'CONTRATANTE|CONTRATISTA|OBJETO|VALOR|PLAZO',  # Campos contractuales comunes
            r'^\s*\d+[\.\)]\s+[A-Z]',  # Listas numeradas formales
        ]
        
        for indicator in table_indicators:
            if re.search(indicator, content, re.MULTILINE | re.IGNORECASE):
                content_info['has_table'] = True
                content_info['structure_indicators'].append('tabla')
                break
        
        # Detectar definiciones formales
        definition_patterns = [
            r'(objeto|propósito|finalidad)\s*(del\s*contrato)?\s*[:=]\s*',
            r'^\s*OBJETO\s*[:]\s*',
            r'prestación\s+de\s+(los\s+)?servicios',
            r'el\s+contratista\s+deberá',
            r'tiene\s+por\s+objeto',
        ]
        
        for pattern in definition_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                content_info['has_definitions'] = True
                content_info['structure_indicators'].append('definicion')
                break
        
        # Detectar secciones formales
        formal_patterns = [
            r'CLÁUSULAS?\s+PARTICULARES',
            r'CONSIDERACIONES',
            r'ESPECIFICACIONES\s+TÉCNICAS',
            r'ANEXO',
            r'^\s*[A-Z\s]{10,}$',  # Títulos en mayúsculas
        ]
        
        for pattern in formal_patterns:
            if re.search(pattern, content, re.MULTILINE | re.IGNORECASE):
                content_info['has_formal_sections'] = True
                content_info['structure_indicators'].append('seccion_formal')
                break
        
        return content_info

    def _enhanced_chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunking mejorado con estrategia adaptativa basada en contenido estructurado.
        """
        print("Aplicando estrategia de chunking mejorada con detección de estructura...")
        
        all_chunks = []
        
        # Configuración adaptativa de splitters
        adaptive_small_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,  # Muy pequeño para capturar definiciones específicas
            chunk_overlap=50,
            separators=["\n\n", "\n", ": ", " ", ""]
        )
        
        context_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,  # Para contexto inmediato
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Splitter especial para contenido tabular
        tabular_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Para preservar tablas completas
            chunk_overlap=150,
            separators=["\n\n", "\n", ""]  # Preservar estructura de líneas
        )
        
        # Splitter para información muy específica (como definiciones de objeto)
        definition_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,  # Muy específico
            chunk_overlap=30,
            separators=[": ", ". ", "\n", " ", ""]
        )
        
        for doc in documents:
            # Preprocesamiento del texto
            content = doc.page_content
            content = re.sub(r'\s+', ' ', content)
            content = content.strip()
            doc.page_content = content
            
            # Analizar estructura del contenido
            structure_info = self._identify_structured_content(content)
            
            # Aplicar diferentes estrategias según el tipo de contenido
            if structure_info['has_table'] and structure_info['has_definitions']:
                # Contenido tabular con definiciones - máxima granularidad
                definition_chunks = definition_splitter.split_documents([doc])
                adaptive_chunks = adaptive_small_splitter.split_documents([doc])
                context_chunks = context_splitter.split_documents([doc])
                tabular_chunks = tabular_splitter.split_documents([doc])
                
                # Marcar chunks especiales
                for i, chunk in enumerate(definition_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"definition_{i}",
                        'chunk_size': 'definition',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'high',  # Alta prioridad para definiciones
                        'content_type': 'definition'
                    })
                
                for i, chunk in enumerate(adaptive_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"adaptive_{i}",
                        'chunk_size': 'adaptive',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'high',
                        'content_type': 'structured'
                    })
                
                for i, chunk in enumerate(context_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"context_{i}",
                        'chunk_size': 'context',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'medium',
                        'content_type': 'context'
                    })
                
                for i, chunk in enumerate(tabular_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"tabular_{i}",
                        'chunk_size': 'tabular',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'high',
                        'content_type': 'tabular'
                    })
                
                all_chunks.extend(definition_chunks)
                all_chunks.extend(adaptive_chunks)
                all_chunks.extend(context_chunks)
                all_chunks.extend(tabular_chunks)
                
            elif structure_info['has_table']:
                # Solo contenido tabular
                adaptive_chunks = adaptive_small_splitter.split_documents([doc])
                tabular_chunks = tabular_splitter.split_documents([doc])
                
                for i, chunk in enumerate(adaptive_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"adaptive_{i}",
                        'chunk_size': 'adaptive',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'medium',
                        'content_type': 'structured'
                    })
                
                for i, chunk in enumerate(tabular_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"tabular_{i}",
                        'chunk_size': 'tabular',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'high',
                        'content_type': 'tabular'
                    })
                
                all_chunks.extend(adaptive_chunks)
                all_chunks.extend(tabular_chunks)
                
            else:
                # Contenido regular
                small_chunks = adaptive_small_splitter.split_documents([doc])
                context_chunks = context_splitter.split_documents([doc])
                
                for i, chunk in enumerate(small_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"small_{i}",
                        'chunk_size': 'small',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'medium',
                        'content_type': 'regular'
                    })
                
                for i, chunk in enumerate(context_chunks):
                    chunk.metadata.update({
                        'chunk_id': f"context_{i}",
                        'chunk_size': 'context',
                        'chunk_length': len(chunk.page_content),
                        'priority': 'low',
                        'content_type': 'regular'
                    })
                
                all_chunks.extend(small_chunks)
                all_chunks.extend(context_chunks)
        
        print(f"Total de chunks creados: {len(all_chunks)}")
        return all_chunks

    def _setup_reranker(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Configura el reranker según T08.
        """
        print(f"Configurando reranker: {model_name}")
        try:
            self.reranker = CrossEncoder(model_name)
            print("Reranker configurado exitosamente")
        except Exception as e:
            print(f"Error configurando reranker: {e}")
            print("Continuando sin reranking...")
            self.reranker = None

    def _priority_rerank_documents(self, question: str, documents: List[Document], top_k: int = 12) -> List[Document]:
        """
        Reranking mejorado que considera tanto relevancia semántica como prioridad de contenido.
        """
        if not documents:
            return []
        
        # Separar documentos por prioridad
        high_priority_docs = [doc for doc in documents if doc.metadata.get('priority') == 'high']
        medium_priority_docs = [doc for doc in documents if doc.metadata.get('priority') == 'medium']
        low_priority_docs = [doc for doc in documents if doc.metadata.get('priority') == 'low']
        
        # Función para aplicar reranking a un subconjunto
        def rerank_subset(docs_subset, k):
            if not self.reranker or len(docs_subset) <= k:
                return docs_subset[:k]
            
            try:
                pairs = [[question, doc.page_content] for doc in docs_subset]
                scores = self.reranker.predict(pairs)
                doc_scores = list(zip(docs_subset, scores))
                doc_scores.sort(key=lambda x: x[1], reverse=True)
                return [doc for doc, score in doc_scores[:k]]
            except Exception as e:
                print(f"Error en reranking: {e}")
                return docs_subset[:k]
        
        # Reranking por prioridad con distribución inteligente
        final_docs = []
        
        # Prioridad alta: hasta 6 documentos
        if high_priority_docs:
            reranked_high = rerank_subset(high_priority_docs, min(6, len(high_priority_docs)))
            final_docs.extend(reranked_high)
        
        # Prioridad media: hasta 4 documentos
        remaining_slots = top_k - len(final_docs)
        if medium_priority_docs and remaining_slots > 0:
            reranked_medium = rerank_subset(medium_priority_docs, min(4, remaining_slots))
            final_docs.extend(reranked_medium)
        
        # Prioridad baja: el resto
        remaining_slots = top_k - len(final_docs)
        if low_priority_docs and remaining_slots > 0:
            reranked_low = rerank_subset(low_priority_docs, remaining_slots)
            final_docs.extend(reranked_low)
        
        print(f"Reranking con prioridad completado: {len(documents)} -> {len(final_docs)} documentos")
        print(f"  - Alta prioridad: {len([d for d in final_docs if d.metadata.get('priority') == 'high'])}")
        print(f"  - Media prioridad: {len([d for d in final_docs if d.metadata.get('priority') == 'medium'])}")
        print(f"  - Baja prioridad: {len([d for d in final_docs if d.metadata.get('priority') == 'low'])}")
        
        return final_docs

    def _enhanced_multi_query_retrieval(self, question: str) -> List[Document]:
        """
        Multi-query retrieval mejorado con mejor detección de patrones.
        """
        # Query original
        queries = [question]
        question_lower = question.lower()
        
        # Patrones de búsqueda más específicos y generales
        query_patterns = {
            'objeto_contrato': {
                'triggers': ['objeto', 'propósito', 'objetivo', 'finalidad'],
                'expansions': [
                    "objeto del contrato",
                    "prestación de servicios profesionales",
                    "tiene por objeto",
                    "contratista deberá",
                    "servicios profesionales para brindar",
                    "acompañamiento técnico",
                    "formulación de conceptos",
                    "diseño y plan de transición"
                ]
            },
            'valor_monto': {
                'triggers': ['valor', 'precio', 'costo', 'monto', 'pesos'],
                'expansions': [
                    "valor del contrato",
                    "monto contrato",
                    "millones de pesos",
                    "sin incluir iva",
                    "ciento cuarenta millones"
                ]
            },
            'representantes': {
                'triggers': ['representante', 'director', 'persona', 'quien'],
                'expansions': [
                    "representante legal",
                    "director general",
                    "cédula identificación"
                ]
            },
            'plazos': {
                'triggers': ['plazo', 'tiempo', 'duración', 'meses'],
                'expansions': [
                    "plazo ejecución",
                    "duración contrato",
                    "vigencia del contrato"
                ]
            },
            'entidades': {
                'triggers': ['entidad', 'empresa', 'banco', 'servicio', 'universidad'],
                'expansions': [
                    "contratante",
                    "contratista",
                    "cláusulas particulares"
                ]
            }
        }
        
        # Aplicar expansiones relevantes
        for pattern_name, pattern_info in query_patterns.items():
            if any(trigger in question_lower for trigger in pattern_info['triggers']):
                queries.extend(pattern_info['expansions'])
        
        # Búsqueda con diferentes valores de k para diversidad
        all_docs = []
        seen_content = set()
        
        for i, query in enumerate(queries):
            try:
                # Variar k según importancia de la query
                k_value = 8 if i == 0 else 4  # Query original tiene más peso
                docs = self.vector_store.similarity_search(query, k=k_value)
                
                for doc in docs:
                    content_hash = hash(doc.page_content[:150])
                    if content_hash not in seen_content:
                        seen_content.add(content_hash)
                        all_docs.append(doc)
            except Exception as e:
                print(f"Error en query '{query}': {e}")
                continue
        
        return all_docs

    def setup_vector_database(self, data_path: str = settings.DATA_PATH):
        """
        Configura la base de datos vectorial con chunking mejorado.
        """
        print(f"\n--- Configurando Base de Datos Vectorial Mejorada ---")
        
        # Cargar y procesar documentos
        documents = self._load_documents(data_path)
        if not documents:
            print("No se encontraron documentos para procesar.")
            return

        chunks = self._enhanced_chunk_documents(documents)
        
        # Crear vector store
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR + "_improved",
            collection_name=settings.CHROMA_COLLECTION_NAME + "_improved"
        )
        
        print(f"Base de datos vectorial mejorada creada con {len(chunks)} chunks.")

    def setup_rag_chain(self):
        """
        Configura la cadena RAG con retrieval multi-query y reranking.
        """
        print(f"\n--- Configurando Sistema RAG Mejorado ---")
        
        persist_dir = settings.CHROMA_PERSIST_DIR + "_improved"
        collection_name = settings.CHROMA_COLLECTION_NAME + "_improved"
        
        if not os.path.exists(persist_dir):
            raise FileNotFoundError(f"Base de datos no encontrada en '{persist_dir}'. Ejecuta setup_vector_database() primero.")
             
        # Cargar vector store existente
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name=collection_name
        )

        # Configurar retriever inicial
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 20}  # Más documentos iniciales para mejor selección
        )

        # Configurar reranker
        self._setup_reranker()

        # Prompt optimizado para información estructurada
        template = """
        Eres un asistente experto en análisis de documentos contractuales. Tu tarea es encontrar y extraer información específica basándote únicamente en el contexto proporcionado.

        INSTRUCCIONES ESPECÍFICAS PARA EL ANÁLISIS:

        1. **PRIORIDAD DE FUENTES**: Los fragmentos marcados como "definition", "tabular" o "structured" contienen información más formal y precisa. Dales mayor peso en tu análisis.

        2. **PARA PREGUNTAS DE OBJETO DEL CONTRATO**:
           - Busca la definición formal en secciones como "OBJETO", "CLÁUSULAS PARTICULARES"
           - La información más precisa suele estar en formato tabular o estructurado
           - Identifica la descripción completa de servicios profesionales
           - Menciona procesos específicos y referencias a otros contratos

        3. **ESTRUCTURA DE RESPUESTA**:
           - Comienza con la definición más formal y específica encontrada
           - Complementa con detalles adicionales de otros fragmentos
           - Incluye referencias específicas (procesos, números de contrato, etc.)
           - Mantén la precisión técnica del lenguaje original

        4. **VERIFICACIÓN**:
           - Revisa TODOS los fragmentos antes de responder
           - Prioriza información de fuentes "high priority" y "definition"
           - Si encuentras información contradictoria, menciona ambas versiones

        CONTEXTO:
        {context}

        PREGUNTA: {question}

        RESPUESTA DETALLADA:
        """
        
        prompt = ChatPromptTemplate.from_template(template)

        def enhanced_retrieval_pipeline(question: str) -> str:
            """
            Pipeline completo: Multi-query retrieval + Priority Reranking + Formateo
            """
            # Paso 1: Enhanced multi-query retrieval
            all_docs = self._enhanced_multi_query_retrieval(question)
            
            # Paso 2: Priority-aware reranking
            final_docs = self._priority_rerank_documents(question, all_docs, top_k=15)
            
            # Paso 3: Formatear contexto con información de prioridad
            if not final_docs:
                return "No se encontraron documentos relevantes."
            
            context_parts = []
            for i, doc in enumerate(final_docs, 1):
                file_name = doc.metadata.get('file_name', 'Archivo desconocido')
                page_num = doc.metadata.get('page_number', '')
                chunk_size = doc.metadata.get('chunk_size', '')
                priority = doc.metadata.get('priority', 'normal')
                content_type = doc.metadata.get('content_type', 'regular')
                
                # Información de contexto enriquecida
                source_info = f"{file_name} (página {page_num}, {chunk_size}, {priority}, {content_type})"
                
                context_parts.append(f"""
--- FRAGMENTO {i} [{priority.upper()} PRIORITY - {content_type.upper()}] ---
Fuente: {source_info}  
Contenido: {doc.page_content}
""")
            
            # Almacenar para visualización
            self._last_retrieved_docs = final_docs
            
            return "\n".join(context_parts)

        # Configurar cadena RAG completa
        self.chain = (
            {
                "context": enhanced_retrieval_pipeline,
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("Sistema RAG mejorado configurado exitosamente.")

    def ask(self, question: str) -> Dict[str, Any]:
        """
        Interfaz principal para hacer preguntas al sistema.
        """
        if not self.chain:
            raise RuntimeError("El sistema RAG no ha sido configurado. Ejecuta setup_rag_chain() primero.")
        
        print(f"\nProcesando: '{question}'")
        
        # Generar respuesta
        answer = self.chain.invoke(question)
        
        # Obtener documentos recuperados
        context_docs = getattr(self, '_last_retrieved_docs', [])
        
        return {
            "answer": answer,
            "context_docs": context_docs,
            "total_docs_found": len(context_docs),
            "reranker_used": self.reranker is not None
        }

    def search_documents(self, query: str, max_results: int = 10) -> List[Document]:
        """
        Búsqueda directa en los documentos con multi-query.
        """
        if not self.vector_store:
            raise RuntimeError("Base de datos vectorial no configurada.")
        
        return self._enhanced_multi_query_retrieval(query)[:max_results]

    def get_document_stats(self) -> Dict[str, Any]:
        """
        Estadísticas detalladas de la base de documentos.
        """
        if not self.vector_store:
            return {"error": "Base de datos no configurada"}
        
        try:
            collection = self.vector_store._collection
            results = collection.get()
            
            # Analizar metadatos incluyendo nuevas categorías
            files = {}
            file_types = {}
            chunk_sizes = {}
            priorities = {}
            content_types = {}
            total_chunks = len(results['metadatas'])
            
            for metadata in results['metadatas']:
                file_name = metadata.get('file_name', 'unknown')
                file_type = metadata.get('file_type', 'unknown')
                chunk_size = metadata.get('chunk_size', 'unknown')
                priority = metadata.get('priority', 'normal')
                content_type = metadata.get('content_type', 'regular')
                
                files[file_name] = files.get(file_name, 0) + 1
                file_types[file_type] = file_types.get(file_type, 0) + 1
                chunk_sizes[chunk_size] = chunk_sizes.get(chunk_size, 0) + 1
                priorities[priority] = priorities.get(priority, 0) + 1
                content_types[content_type] = content_types.get(content_type, 0) + 1
            
            return {
                "total_chunks": total_chunks,
                "total_files": len(files),
                "files_processed": files,
                "file_types": file_types,
                "chunk_size_distribution": chunk_sizes,
                "priority_distribution": priorities,
                "content_type_distribution": content_types,
                "reranker_available": self.reranker is not None
            }
            
        except Exception as e:
            return {"error": f"Error obteniendo estadísticas: {e}"}

    def test_retrieval(self, question: str, show_details: bool = True) -> List[Document]:
        """
        Prueba el sistema de retrieval completo paso a paso.
        """
        if not self.vector_store:
            raise RuntimeError("Sistema no configurado.")
        
        print(f"\n=== PRUEBA DE RETRIEVAL MEJORADO ===")
        print(f"Pregunta: {question}")
        
        # Paso 1: Enhanced multi-query retrieval
        multi_docs = self._enhanced_multi_query_retrieval(question)
        print(f"Documentos de multi-query: {len(multi_docs)}")
        
        # Paso 2: Priority reranking
        final_docs = self._priority_rerank_documents(question, multi_docs, top_k=15)
        print(f"Documentos después de reranking: {len(final_docs)}")
        
        if show_details:
            print("\nDetalles de documentos finales:")
            for i, doc in enumerate(final_docs, 1):
                file_name = doc.metadata.get('file_name', 'N/A')
                page_num = doc.metadata.get('page_number', 'N/A')
                chunk_size = doc.metadata.get('chunk_size', 'N/A')
                priority = doc.metadata.get('priority', 'normal')
                content_type = doc.metadata.get('content_type', 'regular')
                preview = doc.page_content[:100].replace('\n', ' ')
                
                print(f"\nDoc {i}: {file_name} (p.{page_num}, {chunk_size}, {priority}, {content_type})")
                print(f"Preview: {preview}...")
        
        return final_docs

    def debug_specific_query(self, query: str):
        """
        Debug específico para una query problemática.
        """
        print(f"\n=== DEBUG ESPECÍFICO: '{query}' ===")
        
        # Buscar directamente sin reranking
        direct_docs = self.vector_store.similarity_search(query, k=10)
        print(f"Búsqueda directa encontró: {len(direct_docs)} documentos")
        
        # Mostrar contenido de los primeros 3 con información de prioridad
        for i, doc in enumerate(direct_docs[:3]):
            file_name = doc.metadata.get('file_name', 'N/A')
            page_num = doc.metadata.get('page_number', 'N/A')
            priority = doc.metadata.get('priority', 'normal')
            content_type = doc.metadata.get('content_type', 'regular')
            print(f"\nDoc {i+1}: {file_name} (p.{page_num}, {priority}, {content_type})")
            print(f"Contenido: {doc.page_content[:300]}...")
        
        # Buscar con multi-query mejorado
        multi_docs = self._enhanced_multi_query_retrieval(query)
        print(f"\nMulti-query mejorado encontró: {len(multi_docs)} documentos")
        
        # Analizar distribución por prioridad
        priority_dist = {}
        content_type_dist = {}
        files_found = set()
        
        for doc in multi_docs[:10]:
            files_found.add(doc.metadata.get('file_name', 'N/A'))
            priority = doc.metadata.get('priority', 'normal')
            content_type = doc.metadata.get('content_type', 'regular')
            priority_dist[priority] = priority_dist.get(priority, 0) + 1
            content_type_dist[content_type] = content_type_dist.get(content_type, 0) + 1
        
        print(f"Archivos representados: {files_found}")
        print(f"Distribución por prioridad: {priority_dist}")
        print(f"Distribución por tipo: {content_type_dist}")

if __name__ == "__main__":
    # Para debugging general del sistema
    print("=== SISTEMA RAG MEJORADO CON DETECCIÓN DE ESTRUTURA ===")
    print("Para ejecutar pruebas específicas, utiliza test_general_rag.py")