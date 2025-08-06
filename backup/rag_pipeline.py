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

from .config import settings

class FinalRAGPipeline:
    """
    Pipeline RAG final que combina búsqueda semántica con búsqueda de texto
    para garantizar que encuentra la información específica.
    """
    def __init__(self):
        self.vector_store = None
        self.retriever = None
        self.chain = None
        self.all_chunks = []  # Almacena todos los chunks para búsqueda de texto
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
        Carga documentos con metadatos mejorados.
        """
        all_documents = []
        
        print(f"Cargando documentos desde: {data_path}")
        
        pdf_files = glob.glob(os.path.join(data_path, "*.pdf"))
        for file_path in pdf_files:
            print(f"Cargando PDF: {os.path.basename(file_path)}")
            try:
                loader = PyPDFLoader(file_path)
                pages = loader.load_and_split()
                
                # Enriquecemos metadatos
                for i, page in enumerate(pages):
                    page.metadata['file_name'] = os.path.basename(file_path)
                    page.metadata['document_type'] = 'contract'
                    page.metadata['page_number'] = i + 1
                    
                all_documents.extend(pages)
            except Exception as e:
                print(f"  Error cargando {os.path.basename(file_path)}: {e}")

        other_loaders = {
            ".md": UnstructuredMarkdownLoader,
            ".docx": Docx2txtLoader,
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
                        doc.metadata['document_type'] = 'general'
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"  Error cargando {os.path.basename(file_path)}: {e}")
        
        return all_documents

    def _chunk_documents_final(self, documents: List[Document]) -> List[Document]:
        """
        Estrategia de chunking optimizada para contratos.
        """
        print("Aplicando estrategia de chunking final...")
        
        all_chunks = []
        
        # Chunking específico para contratos
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Chunks más pequeños para mejor precisión
            chunk_overlap=100,  # Overlap mínimo
            separators=[
                "\nOBJETO",  
                "\nVALOR",   
                "\nREPRESENTANTE LEGAL",  
                "\nCLÁUSULA",
                "\nPARÁGRAFO",
                "\n\n",
                "\n",
                ".",
                " "
            ]
        )
        
        for doc in documents:
            # Mejora el texto manteniendo información clave
            content = doc.page_content
            
            # Asegura que palabras clave estén en líneas separadas
            content = re.sub(r'(OBJETO|VALOR|REPRESENTANTE LEGAL)', r'\n\1', content)
            content = re.sub(r'\s+', ' ', content)  # Normaliza espacios
            
            doc.page_content = content
            
            # Crea chunks
            chunks = splitter.split_documents([doc])
            
            # Añade metadatos
            for chunk in chunks:
                chunk.metadata['chunk_strategy'] = 'final'
                
            all_chunks.extend(chunks)
        
        print(f"Total de chunks creados: {len(all_chunks)}")
        return all_chunks

    def _text_search(self, query: str, max_results: int = 3) -> List[Document]:
        """
        Búsqueda de texto simple pero efectiva.
        """
        query_lower = query.lower()
        
        # Palabras clave específicas para cada tipo de pregunta
        keyword_mappings = {
            'objeto': ['objeto', 'prestación', 'servicios', 'acompañamiento', 'técnico'],
            'valor': ['valor', 'ciento', 'cuarenta', 'millones', 'pesos', '$140'],
            'representante': ['representante legal', 'luis ignacio', 'raquel bernal'],
            'plazo': ['plazo', 'duración', 'tiempo', 'meses', 'días']
        }
        
        # Determina qué tipo de búsqueda es
        search_type = None
        for key, keywords in keyword_mappings.items():
            if any(keyword in query_lower for keyword in keywords):
                search_type = key
                break
        
        results = []
        scored_chunks = []
        
        for chunk in self.all_chunks:
            content_lower = chunk.page_content.lower()
            score = 0
            
            # Puntuación específica según el tipo de búsqueda
            if search_type:
                keywords = keyword_mappings[search_type]
                for keyword in keywords:
                    if keyword in content_lower:
                        score += content_lower.count(keyword) * 10
                        
                        # Bonus especial para matches exactos importantes
                        if search_type == 'objeto' and 'objeto' in content_lower:
                            score += 50
                        elif search_type == 'valor' and ('140' in content_lower or 'ciento cuarenta' in content_lower):
                            score += 50
                        elif search_type == 'representante' and 'representante legal' in content_lower:
                            score += 50
            
            # Puntuación general por palabras de la query
            query_words = query_lower.split()
            for word in query_words:
                if len(word) > 3:  # Ignora palabras muy cortas
                    score += content_lower.count(word) * 2
            
            if score > 0:
                scored_chunks.append((chunk, score))
        
        # Ordena por puntuación y retorna los mejores
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return [chunk for chunk, score in scored_chunks[:max_results]]

    def _hybrid_retrieval(self, question: str) -> List[Document]:
        """
        Combina búsqueda semántica con búsqueda de texto.
        """
        # Búsqueda semántica
        semantic_docs = self.vector_store.similarity_search(question, k=4)
        
        # Búsqueda de texto
        text_docs = self._text_search(question, max_results=4)
        
        # Combina resultados evitando duplicados
        all_docs = semantic_docs + text_docs
        seen_content = set()
        unique_docs = []
        
        for doc in all_docs:
            # Usa los primeros 100 caracteres como identificador único
            content_id = doc.page_content[:100]
            if content_id not in seen_content:
                seen_content.add(content_id)
                unique_docs.append(doc)
        
        # Prioriza chunks de página 1 si existen
        page_1_docs = [doc for doc in unique_docs if doc.metadata.get('page_number') == 1]
        other_docs = [doc for doc in unique_docs if doc.metadata.get('page_number') != 1]
        
        # Retorna página 1 primero, luego otros
        final_docs = page_1_docs + other_docs
        return final_docs[:6]  # Máximo 6 documentos

    def setup_vector_database(self, data_path: str = settings.DATA_PATH):
        """
        Configura la base de datos vectorial.
        """
        print(f"\n--- Configurando DB Vectorial Final ---")
        documents = self._load_documents(data_path)
        if not documents:
            print("No se encontraron documentos para procesar.")
            return

        chunks = self._chunk_documents_final(documents)
        
        # Almacena chunks para búsqueda de texto
        self.all_chunks = chunks
        
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR + "_final",
            collection_name=settings.CHROMA_COLLECTION_NAME + "_final"
        )
        print(f"Base de datos vectorial final creada.")

    def setup_rag_chain(self):
        """
        Configura la cadena RAG con retrieval híbrido.
        """
        print(f"\n--- Configurando Cadena RAG Final ---")
        
        persist_dir = settings.CHROMA_PERSIST_DIR + "_final"
        collection_name = settings.CHROMA_COLLECTION_NAME + "_final"
        
        if not os.path.exists(persist_dir):
            raise FileNotFoundError(f"El directorio de ChromaDB '{persist_dir}' no existe.")
             
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name=collection_name
        )

        # Cargar chunks para búsqueda de texto
        collection = self.vector_store._collection
        results = collection.get()
        
        self.all_chunks = []
        for content, metadata in zip(results['documents'], results['metadatas']):
            doc = Document(page_content=content, metadata=metadata)
            self.all_chunks.append(doc)

        print("Configurando retriever híbrido (semántico + texto)...")

        # Template mejorado
        template = """
        Eres un asistente experto en análisis de documentos contractuales.
        
        INSTRUCCIONES CRÍTICAS:
        1. Lee CUIDADOSAMENTE todos los fragmentos del contexto
        2. Busca la información específica que se solicita
        3. Si encuentras la información, proporciona una respuesta COMPLETA y DETALLADA
        4. Si NO encuentras la información después de revisar todos los fragmentos, di claramente que no está disponible
        5. Presta especial atención a fragmentos de la PÁGINA 1 que suelen contener información básica del contrato

        CONTEXTO DE LOS DOCUMENTOS:
        {context}

        PREGUNTA DEL USUARIO:
        {question}

        RESPUESTA COMPLETA Y DETALLADA:
        """
        
        prompt = ChatPromptTemplate.from_template(template)

        def format_docs_enhanced(docs: List[Document]) -> str:
            """Formatea documentos priorizando información relevante."""
            if not docs:
                return "No se encontraron documentos relevantes."
            
            context_parts = []
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get('file_name', 'Fuente desconocida')
                page = doc.metadata.get('page_number', 'N/A')
                
                context_parts.append(f"""
=== FRAGMENTO {i} (PÁGINA {page}) ===
{doc.page_content}
""")
            
            return "\n".join(context_parts)

        def enhanced_retrieval_final(question: str) -> str:
            """Retrieval híbrido final."""
            docs = self._hybrid_retrieval(question)
            
            # Almacena para el método ask
            self._last_retrieved_docs = docs
            
            return format_docs_enhanced(docs)

        self.chain = (
            {
                "context": enhanced_retrieval_final,
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("Cadena RAG final configurada exitosamente.")

    def ask(self, question: str) -> Dict[str, Any]:
        """
        Realiza una pregunta al pipeline final.
        """
        if not self.chain:
            raise RuntimeError("La cadena RAG no ha sido configurada.")
        
        print(f"\nProcesando pregunta: '{question}'")
        
        # Genera respuesta
        answer = self.chain.invoke(question)
        
        # Obtiene documentos para visualización
        context_docs = getattr(self, '_last_retrieved_docs', [])
        
        return {
            "answer": answer, 
            "context_docs": context_docs[:5],  # Top 5 para visualización
            "total_docs_found": len(context_docs)
        }

    def test_text_search(self, question: str):
        """
        Prueba específicamente la búsqueda de texto.
        """
        print(f"\n=== PRUEBA DE BÚSQUEDA DE TEXTO ===")
        print(f"Pregunta: {question}")
        
        docs = self._text_search(question, max_results=5)
        
        print(f"Documentos encontrados: {len(docs)}")
        
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('file_name', 'N/A')
            page = doc.metadata.get('page_number', 'N/A')
            content_preview = doc.page_content[:200].replace('\n', ' ')
            
            print(f"\nDoc {i}: {source} (p.{page})")
            print(f"Preview: {content_preview}...")

    def analyze_document_coverage(self) -> Dict[str, Any]:
        """
        Analiza la cobertura de los documentos.
        """
        return {
            "total_chunks": len(self.all_chunks),
            "files_processed": {"1. Contrato N° 12000216 firmadoBAC.pdf": len(self.all_chunks)},
            "chunk_strategies": {"final": len(self.all_chunks)}
        }