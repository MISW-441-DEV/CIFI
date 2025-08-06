from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from pathlib import Path
import numpy as np
import shutil
import os


#Archivos
from langchain_community.document_loaders import PyMuPDFLoader
import pprint
import fitz


# Cargar variables desde el archivo .env
load_dotenv()

# Asignar la clave de API a la variable de entorno que espera el SDK de Google
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


# llm = ChatGoogleGenerativeAI(
#     model = "gemini-2.5-flash",
#     temperature = 0.9,
# )
#Prueba de invocación del modelo
# response = llm.invoke("¿Cuáles son las principales características de la arquitectura gótica?")
# print(response.content)


#registrar una nueva convocatoria
def load_single_pdf_document(pdf_path):
    doc = fitz.open(pdf_path)
    documents = []
    for page in doc:
        blocks = page.get_text("blocks")
        for block in blocks:
            text = block[4].strip()
            if text:
                documents.append(Document(page_content=text, metadata={"page": page.number}))
    return documents

blocks = load_single_pdf_document("documents/1. Contrato N° 12000216 firmadoBAC.pdf")


# chunking
def chunk_documents(blocks):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(blocks)

chunks = chunk_documents(blocks)


# Embeddings
def embed_chunks(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./cifi_index")
    return vectorstore

embed_chunks(chunks)