from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
import os

def build_vector_database():
    """Reads the safety manual and builds a local FAISS vector database."""
    print("Building local Vector Database for RAG...")
    loader = TextLoader("data/safety_manual.txt")
    docs = loader.load()

    # Split the document into readable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    # Convert text to vectors using the updated Google Embeddings model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local("models/faiss_index")
    print("Vector database saved to models/faiss_index!")

def generate_recommendation(trail_name, ml_difficulty, cv_assessment):
    """The True RAG Engine: Retrieves context from FAISS before asking Gemini."""
    
    # 1. Load the local database using the updated model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # allow_dangerous_deserialization is required for local FAISS loading in LangChain
    vectorstore = FAISS.load_local("models/faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 2. Retrieve relevant safety rules based on the ML predictions
    search_query = f"Safety rules for {ml_difficulty} trail and {cv_assessment} gear"
    retrieved_docs = retriever.invoke(search_query)
    retrieved_context = "\n".join([doc.page_content for doc in retrieved_docs])

    # 3. Build the prompt using the retrieved context
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    
    prompt = PromptTemplate(
        input_variables=["trail", "difficulty", "gear", "context"],
        template="""
        You are an expert outdoor guide. 
        A user wants to hike: {trail}. 
        Our ML model predicts the trail difficulty is: {difficulty}.
        Our Computer Vision model assessed their gear as: {gear}.
        
        Using ONLY the following official safety rules retrieved from our database, write a concise, 3-paragraph recommendation for this hiker. 
        
        OFFICIAL SAFETY CONTEXT:
        {context}
        """
    )
    
    # 4. Generate the final output
    chain = prompt | llm
    response = chain.invoke({
        "trail": trail_name, 
        "difficulty": ml_difficulty, 
        "gear": cv_assessment,
        "context": retrieved_context
    })
    
    return response.content

if __name__ == "__main__":
    build_vector_database()