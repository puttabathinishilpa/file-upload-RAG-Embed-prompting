from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from utils import get_embeddings_from_gcp, get_model_from_gcp
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



def ingest(
    knowledge_base_data_dir="./data",
    file_format_glob="**/*.txt",
    persist_directory="./simple_rag_vector_base",
    collection_name="simple_rag_collection"):

    """This method will ingest the documents
       and creates the vector store
    """

    # 1. Load the documents
    loader = DirectoryLoader(
            path=knowledge_base_data_dir,
            glob=file_format_glob,
            loader_cls=TextLoader
        )
    docs = loader.load()

    print(f"loaded - {len(docs)} docuemnts")

    # 2. Attach document level medatadata
    for doc in docs:
        filename = doc.metadata["source"].split("\\")[-1]
        doc.metadata["topic"] = filename.replace(".txt", "")

    # 3. Split the documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)
    # print("c--- ", chunks)

    # 4. create embedding

    embedding_function = get_embeddings_from_gcp()

    vectore_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        collection_name="simple_rag_collection",
        persist_directory=persist_directory
    )
    
    print(f"Stored {vectore_store._collection.count()} chunks in Chroma Vector database")
    print("injestion completed")

def format_docs(docs):
    print("doc.page_content-----", docs)
    return "\n\n".join([doc.page_content for doc in docs])

def rag_chain(
        question,
        persist_directory="./simple_rag_vector_base",
        collection_name="simple_rag_collection"):
    
    # 1. get vectore store
    vectore_store = Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=get_embeddings_from_gcp()
    )

    # 2. create retriver
    retriever = vectore_store.as_retriever()

    # 3. create rag prompt
    rag_prompt = ChatPromptTemplate.from_template(
        """"
            Answer the question based only on the provided context below. 
            If the context doesn't contain enough information to answer
            Say, I do not know
            rather than guessing or using outside knowledge

            <context>
            {context}
            </context>

            Qustion: {input}
        """
)
    
    llm = get_model_from_gcp()

    # 4. retrieve docs
    retrieved_docs = retriever.invoke(question)
    context = format_docs(retrieved_docs)

    # 5. create chain
    chain =  rag_prompt | llm | StrOutputParser()

    answer = chain.invoke({"context": context, "input": question})

    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Response from vector store: {context}")

if __name__ == "__main__":
    # ingest()
    question = input("Enter your question: ")
    rag_chain(question)



# These are grounded in the text and should return clear answers:

# How can a customer create an account?

# What information is required during registration?

# What happens if a customer forgets their password?

# Can customers save multiple shipping addresses?

# What features are available in the order history section?

# How can customers manage their communication preferences?

# What should a customer do if they notice suspicious account activity?

# How can a customer request account deletion?

# ---------------- Not answer
# What is the return policy for defective shoes?

# How long does shipping usually take?

# Are there any loyalty rewards or membership discounts?

# Which payment gateways are supported (PayPal, UPI, etc.)?

# What is the customer support phone number?

# Can customers change their email address after registration?

# How does the store handle GDPR or data privacy compliance?

# What are the store’s business hours?