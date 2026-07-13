from langchain_chroma import Chroma
from utils import get_embeddings_from_gcp, get_model_from_gcp
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# def format_docs(docs):
#     return "\n\n".join([doc.page_content for doc in docs])

def format_docs(docs):
    seen = set()
    unique_texts = []
    for doc in docs:
        text = doc.page_content.strip()
        if text not in seen:
            seen.add(text)
            unique_texts.append(text)
    return "\n\n".join(unique_texts)



def rag_chain(
        question,
        persist_directory="./pdf_rag_vector_base",
        collection_name="pdf_rag_collection"):
    
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=get_embeddings_from_gcp()
    )

    retriever = vector_store.as_retriever()

    rag_prompt = ChatPromptTemplate.from_template(
        """
        Answer the question based only on the provided context below. 
        If the context doesn't contain enough information to answer,
        say "I do not know" rather than guessing.
        Keep your answer concise — limit it to about {word_limit} words.

        <context>
        {context}
        </context>

        Question: {input}
        """
    )
    
    llm = get_model_from_gcp()

    retrieved_docs = retriever.invoke(question)
    context = format_docs(retrieved_docs)

    chain = rag_prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "input": question, "word_limit": 20})

    return answer, context
